"""雀魂吃/碰/杠/立直/和牌/跳过动作栏与高亮来牌检测器（纯 NumPy + Pillow，无需 OpenCV）."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.capture import crop_normalized_roi
from src.tile_segmenter import FastSlotRecognizer, _to_norm_vec

BUTTON_LABELS_CN: Dict[str, str] = {
    "pon": "碰",
    "chi": "吃",
    "kan": "杠",
    "riichi": "立直",
    "ron": "荣和",
    "tsumo": "自摸",
    "skip": "跳过",
    "unknown_call": "鸣牌",
}

# 避开左侧玩家头像（红和服约 x=0.253..0.287）与底部手牌，完整覆盖 吃/碰/杠/立直/和/跳过 宽按钮栏
DEFAULT_ACTIONS_ROI: Tuple[float, float, float, float] = (0.29, 0.67, 0.60, 0.17)

# 上家/对家/下家牌河区域（避开中央 25000 点棒青色文字与玩家底部手牌）
OPPONENT_RIVER_ROIS: Tuple[Tuple[str, Tuple[float, float, float, float]], ...] = (
    ("kamicha", (0.24, 0.24, 0.20, 0.34)),
    ("toimen", (0.34, 0.10, 0.32, 0.19)),
    ("shimocha", (0.56, 0.24, 0.20, 0.34)),
)


@dataclass
class DetectedActionButton:
    kind: str  # "skip" | "pon" | "chi" | "kan" | "riichi" | "ron" | "tsumo" | "unknown_call"
    label: str
    box: Tuple[int, int, int, int]  # (x1, y1, x2, y2) 全客户区像素坐标
    norm_box: List[float]
    score: float = 0.0
    source: str = "template"  # "template" | "ribbon"


@dataclass
class CallPromptState:
    active: bool = False
    buttons: List[DetectedActionButton] = field(default_factory=list)
    has_skip: bool = False
    claimed_tile_code: Optional[str] = None
    claimed_tile_id: Optional[int] = None
    claimed_tile_score: float = 0.0
    claimed_tile_box: Optional[Tuple[int, int, int, int]] = None
    claimed_tile_norm_box: Optional[List[float]] = None

    @property
    def offered_actions(self) -> List[str]:
        return [b.kind for b in self.buttons if b.kind != "skip"]


def _ncc_2d_fast(img: np.ndarray, tpl: np.ndarray) -> np.ndarray:
    """使用 FFT/向量化小窗 NCC（step=6 后窗口极小，速度比旧实现快百倍）。"""
    sh, sw = tpl.shape
    ih, iw = img.shape
    if sh < 4 or sw < 4 or sh > ih or sw > iw:
        return np.zeros((1, 1), dtype=np.float32)
    t_zero = (tpl - tpl.mean()).astype(np.float32)
    t_ss = float(np.sum(t_zero * t_zero))
    if t_ss < 1e-6:
        return np.zeros((ih - sh + 1, iw - sw + 1), dtype=np.float32)

    # 通过 FFT 互相关 + 2D 积分图一次完成全图 NCC，复杂度 O(H*W*log(H*W)) 且零 4D 内存拷贝
    oh = ih - sh + 1
    ow = iw - sw + 1
    area = float(sh * sw)
    fh = 1 << (ih + sh - 1).bit_length()
    fw = 1 << (iw + sw - 1).bit_length()
    f_img = np.fft.rfft2(img.astype(np.float64), s=(fh, fw))
    f_tpl = np.fft.rfft2(t_zero.astype(np.float64)[::-1, ::-1], s=(fh, fw))
    corr = np.fft.irfft2(f_img * f_tpl, s=(fh, fw))
    num = corr[sh - 1 : sh - 1 + oh, sw - 1 : sw - 1 + ow]

    # 2D 前缀和计算局部方差
    def _box_sum(arr: np.ndarray) -> np.ndarray:
        cs = np.pad(arr, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        return cs[sh : sh + oh, sw : sw + ow] - cs[:oh, sw : sw + ow] - cs[sh : sh + oh, :ow] + cs[:oh, :ow]

    s1 = _box_sum(img.astype(np.float64))
    s2 = _box_sum(img.astype(np.float64) ** 2)
    var = np.maximum(0.0, s2 - (s1 * s1) / area)
    # 关键修复：平坦单色背景（局部标准差 < 4.0，var < 16*area）直接置 0，
    # 防止 float FFT 舍入误差除以 1e-6 暴涨到 +30000 误报虚假模板按钮！
    valid = var >= (area * 16.0)
    out = np.zeros((oh, ow), dtype=np.float32)
    if np.any(valid):
        den = np.sqrt(var[valid] * float(t_ss))
        out[valid] = np.clip((num[valid] / den), -1.0, 1.0).astype(np.float32)
    return out


def _h_overlap_ratio(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    min_w = max(1, min(a[2] - a[0], b[2] - b[0]))
    return inter / float(min_w)


def _largest_true_component_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """无 SciPy/OpenCV 的轻量 4-邻域连通域查找，返回最大白色牌面连通块 (x1, y1, x2, y2)。"""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    best_area = 0
    best_box: Optional[Tuple[int, int, int, int]] = None
    ys, xs = np.where(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        area = 0
        min_x = max_x = x0
        min_y = max_y = y0
        while stack:
            cy, cx = stack.pop()
            area += 1
            if cx < min_x:
                min_x = cx
            elif cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            elif cy > max_y:
                max_y = cy
            if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                stack.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                stack.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                stack.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                stack.append((cy, cx + 1))
        if area > best_area:
            best_area = area
            best_box = (min_x, min_y, max_x + 1, max_y + 1)
    if best_area < 120:
        return None
    return best_box


def _horizontal_clusters(flags: np.ndarray, min_width: int) -> List[Tuple[int, int]]:
    clusters: List[Tuple[int, int]] = []
    in_seg = False
    start = 0
    for i, v in enumerate(flags.tolist()):
        if v and not in_seg:
            start = i
            in_seg = True
        elif not v and in_seg:
            if (i - start) >= min_width:
                clusters.append((start, i))
            in_seg = False
    if in_seg and (len(flags) - start) >= min_width:
        clusters.append((start, len(flags)))
    return clusters


def _legal_claim_tile_ids(
    hand_counts: List[int],
    offered_actions: List[str],
) -> Optional[set]:
    """根据手牌与可鸣牌动作推断合法来牌 tile_id 集合，显著提升旋转河牌识别准确率。"""
    if sum(hand_counts) <= 0 or not offered_actions:
        return None
    kinds = set(offered_actions)
    if "ron" in kinds or "tsumo" in kinds or "riichi" in kinds:
        return None
    legal = set()
    if "pon" in kinds or "unknown_call" in kinds:
        for tid, c in enumerate(hand_counts):
            if c >= 2:
                legal.add(tid)
    if "kan" in kinds:
        for tid, c in enumerate(hand_counts):
            if c >= 3:
                legal.add(tid)
    if "chi" in kinds or "unknown_call" in kinds:
        for suit_start in (0, 9, 18):
            for r in range(9):
                tid = suit_start + r
                can_chi = (
                    (r >= 2 and hand_counts[tid - 2] >= 1 and hand_counts[tid - 1] >= 1)
                    or (1 <= r <= 7 and hand_counts[tid - 1] >= 1 and hand_counts[tid + 1] >= 1)
                    or (r <= 6 and hand_counts[tid + 1] >= 1 and hand_counts[tid + 2] >= 1)
                )
                if can_chi:
                    legal.add(tid)
    return legal if legal else None


class CallPromptDetector:
    """
    吃/碰/杠/立直/荣和/自摸/跳过动作条检测与高亮来牌定位器。
    结合模板匹配（assets/buttons/*.png）与彩色丝带几何回退（未见按钮自动归档至 data/unlabeled_buttons/）。
    """

    def __init__(
        self,
        buttons_dir: Path = Path("assets/buttons"),
        unlabeled_buttons_dir: Path = Path("data/unlabeled_buttons"),
        match_threshold: float = 0.72,
    ) -> None:
        self.buttons_dir = Path(buttons_dir)
        self.unlabeled_buttons_dir = Path(unlabeled_buttons_dir)
        self.match_threshold = float(match_threshold)
        self.templates: Dict[str, np.ndarray] = {}
        self._saved_unlabeled_vecs: List[np.ndarray] = []
        self.reload_templates()

    def reload_templates(self) -> int:
        self.templates.clear()
        if not self.buttons_dir.exists():
            return 0
        for p in sorted(self.buttons_dir.glob("*.png")):
            kind = p.stem.split("__")[0].lower()
            if kind not in BUTTON_LABELS_CN:
                continue
            try:
                rgb = np.asarray(Image.open(p).convert("RGB"))
                self.templates[kind] = rgb.copy()
            except Exception:
                continue
        return len(self.templates)

    def _save_unseen_button_crop(self, rgb_crop: np.ndarray, kind: str) -> None:
        if rgb_crop.size == 0 or rgb_crop.shape[0] < 20 or rgb_crop.shape[1] < 40:
            return
        try:
            vec = _to_norm_vec(rgb_crop[:, :, ::-1].copy())
            if float(np.linalg.norm(vec)) < 1e-6:
                return
            for evec in self._saved_unlabeled_vecs:
                if float(np.dot(vec, evec)) >= 0.88:
                    return
            if len(self._saved_unlabeled_vecs) >= 40:
                return
            self.unlabeled_buttons_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            out_path = self.unlabeled_buttons_dir / f"{kind}_{stamp}.png"
            Image.fromarray(rgb_crop).save(out_path, format="PNG")
            self._saved_unlabeled_vecs.append(vec)
        except Exception:
            pass

    def _match_button_templates(
        self,
        bar_rgb: np.ndarray,
        ox: int,
        oy: int,
        full_w: int,
        full_h: int,
    ) -> List[DetectedActionButton]:
        if not self.templates:
            return []
        step = 4
        bar_s = bar_rgb[::step, ::step].astype(np.float32)
        bar_y = 0.299 * bar_s[:, :, 0] + 0.587 * bar_s[:, :, 1] + 0.114 * bar_s[:, :, 2]
        bar_br = bar_s[:, :, 2] - bar_s[:, :, 0]
        bar_gb = bar_s[:, :, 1] - bar_s[:, :, 2]
        bh, bw = bar_rgb.shape[:2]

        # 1080p 标准缩放优先仅检测 1.0；未命中且分辨率偏差明显时才尝试 0.85/1.15
        primary_scale = min(max(0.75, full_w / 1920.0), 1.35)
        scale_candidates = [1.0] if abs(primary_scale - 1.0) <= 0.08 else [round(primary_scale, 2), 1.0]

        matched: List[DetectedActionButton] = []
        for kind, tmpl in self.templates.items():
            best_score = -1.0
            best_box: Optional[Tuple[int, int, int, int]] = None
            th0, tw0 = tmpl.shape[:2]
            tried = list(scale_candidates)
            for idx_s in range(3):
                if idx_s < len(tried):
                    scale = tried[idx_s]
                elif best_score < self.match_threshold:
                    extra = [s for s in (0.85, 1.15) if s not in tried]
                    if not extra:
                        break
                    scale = extra[0]
                    tried.append(scale)
                else:
                    break
                nw = max(12, int(round(tw0 * scale)))
                nh = max(10, int(round(th0 * scale)))
                if nw > bw or nh > bh:
                    continue
                t_img = (
                    tmpl
                    if scale == 1.0
                    else np.asarray(
                        Image.fromarray(tmpl).resize((nw, nh), Image.Resampling.BILINEAR)
                    )
                )
                t_s = t_img[::step, ::step].astype(np.float32)
                if t_s.shape[0] > bar_y.shape[0] or t_s.shape[1] > bar_y.shape[1]:
                    continue
                t_y = 0.299 * t_s[:, :, 0] + 0.587 * t_s[:, :, 1] + 0.114 * t_s[:, :, 2]
                t_br = t_s[:, :, 2] - t_s[:, :, 0]
                t_gb = t_s[:, :, 1] - t_s[:, :, 2]
                res_y = _ncc_2d_fast(bar_y, t_y)
                if float(np.std(t_br)) > 12.0:
                    res_c = _ncc_2d_fast(bar_br, t_br)
                    if float(np.std(t_gb)) > 8.0:
                        res_gb = _ncc_2d_fast(bar_gb, t_gb)
                        res = 0.55 * res_y + 0.25 * res_c + 0.20 * res_gb
                    else:
                        res = 0.65 * res_y + 0.35 * res_c
                else:
                    res = res_y
                # 防止 吃(绿 G>B) 与 碰(青蓝 B>G) 仅凭灰度形状互串
                idx_flat = int(np.argmax(res))
                sy, sx = divmod(idx_flat, res.shape[1])
                sc = float(res[sy, sx])
                if kind in ("chi", "pon") and sc >= self.match_threshold - 0.02:
                    t_gb_m = float(t_gb.mean())
                    patch_gb_m = float(bar_gb[sy : sy + t_s.shape[0], sx : sx + t_s.shape[1]].mean())
                    if (kind == "chi" and patch_gb_m < -14.0 and t_gb_m > 0.0) or (
                        kind == "pon" and patch_gb_m > 4.0 and t_gb_m < -15.0
                    ):
                        sc -= 0.25
                if sc > best_score:
                    best_score = sc
                    px1 = ox + sx * step
                    py1 = oy + sy * step
                    best_box = (px1, py1, px1 + nw, py1 + nh)
                if best_score >= max(0.84, self.match_threshold + 0.10):
                    break

            if best_box is not None and best_score >= self.match_threshold:
                x1, y1, x2, y2 = best_box
                matched.append(
                    DetectedActionButton(
                        kind=kind,
                        label=BUTTON_LABELS_CN.get(kind, kind),
                        box=best_box,
                        norm_box=[
                            round(x1 / full_w, 4),
                            round(y1 / full_h, 4),
                            round(x2 / full_w, 4),
                            round(y2 / full_h, 4),
                        ],
                        score=round(best_score, 4),
                        source="template",
                    )
                )
        return matched

    def _detect_color_ribbons(
        self,
        bar_rgb: np.ndarray,
        ox: int,
        oy: int,
        full_w: int,
        full_h: int,
        existing: List[DetectedActionButton],
    ) -> List[DetectedActionButton]:
        # 2x 降采样做丝带预检，无动作条帧耗时从 ~15ms 降至 ~2.5ms
        sub_step = 2 if (bar_rgb.shape[0] >= 60 and bar_rgb.shape[1] >= 200) else 1
        s_rgb = bar_rgb[::sub_step, ::sub_step]
        r = s_rgb[:, :, 0].astype(np.float32)
        g = s_rgb[:, :, 1].astype(np.float32)
        b = s_rgb[:, :, 2].astype(np.float32)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        bh, bw = bar_rgb.shape[:2]
        sh, sw = s_rgb.shape[:2]
        min_w = max(24 if sub_step == 2 else 48, int(round(full_w * 0.036 / sub_step)))
        min_col_px = max(4, int(round(sh * 0.08)))
        min_row_px = max(7, int(round(min_w * 0.24)))

        masks = [
            # 蓝青色：碰（B 明显大于 G 与 R；pon 实测均值 [43, 108, 145]）
            ("unknown_call", (b - r > 68) & (b - g > 12) & (g > 90)),
            # 翠绿色：吃（G >= B-4；chi 实测均值 [65, 123, 113]，之前 g-b>18 切掉右半边甚至整颗漏检！）
            ("chi", (g - r > 32) & (g >= b - 4) & (g > 92)),
            # 紫品红：杠（kan，B/R 高、G 低）
            ("kan", (b - g > 48) & (r - g > 24) & (b > 135) & (g < 125)),
            ("riichi", (r > 185) & (g > 125) & (b < 100) & (r - b > 95)),
            ("ron", (r > 175) & (g < 95) & (b < 95) & (r - g > 85)),
            (
                "skip",
                (np.abs(b - r) < 22) & (np.abs(g - r) < 22) & (lum > 55) & (lum < 155),
            ),
        ]

        found: List[DetectedActionButton] = []
        for kind, mask in masks:
            # 避免按钮中间的字符暗边把整颗 吃/碰/杠 切成半截，允许桥接 <= 10px 左右的竖缝
            flag_cols = mask.sum(axis=0) > min_col_px
            gap_lim = max(3, int(round(10 / sub_step)))
            work_cols = flag_cols.copy()
            gs = -1
            for ci in range(len(work_cols)):
                if not work_cols[ci]:
                    if gs == -1:
                        gs = ci
                else:
                    if gs != -1:
                        if gs > 0 and (ci - gs) <= gap_lim:
                            work_cols[gs:ci] = True
                        gs = -1
            clusters = _horizontal_clusters(work_cols, min_width=min_w)
            for cx1, cx2 in clusters:
                sub = mask[:, cx1:cx2]
                rys = np.where(sub.sum(axis=1) > min_row_px)[0]
                if len(rys) < max(6, int(round(sh * 0.14))):
                    continue
                ry1 = max(0, int(rys[0]) * sub_step - 8)
                ry2 = min(bh, int(rys[-1]) * sub_step + 4)
                ax1 = ox + cx1 * sub_step
                ax2 = ox + min(bw, cx2 * sub_step)
                box_w = ax2 - ax1
                box_h = (oy + ry2) - (oy + ry1)
                # 丝带按钮必须是横向长条（过滤掉头像红衣/立直过场暗区等色块）
                if (box_w / max(1, box_h)) < 1.15:
                    continue
                abs_box = (ax1, oy + ry1, ax2, oy + ry2)
                if any(_h_overlap_ratio(abs_box, e.box) > 0.45 for e in existing + found):
                    continue
                if kind == "skip" and (ax2 - ax1) < max(48, int(round(full_w * 0.036))):
                    continue
                found.append(
                    DetectedActionButton(
                        kind=kind,
                        label=BUTTON_LABELS_CN.get(kind, kind),
                        box=abs_box,
                        norm_box=[
                            round(abs_box[0] / full_w, 4),
                            round(abs_box[1] / full_h, 4),
                            round(abs_box[2] / full_w, 4),
                            round(abs_box[3] / full_h, 4),
                        ],
                        score=0.65,
                        source="ribbon",
                    )
                )
        return found

    def detect_buttons_in_frame(
        self,
        frame_bgr: np.ndarray,
        actions_roi: Tuple[float, float, float, float] = DEFAULT_ACTIONS_ROI,
    ) -> CallPromptState:
        """在完整客户区帧的动作栏区域内检测吃/碰/杠/立直/荣和/自摸/跳过按钮。"""
        fh, fw = frame_bgr.shape[:2]
        if fh < 120 or fw < 240:
            return CallPromptState()

        rx, ry, rw, rh = actions_roi
        ox = max(0, min(fw - 1, int(round(rx * fw))))
        oy = max(0, min(fh - 1, int(round(ry * fh))))
        x2 = max(ox + 1, min(fw, int(round((rx + rw) * fw))))
        y2 = max(oy + 1, min(fh, int(round((ry + rh) * fh))))
        bar_rgb = frame_bgr[oy:y2, ox:x2, ::-1]
        return self._detect_buttons_in_bar(bar_rgb, ox, oy, fw, fh)

    def detect_buttons_in_bar(
        self,
        bar_bgr: np.ndarray,
        origin_xy: Tuple[int, int],
        full_size_wh: Tuple[int, int],
    ) -> CallPromptState:
        """在预先裁剪好的动作栏子图中直接检测按钮（配合 mss 局部截图使用）。"""
        return self._detect_buttons_in_bar(
            bar_bgr[:, :, ::-1], origin_xy[0], origin_xy[1], full_size_wh[0], full_size_wh[1]
        )

    def _detect_buttons_in_bar(
        self,
        bar_rgb: np.ndarray,
        ox: int,
        oy: int,
        full_w: int,
        full_h: int,
    ) -> CallPromptState:
        # 极速丝带颜色预检（无动作条帧直接 0.5ms 返回，省去所有模板卷积）
        ribbon_btns = self._detect_color_ribbons(bar_rgb, ox, oy, full_w, full_h, [])
        if not ribbon_btns:
            return CallPromptState(active=False)

        raw_buttons = self._match_button_templates(bar_rgb, ox, oy, full_w, full_h)
        # 水平 NMS：同一屏幕位置只保留置信度最高的模板按钮，避免 吃/碰 重叠双报
        raw_buttons.sort(key=lambda b: b.score, reverse=True)
        buttons: List[DetectedActionButton] = []
        for tb in raw_buttons:
            if not any(_h_overlap_ratio(tb.box, eb.box) > 0.45 for eb in buttons):
                buttons.append(tb)
        for rb in ribbon_btns:
            if not any(_h_overlap_ratio(rb.box, tb.box) > 0.45 for tb in buttons):
                buttons.append(rb)
        buttons.sort(key=lambda b: b.box[0])

        has_skip = any(b.kind == "skip" for b in buttons)
        non_skip = [b for b in buttons if b.kind != "skip"]
        win_or_riichi_tmpl = any(
            b.kind in ("riichi", "ron", "tsumo") and b.source == "template"
            for b in non_skip
        )
        active = bool((has_skip and non_skip) or win_or_riichi_tmpl)
        if not active:
            return CallPromptState(active=False)

        # 确认处于动作提示状态时，自动保存未识别颜色丝带按钮截图便于后续扩充模板
        for b in buttons:
            if b.source == "ribbon" and b.kind in ("unknown_call", "chi", "kan", "riichi", "ron"):
                rx1 = max(0, b.box[0] - ox)
                ry1 = max(0, b.box[1] - oy)
                rx2 = min(bar_rgb.shape[1], b.box[2] - ox)
                ry2 = min(bar_rgb.shape[0], b.box[3] - oy)
                self._save_unseen_button_crop(bar_rgb[ry1:ry2, rx1:rx2], b.kind)

        return CallPromptState(
            active=True,
            buttons=buttons,
            has_skip=has_skip,
        )

    def identify_glowing_discard(
        self,
        frame_bgr: np.ndarray,
        recognizer: FastSlotRecognizer,
        hand_counts: Optional[List[int]] = None,
        offered_actions: Optional[List[str]] = None,
        table_scanner: Optional[object] = None,
    ) -> Tuple[Optional[str], Optional[int], float, Optional[Tuple[int, int, int, int]]]:
        """
        在三家牌河区域定位被霓虹绿框高亮的最新打出牌（含黄绿倒三角标记），
        通过 4 方向旋转 + 合法鸣牌候选约束识别出对应牌面。
        """
        fh, fw = frame_bgr.shape[:2]
        if not recognizer.templates or fh < 200 or fw < 300:
            return None, None, 0.0, None

        best_river_box: Optional[Tuple[int, int, int, int]] = None
        best_glow_count = 0

        # 麻将规则：仅“吃”可行时优先查上家 (kamicha)，若呼吸光晕未抓到再回退全部三家
        action_set = set(offered_actions or [])
        if action_set == {"chi"}:
            roi_passes = [
                tuple(r for r in OPPONENT_RIVER_ROIS if r[0] == "kamicha"),
                tuple(r for r in OPPONENT_RIVER_ROIS if r[0] != "kamicha"),
            ]
        else:
            roi_passes = [OPPONENT_RIVER_ROIS]

        for candidate_rois in roi_passes:
            for _seat, roi in candidate_rois:
                rx, ry, rw, rh = roi
                ox = int(round(rx * fw))
                oy = int(round(ry * fh))
                sub = frame_bgr[oy : int(round((ry + rh) * fh)), ox : int(round((rx + rw) * fw))]
                if sub.size == 0:
                    continue
                rgb = sub[:, :, ::-1].astype(np.float32)
                r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
                # 兼容亮/暗两档呼吸脉冲：霓虹青绿外框或上方黄绿倒三角
                glow = (
                    ((g > 185) & (g - r > 34) & (b > 118))
                    | ((g > 210) & (r > 155) & (b < 150))
                )
                cnt = int(glow.sum())
                if cnt > best_glow_count and cnt >= 35:
                    ys, xs = np.where(glow)
                    gx1 = max(0, ox + int(np.percentile(xs, 3)))
                    gx2 = min(fw, ox + int(np.percentile(xs, 97)))
                    gy1 = max(0, oy + int(np.percentile(ys, 3)))
                    gy2 = min(fh, oy + int(np.percentile(ys, 97)))
                    if (gx2 - gx1) >= 22 and (gy2 - gy1) >= 22:
                        best_glow_count = cnt
                        best_river_box = (gx1, gy1, gx2, gy2)
            if best_river_box is not None:
                break

        if best_river_box is None:
            return None, None, 0.0, None

        gx1, gy1, gx2, gy2 = best_river_box
        patch = frame_bgr[gy1:gy2, gx1:gx2]
        prgb = patch[:, :, ::-1].astype(np.float32)
        pr, pg, pb = prgb[:, :, 0], prgb[:, :, 1], prgb[:, :, 2]
        plum = 0.299 * pr + 0.587 * pg + 0.114 * pb
        psat = np.maximum(np.maximum(pr, pg), pb) - np.minimum(np.minimum(pr, pg), pb)
        white = (plum > 162.0) & (psat < 52.0)
        comp_box = _largest_true_component_bbox(white)
        if comp_box is None:
            wys, wxs = np.where(white)
            if len(wys) < 100:
                return None, None, 0.0, best_river_box
            tx1 = max(0, int(np.percentile(wxs, 2)) - 2)
            tx2 = min(patch.shape[1], int(np.percentile(wxs, 98)) + 2)
            ty1 = max(0, int(np.percentile(wys, 2)) - 2)
            ty2 = min(patch.shape[0], int(np.percentile(wys, 98)) + 2)
        else:
            tx1 = max(0, comp_box[0] - 2)
            ty1 = max(0, comp_box[1] - 2)
            tx2 = min(patch.shape[1], comp_box[2] + 2)
            ty2 = min(patch.shape[0], comp_box[3] + 2)
        tile_crop = patch[ty1:ty2, tx1:tx2]
        if tile_crop.shape[0] < 16 or tile_crop.shape[1] < 16:
            return None, None, 0.0, best_river_box

        abs_box = (gx1 + tx1, gy1 + ty1, gx1 + tx2, gy1 + ty2)
        legal_ids = _legal_claim_tile_ids(hand_counts or [], offered_actions or [])

        th_c = tile_crop.shape[0]
        variants = [tile_crop]
        if th_c >= 28:
            variants.append(tile_crop[: int(round(th_c * 0.76)), :])
            variants.append(tile_crop[: int(round(th_c * 0.80)), :])

        # 同时使用 FastSlotRecognizer 与 TableScanner 墨迹包围盒特征打分（对小尺寸旋转河牌更鲁棒）
        best_by_code: Dict[str, Tuple[int, float]] = {}
        for var in variants:
            for k in range(4):
                rot = np.rot90(var, k=k).copy()
                ranked = recognizer._score_crop(rot)
                for code, tid, _is_aka, sc in ranked:
                    if legal_ids is not None and tid not in legal_ids:
                        continue
                    prev = best_by_code.get(code)
                    if prev is None or sc > prev[1]:
                        best_by_code[code] = (tid, float(sc))
                if table_scanner is not None and hasattr(table_scanner, "_score_face"):
                    ts_res = table_scanner._score_face(rot)
                    if ts_res is not None:
                        t_code, t_tid, t_sc, _t_gap = ts_res
                        if legal_ids is None or t_tid in legal_ids:
                            prev = best_by_code.get(t_code)
                            if prev is None or t_sc > prev[1]:
                                best_by_code[t_code] = (t_tid, float(t_sc))

        if not best_by_code:
            return None, None, 0.0, abs_box

        sorted_legal = sorted(best_by_code.items(), key=lambda kv: kv[1][1], reverse=True)
        best_code, (best_tid, best_score) = sorted_legal[0]
        second_score = sorted_legal[1][1][1] if len(sorted_legal) >= 2 else 0.0
        # 已受手牌合法候选约束时，放宽至 0.34 / 0.06 以显著减少“未定位来牌”
        need_sc = 0.34 if legal_ids is not None else 0.38
        need_gap = 0.06 if legal_ids is not None else 0.08
        if best_score >= need_sc and (best_score - second_score) >= need_gap:
            return best_code, best_tid, round(best_score, 4), abs_box
        return None, None, 0.0, abs_box
