"""全局牌河与四家副露（吃/碰/杠）扫描统计模块（纯 NumPy + Pillow，支持多行分隔与横置牌）."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.capture import crop_normalized_roi
from src.tile_segmenter import _find_contiguous_true_intervals
from src.tiles import code_to_tile

# 适配雀魂 16:9 / 1920x1020 Edge 客户区的四家牌河归一化 ROI（互不重叠且避开中央罗盘）
DEFAULT_RIVER_ROIS: Dict[str, Tuple[float, float, float, float]] = {
    "self": (0.398, 0.495, 0.204, 0.205),
    "toimen": (0.398, 0.185, 0.204, 0.130),
    "kamicha": (0.275, 0.285, 0.145, 0.210),
    "shimocha": (0.578, 0.285, 0.145, 0.210),
}

# 适配雀魂四家副露（吃/碰/杠）区域（避开宝牌托盘与左侧面板；自家副露动态从手牌最右端后切分）
DEFAULT_MELD_ROIS: Dict[str, Tuple[float, float, float, float]] = {
    "self": (0.500, 0.832, 0.465, 0.158),
    "toimen": (0.235, 0.030, 0.340, 0.120),
    "kamicha": (0.110, 0.440, 0.145, 0.320),
    "shimocha": (0.735, 0.160, 0.160, 0.380),
}

_SEAT_ROT_K: Dict[str, int] = {
    "self": 0,
    "toimen": 2,
    "kamicha": 1,
    "shimocha": 3,
}

_IW = 40
_IH = 56


@dataclass
class RiverScanResult:
    discards: Dict[str, List[int]] = field(
        default_factory=lambda: {
            "self": [],
            "kamicha": [],
            "toimen": [],
            "shimocha": [],
        }
    )
    discard_codes: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "self": [],
            "kamicha": [],
            "toimen": [],
            "shimocha": [],
        }
    )
    discard_scores: Dict[str, List[float]] = field(
        default_factory=lambda: {
            "self": [],
            "kamicha": [],
            "toimen": [],
            "shimocha": [],
        }
    )
    melds: Dict[str, List[int]] = field(
        default_factory=lambda: {
            "self": [],
            "kamicha": [],
            "toimen": [],
            "shimocha": [],
        }
    )
    meld_codes: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "self": [],
            "kamicha": [],
            "toimen": [],
            "shimocha": [],
        }
    )
    meld_scores: Dict[str, List[float]] = field(
        default_factory=lambda: {
            "self": [],
            "kamicha": [],
            "toimen": [],
            "shimocha": [],
        }
    )

    @property
    def total_count(self) -> int:
        return sum(len(v) for v in self.discards.values())

    @property
    def meld_total_count(self) -> int:
        return sum(len(v) for v in self.melds.values())


@dataclass
class _InkTemplate:
    code: str
    tile_id: int
    is_blank: bool
    gray: Optional[np.ndarray] = None
    grad: Optional[np.ndarray] = None
    chroma: Optional[np.ndarray] = None
    sil: Optional[np.ndarray] = None
    ar: float = 0.7
    c_rms: float = 0.0


def _norm_vec(arr: np.ndarray) -> np.ndarray:
    z = (arr - arr.mean()).astype(np.float32)
    nm = float(np.linalg.norm(z))
    return (z / nm) if nm > 1e-6 else np.zeros_like(z)


def _orange_bevel_mask(rgb: np.ndarray) -> np.ndarray:
    """雀魂 3D 牌底橙黄厚度侧面掩码（用于精确隔开上下/左右紧贴的两排河牌）。"""
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    return (r - b > 42.0) & (r > 125.0) & (g > 72.0) & (b < 118.0)


def _extract_ink_features(bgr: np.ndarray, is_river: bool = False) -> Optional[_InkTemplate]:
    """裁剪至牌面实际墨迹包围盒并提取灰度/梯度/二值剪影/色度特征，消除 3D 留白与透视边框差异。"""
    if bgr.size == 0:
        return None
    rgb = bgr[:, :, ::-1].astype(np.float32)
    h, w, _ = rgb.shape
    mx = max(2, int(round(w * (0.08 if is_river else 0.06))))
    my_top = max(2, int(round(h * (0.06 if is_river else 0.14))))
    my_bot = max(2, int(round(h * (0.06 if is_river else 0.04))))
    if (h - my_top - my_bot) < 8 or (w - 2 * mx) < 8:
        return None

    sub = rgb[my_top : h - my_bot, mx : w - mx]
    r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    bg = float(np.percentile(lum, 85))
    # 拒绝过暗或空白牌背等非白面区域
    if is_river and (bg < 152.0 or float(np.percentile(lum, 50)) < 120.0):
        return None

    ink = (
        (lum < bg - 38.0)
        | ((r - g > 30.0) & (r - b > 30.0))
        | ((g - r > 22.0) & (g - b > 12.0))
    )
    ink_ratio = float(ink.mean())
    if ink_ratio < 0.025:
        return _InkTemplate(code="5z", tile_id=31, is_blank=True)

    ys, xs = np.where(ink)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    if (y2 - y1) < 6 or (x2 - x1) < 5:
        return _InkTemplate(code="5z", tile_id=31, is_blank=True)

    # 过滤掉边缘杂线（高宽比异常的窄条不可能是麻将牌面图案；但二索 2s 本身细长 ar≈0.21，需留足余量）
    ar = (x2 - x1) / float(max(1, y2 - y1))
    if is_river and (ar < 0.15 or ar > 2.4):
        return None

    patch = np.clip(sub[y1:y2, x1:x2], 0, 255).astype(np.uint8)
    rz = np.asarray(
        Image.fromarray(patch).resize((_IW, _IH), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    rr, gg, bb = rz[:, :, 0], rz[:, :, 1], rz[:, :, 2]
    gy = 0.299 * rr + 0.587 * gg + 0.114 * bb
    gx = np.zeros_like(gy)
    gyy = np.zeros_like(gy)
    gx[:, 1:-1] = 0.5 * (gy[:, 2:] - gy[:, :-2])
    gyy[1:-1, :] = 0.5 * (gy[2:, :] - gy[:-2, :])
    rg = rr - gg
    rb = rr - bb
    c_rms = float(np.sqrt(0.5 * (np.mean(rg * rg) + np.mean(rb * rb))))

    rbg = float(np.percentile(gy, 85))
    sil = (
        (gy < rbg - 35.0)
        | ((rr - gg > 28.0) & (rr - bb > 28.0))
        | ((gg - rr > 20.0) & (gg - bb > 10.0))
    ).astype(np.float32)

    return _InkTemplate(
        code="",
        tile_id=-1,
        is_blank=False,
        gray=_norm_vec(gy).reshape(-1),
        grad=_norm_vec(np.stack([gx, gyy], axis=0)).reshape(-1),
        chroma=_norm_vec(np.stack([rg, rb], axis=0)).reshape(-1),
        sil=_norm_vec(sil).reshape(-1),
        ar=ar,
        c_rms=c_rms,
    )


def _trim_unrotated_river_bevel(crop_bgr: np.ndarray, is_side: bool = False) -> np.ndarray:
    """在旋转前剔除牌底 3D 橙黄/灰白厚度侧面（雀魂视角下厚度侧面总在未旋转坐标底部）。"""
    if crop_bgr.size == 0:
        return crop_bgr
    rgb = crop_bgr[:, :, ::-1].astype(np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    orange = _orange_bevel_mask(rgb)
    rw = ((lum > 148.0) & (sat < 52.0) & (~orange)).mean(axis=1)
    ys = np.where(rw > 0.34)[0]
    if len(ys) < 12:
        return crop_bgr
    y_top, y_bot = int(ys[0]), int(ys[-1]) + 1
    face_h = y_bot - y_top

    # 剔除底边紧贴的橙色侧面带或较暗 3D 厚边
    if not is_side:
        rim_lo = y_top + int(face_h * 0.62)
        ym = lum.mean(axis=1)
        if y_bot - rim_lo >= 4:
            org_r = orange[rim_lo:y_bot].mean(axis=1)
            org_hits = np.where(org_r > 0.20)[0]
            if len(org_hits):
                y_bot = rim_lo + int(org_hits[0])
            elif y_bot - rim_lo >= 4:
                peak = float(np.percentile(ym[rim_lo:y_bot], 90))
                br = np.where(ym[rim_lo:y_bot] >= peak - 14.0)[0]
                if len(br):
                    y_bot = rim_lo + int(br[-1]) + 1
    else:
        ym = lum.mean(axis=1)
        if face_h >= 24:
            tail = y_top + int(face_h * 0.70)
            org_r = orange[tail:y_bot].mean(axis=1)
            org_hits = np.where(org_r > 0.20)[0]
            if len(org_hits):
                y_bot = tail + int(org_hits[0])
            else:
                peak = float(np.percentile(ym[y_top:tail], 85))
                flat_drop = np.where(ym[tail:y_bot] < peak - 20.0)[0]
                if len(flat_drop) >= 3:
                    y_bot = tail + int(flat_drop[0])

    if y_bot <= y_top + 8:
        return crop_bgr
    sub_lum = lum[y_top:y_bot]
    sub_sat = sat[y_top:y_bot]
    sub_org = orange[y_top:y_bot]
    cw = ((sub_lum > 148.0) & (sub_sat < 52.0) & (~sub_org)).mean(axis=0)
    xs = np.where(cw > 0.30)[0]
    if len(xs) >= 10:
        return crop_bgr[y_top:y_bot, int(xs[0]) : int(xs[-1]) + 1]
    return crop_bgr[y_top:y_bot, :]


def _split_span_by_valleys(
    profile: np.ndarray,
    start: int,
    end: int,
    expected_pitch: float,
    min_piece: int = 12,
    allow_sideways: bool = False,
) -> List[Tuple[int, int]]:
    """按暗缝谷值与预期牌宽/牌高切分粘贴区间，尽可能保留横置立直/副露牌完整不被拦腰切断。"""
    span = end - start
    if span <= expected_pitch * (1.58 if allow_sideways else 1.45):
        return [(start, end)]

    # 优先寻找真正显著的暗缝极小值（避免把宽横置牌硬切成两半）
    if allow_sideways and span <= expected_pitch * 2.15:
        seg = profile[start:end]
        p75 = float(np.percentile(seg, 75))
        lo = start + max(min_piece, int(round(expected_pitch * 0.60)))
        hi = end - max(min_piece, int(round(expected_pitch * 0.60)))
        if hi > lo:
            sub = profile[lo : hi + 1]
            min_idx = lo + int(np.argmin(sub))
            if float(profile[min_idx]) < p75 - 16.0:
                return [(start, min_idx), (min_idx, end)]
            return [(start, end)]

    n = max(1, int(round(span / expected_pitch)))
    if n <= 1:
        return [(start, end)]
    cuts = [start]
    step = span / float(n)
    win = max(3, int(round(step * 0.24)))
    for k in range(1, n):
        approx = int(round(start + k * step))
        lo = max(cuts[-1] + min_piece, approx - win)
        hi = min(end - min_piece, approx + win)
        if hi >= lo:
            best_x = lo + int(np.argmin(profile[lo : hi + 1]))
        else:
            best_x = min(max(cuts[-1] + 1, approx), end - 1)
        cuts.append(best_x)
    cuts.append(end)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def _split_tall_band(
    white: np.ndarray,
    orange: np.ndarray,
    lum: np.ndarray,
    start: int,
    end: int,
    expected_span: float,
    axis: int,
) -> List[Tuple[int, int]]:
    """若两排河牌因橙色厚度过淡而粘连在一起，按 (白底率 - 橙边率) 谷值强制分开。"""
    span = end - start
    if span <= expected_span * 1.55:
        return [(start, end)]
    score = (white.mean(axis=axis) - orange.mean(axis=axis) * 1.8) + (lum.mean(axis=axis) / 255.0) * 0.35
    return _split_span_by_valleys(
        score * 100.0,
        start,
        end,
        expected_span,
        min_piece=max(16, int(round(expected_span * 0.55))),
        allow_sideways=False,
    )


def _segment_river_tiles(
    roi_bgr: np.ndarray,
    is_side: bool,
) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    """
    在单家牌河 ROI 中切分出全部白色牌面候选：
    - 显式利用橙黄 3D 厚度侧面隔开上下/左右紧贴的两排牌，避免整行合并导致漏检
    - 支持每排独立白底统计，避免短排（1~2张）稀释长排（6张）导致整排消失
    - 自动跳过蓝色桌布、橙色牌背与暗灰中央点数框
    """
    if roi_bgr.size == 0:
        return []
    rgb = roi_bgr[:, :, ::-1].astype(np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    orange = _orange_bevel_mask(rgb)
    white = (lum > 152.0) & (sat < 52.0) & (~orange)
    h, w = white.shape
    scale = w / 414.0 if not is_side else h / 250.0
    out: List[Tuple[Tuple[int, int, int, int], np.ndarray]] = []

    if not is_side:
        row_w = white.mean(axis=1)
        row_o = orange.mean(axis=1)
        # 用 max_gap=1 严格保持橙色厚度带（row_o >= 0.20）断开上下两排！
        row_active = (row_w > 0.065) & (row_o < 0.20)
        raw_rows = _find_contiguous_true_intervals(row_active, max_gap=1)
        est_rh = 46.0 * max(0.5, scale)
        row_ivs: List[Tuple[int, int]] = []
        for ry1, ry2 in raw_rows:
            if (ry2 - ry1) < max(20, int(round(26 * scale))):
                continue
            row_ivs.extend(_split_tall_band(white, orange, lum, ry1, ry2, est_rh, axis=1))

        for y1, y2 in row_ivs:
            rh = y2 - y1
            if rh < max(20, int(round(26 * scale))):
                continue
            sub_w = white[y1:y2, :]
            if float(sub_w.mean()) < 0.065:
                continue
            col_prof = lum[y1:y2, :].mean(axis=0)
            mh = max(2, int(round(rh * 0.20)))
            col_active = (
                (sub_w.mean(axis=0) > 0.24)
                | (sub_w[:mh, :].mean(axis=0) > 0.30)
                | (sub_w[-mh:, :].mean(axis=0) > 0.30)
            )
            col_ivs = _find_contiguous_true_intervals(col_active, max_gap=1)
            est_w = (48.0 if rh >= int(round(44 * scale)) else 42.0) * max(0.5, scale)
            for x1, x2 in col_ivs:
                if (x2 - x1) < max(22, int(round(26 * scale))):
                    continue
                for sx1, sx2 in _split_span_by_valleys(
                    col_prof,
                    x1,
                    x2,
                    est_w,
                    min_piece=max(18, int(round(24 * scale))),
                    allow_sideways=True,
                ):
                    sw = sx2 - sx1
                    if sw < max(22, int(round(26 * scale))):
                        continue
                    out.append(((sx1, y1, sx2, y2), roi_bgr[y1:y2, sx1:sx2]))
    else:
        col_w = white.mean(axis=0)
        col_o = orange.mean(axis=0)
        col_active = (col_w > 0.055) & (col_o < 0.20)
        raw_cols = _find_contiguous_true_intervals(col_active, max_gap=1)
        est_cw = 62.0 * max(0.5, w / 280.0)
        col_ivs: List[Tuple[int, int]] = []
        for cx1, cx2 in raw_cols:
            if (cx2 - cx1) < max(28, int(round(36 * scale))):
                continue
            col_ivs.extend(_split_tall_band(white, orange, lum, cx1, cx2, est_cw, axis=0))

        for x1, x2 in col_ivs:
            cw = x2 - x1
            if cw < max(28, int(round(36 * scale))):
                continue
            sub_w = white[:, x1:x2]
            if float(sub_w.mean()) < 0.055:
                continue
            row_prof = (lum[:, x1:x2] - orange[:, x1:x2].astype(np.float32) * 80.0).mean(axis=1)
            mw = max(2, int(round(cw * 0.18)))
            row_active = (
                (sub_w.mean(axis=1) > 0.25)
                | (sub_w[:, :mw].mean(axis=1) > 0.30)
                | (sub_w[:, -mw:].mean(axis=1) > 0.30)
            )
            row_ivs = _find_contiguous_true_intervals(row_active, max_gap=1)
            est_h = 33.0 * max(0.5, scale)
            for y1, y2 in row_ivs:
                if (y2 - y1) < max(16, int(round(20 * scale))):
                    continue
                for sy1, sy2 in _split_span_by_valleys(
                    row_prof,
                    y1,
                    y2,
                    est_h,
                    min_piece=max(14, int(round(18 * scale))),
                    allow_sideways=True,
                ):
                    sh = sy2 - sy1
                    if sh < max(16, int(round(20 * scale))):
                        continue
                    if sh < 0.34 * cw:
                        continue
                    out.append(((x1, sy1, x2, sy2), roi_bgr[sy1:sy2, x1:x2]))
    return out


def _deskew_perspective_strip(
    bgr: np.ndarray,
    x0_norm: float,
    x1_norm: float,
    beta_norm: float,
    roi_h_norm: float = 0.158,
) -> np.ndarray:
    """
    针对雀魂底部 3D 单点透视（灭点 x_vp = 0.50）做快速水平反剪切校正，
    使右下角倾斜副露牌（含远端第二/三组副露）恢复笔直竖立。
    """
    if abs(beta_norm) < 1e-4 or bgr.size == 0:
        return bgr
    h, w = bgr.shape[:2]
    span_norm = max(1e-4, x1_norm - x0_norm)
    x_vp = (0.50 - x0_norm) / span_norm * float(w)
    frame_h_px = float(h) / max(0.05, float(roi_h_norm))
    beta_px = float(beta_norm) / max(1.0, frame_h_px)
    y_ref = float(h) * 0.55

    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    src_x = x_vp + (xs - x_vp) * (1.0 + beta_px * (ys - y_ref))

    x0 = np.floor(src_x).astype(np.int32)
    fx = (src_x - x0).astype(np.float32)[..., None]
    x1 = x0 + 1
    valid = (x0 >= 0) & (x1 < w)
    row_idx = np.arange(h, dtype=np.int32)[:, None]
    p0 = bgr[row_idx, np.clip(x0, 0, w - 1)].astype(np.float32)
    p1 = bgr[row_idx, np.clip(x1, 0, w - 1)].astype(np.float32)
    out = p0 * (1.0 - fx) + p1 * fx
    out[~valid] = 0.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _auto_deskew_self_meld_roi(
    roi_bgr: np.ndarray,
    roi_x_range: Tuple[float, float],
    roi_h_norm: float = 0.158,
) -> np.ndarray:
    """自动估计最优透视参数 beta_norm（最大化垂直牌边列投影梯度能量）；无倾斜合成图自动取 0。"""
    x0_norm, x1_norm = roi_x_range
    if roi_bgr.size == 0 or (x1_norm - x0_norm) < 0.04:
        return roi_bgr

    def _edge_energy(img: np.ndarray) -> Tuple[float, bool]:
        rgb = img[:, :, ::-1].astype(np.float32)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        org = _orange_bevel_mask(rgb)
        white = ((lum > 152.0) & (sat < 52.0) & (~org)).astype(np.float32)
        ys = np.where(white.mean(axis=1) > 0.06)[0]
        if len(ys) < 20:
            return 0.0, False
        y_lo = int(ys[0] + (ys[-1] - ys[0]) * 0.30)
        y_hi = int(ys[-1]) + 1
        col_w = white[y_lo:y_hi].mean(axis=0)
        dx = np.diff(col_w)
        return float(np.sum(dx * dx)), True

    best_beta = 0.0
    best_score, ok = _edge_energy(roi_bgr)
    if not ok:
        return roi_bgr
    for beta in (0.20, 0.32, 0.40, 0.48, 0.56):
        cand = _deskew_perspective_strip(roi_bgr, x0_norm, x1_norm, beta, roi_h_norm)
        sc, _ = _edge_energy(cand)
        if sc > best_score:
            best_score = sc
            best_beta = beta
    if best_beta > 0.0:
        for delta in (-0.06, -0.03, 0.03, 0.06):
            beta = best_beta + delta
            if beta <= 0.02:
                continue
            cand = _deskew_perspective_strip(roi_bgr, x0_norm, x1_norm, beta, roi_h_norm)
            sc, _ = _edge_energy(cand)
            if sc > best_score:
                best_score = sc
                best_beta = beta
    return _deskew_perspective_strip(roi_bgr, x0_norm, x1_norm, best_beta, roi_h_norm)


def _trim_self_meld_face_bevel(crop_bgr: np.ndarray) -> np.ndarray:
    """
    裁剪自家副露牌面的 3D 灰白前厚度边、侧边阴影与底部橙色侧面，
    使用 92 分位亮度识别纯白牌面行/列，防止误切 6p/7p 等下半区的红/黑墨迹。
    """
    if crop_bgr.size == 0:
        return crop_bgr
    rgb = crop_bgr[:, :, ::-1].astype(np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    org = _orange_bevel_mask(rgb)
    h, w = lum.shape
    if h < 16 or w < 16:
        return crop_bgr
    y_ref1, y_ref2 = int(h * 0.08), max(int(h * 0.08) + 1, int(h * 0.65))
    x_ref1, x_ref2 = int(w * 0.08), max(int(w * 0.08) + 1, int(w * 0.92))
    # 钳制参考白电平 <= 228，避免高光/宝牌闪光 (255) 导致把正常白面 (223) 当作阴影边裁掉
    face_ref = min(228.0, float(np.percentile(lum[y_ref1:y_ref2, x_ref1:x_ref2], 85)))
    if face_ref < 150.0:
        return crop_bgr

    row_p92 = np.percentile(lum, 92, axis=1)
    row_org = org.mean(axis=1)
    ys = np.where((row_p92 >= face_ref - 15.0) & (row_org < 0.25))[0]
    y1, y2 = (int(ys[0]), int(ys[-1]) + 1) if len(ys) >= 12 else (0, h)
    if y2 - y1 < 12:
        return crop_bgr

    sub_lum = lum[y1:y2]
    sub_org = org[y1:y2]
    col_p92 = np.percentile(sub_lum, 92, axis=0)
    col_org = sub_org.mean(axis=0)
    xs = np.where((col_p92 >= face_ref - 15.0) & (col_org < 0.25))[0]
    x1, x2 = (int(xs[0]), int(xs[-1]) + 1) if len(xs) >= 12 else (0, w)
    return crop_bgr[y1:y2, x1:x2]


def _segment_self_meld_tiles(
    roi_bgr: np.ndarray,
    roi_x_range: Optional[Tuple[float, float]] = None,
    roi_h_norm: float = 0.158,
) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    """切分自家右下角副露（吃/碰/明杠）的白色牌面（兼容 3D 透视自动校正、竖放牌与横置鸣牌，忽略橙色暗杠牌背与绿条）。"""
    if roi_bgr.size == 0:
        return []
    work_bgr = (
        _auto_deskew_self_meld_roi(roi_bgr, roi_x_range=roi_x_range, roi_h_norm=roi_h_norm)
        if roi_x_range is not None
        else roi_bgr
    )
    rgb = work_bgr[:, :, ::-1].astype(np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    orange = _orange_bevel_mask(rgb)
    white = (lum > 152.0) & (sat < 52.0) & (~orange)
    h, w = white.shape
    scale = h / 160.0

    row_ivs = [
        iv
        for iv in _find_contiguous_true_intervals(white.mean(axis=1) > 0.06, max_gap=2)
        if (iv[1] - iv[0]) >= max(24, int(round(36 * scale)))
    ]
    if not row_ivs:
        return []
    y1, y2 = max(row_ivs, key=lambda iv: (iv[1] - iv[0]) * float(white[iv[0] : iv[1]].mean()))
    rh = y2 - y1
    # 使用行带下半 70% 计算列投影，避免较矮的横置牌被上方蓝布稀释；
    # 结合紧贴底边的 5px 纯白边距条带（所有竖/横牌共享底边），防止「东/中/2s/4s/5s」内部白缝/粗竖画把牌切半，同时用 max_gap=0 与 0.86 阈值保留真实暗竖缝
    y_lo = y1 + int(rh * 0.30)
    sub_w = white[y_lo:y2, :]
    col_prof = lum[y_lo:y2, :].mean(axis=0)
    row_w_low = sub_w.mean(axis=1)
    valid_bm = np.where(row_w_low > 0.25)[0]
    bm_end = (int(valid_bm[-1]) + 1) if len(valid_bm) else sub_w.shape[0]
    bm_start = max(0, bm_end - max(3, min(4, int(round(rh * 0.06)))))
    col_active = (sub_w.mean(axis=0) > 0.26) | (sub_w[bm_start:bm_end, :].mean(axis=0) > 0.75)
    col_ivs = _find_contiguous_true_intervals(col_active, max_gap=0)
    est_w = 56.0 * max(0.5, scale)
    out: List[Tuple[Tuple[int, int, int, int], np.ndarray]] = []
    for x1, x2 in col_ivs:
        if (x2 - x1) < max(26, int(round(32 * scale))):
            continue
        for sx1, sx2 in _split_span_by_valleys(
            col_prof,
            x1,
            x2,
            est_w,
            min_piece=max(24, int(round(30 * scale))),
            allow_sideways=True,
        ):
            sw = sx2 - sx1
            if sw < max(26, int(round(32 * scale))):
                continue
            tw = white[y1:y2, sx1:sx2]
            ry = np.where(tw.mean(axis=1) > 0.30)[0]
            if len(ry) < max(20, int(round(28 * scale))):
                continue
            ty1 = max(0, y1 + int(ry[0]) - 2)
            ty2 = min(h, y1 + int(ry[-1]) + 2)
            out.append(((sx1, ty1, sx2, ty2), work_bgr[ty1:ty2, sx1:sx2]))
    return out


class TableScanner:
    """
    全局牌河与副露可见牌扫描器：
    - 复用立牌模板提取紧致墨迹包围盒特征，兼容 3D 透视、0/90/180/270 度旋转与横置牌
    - 橙黄 3D 厚边分隔多排河牌，避免短排/长排粘连漏检
    - 支持四家吃/碰/杠副露扫描（自家副露动态跳过站立手牌区）
    - 按区域做帧差缩略图缓存（无变动时 0 耗时），并做全局 <=4 张一致性裁剪
    """

    def __init__(
        self,
        templates_dir: Path,
        river_rois: Optional[Dict[str, Tuple[float, float, float, float]]] = None,
        meld_rois: Optional[Dict[str, Tuple[float, float, float, float]]] = None,
        min_score: float = 0.36,
        min_margin: float = 0.06,
    ) -> None:
        self.templates_dir = Path(templates_dir)
        self.river_rois = dict(river_rois or DEFAULT_RIVER_ROIS)
        self.meld_rois = dict(meld_rois or DEFAULT_MELD_ROIS)
        self.min_score = float(min_score)
        self.min_margin = float(min_margin)

        self._meta: List[Tuple[str, int, float]] = []
        self._t_gray: Optional[np.ndarray] = None
        self._t_grad: Optional[np.ndarray] = None
        self._t_chroma: Optional[np.ndarray] = None
        self._t_sil: Optional[np.ndarray] = None
        self._t_ar: Optional[np.ndarray] = None
        self._t_crms: Optional[np.ndarray] = None

        self._seat_thumbs: Dict[str, np.ndarray] = {}
        self._seat_cache: Dict[str, List[Tuple[str, int, float]]] = {}
        self._meld_thumbs: Dict[str, np.ndarray] = {}
        self._meld_cache: Dict[str, List[Tuple[str, int, float]]] = {}
        self.reload_templates()

    def reload_templates(self) -> int:
        self._meta.clear()
        self.reset_cache()
        self._t_gray = None
        self._t_grad = None
        self._t_chroma = None
        self._t_sil = None
        self._t_ar = None
        self._t_crms = None

        if not self.templates_dir.exists():
            return 0

        gs, grs, cs, ss, ars, crms = [], [], [], [], [], []
        seen_codes = set()
        for p in sorted(self.templates_dir.glob("*.png")):
            code = p.stem.split("__")[0].lower()
            if "__" in p.stem or code in seen_codes:
                continue
            try:
                tid, _ = code_to_tile(code)
            except ValueError:
                continue
            try:
                bgr = np.asarray(Image.open(p).convert("RGB"))[:, :, ::-1].copy()
            except Exception:
                continue
            feat = _extract_ink_features(bgr, is_river=False)
            if feat is None or feat.is_blank:
                continue
            seen_codes.add(code)
            self._meta.append((code, tid, feat.ar))
            gs.append(feat.gray)
            grs.append(feat.grad)
            cs.append(feat.chroma)
            ss.append(feat.sil)
            ars.append(feat.ar)
            crms.append(feat.c_rms)

        if self._meta:
            self._t_gray = np.stack(gs, axis=0)
            self._t_grad = np.stack(grs, axis=0)
            self._t_chroma = np.stack(cs, axis=0)
            self._t_sil = np.stack(ss, axis=0)
            self._t_ar = np.array(ars, dtype=np.float32)
            self._t_crms = np.array(crms, dtype=np.float32)
        return len(self._meta)

    def reset_cache(self) -> None:
        self._seat_thumbs.clear()
        self._seat_cache.clear()
        self._meld_thumbs.clear()
        self._meld_cache.clear()

    def _score_face(self, face_bgr: np.ndarray) -> Optional[Tuple[str, int, float, float]]:
        """返回 (best_code, best_tid, best_score, margin) 或白板 ('5z', 31, 0.90, 0.50)。"""
        qf = _extract_ink_features(face_bgr, is_river=True)
        if qf is None:
            return None
        if qf.is_blank:
            return ("5z", 31, 0.90, 0.50)

        sg = self._t_gray @ qf.gray
        sgr = self._t_grad @ qf.grad
        ssil = self._t_sil @ qf.sil
        raw_c = self._t_chroma @ qf.chroma
        both_low_c = (self._t_crms < 7.0) & (qf.c_rms < 7.0)
        er = np.minimum(self._t_crms, qf.c_rms) / (np.maximum(self._t_crms, qf.c_rms) + 1e-6)
        sc = np.where(both_low_c, 1.0, raw_c * (0.4 + 0.6 * er))
        ar_pen = np.minimum(0.25, np.abs(self._t_ar - qf.ar) * 0.35)
        comb = 0.30 * sg + 0.22 * sgr + 0.24 * ssil + 0.24 * sc - ar_pen

        best_idx = int(np.argmax(comb))
        best_sc = float(comb[best_idx])
        best_code, best_tid, _ = self._meta[best_idx]
        other_scores = np.where(
            np.array([m[1] != best_tid for m in self._meta], dtype=bool),
            comb,
            -9.0,
        )
        second_sc = float(other_scores.max()) if len(other_scores) else 0.0
        return (best_code, best_tid, best_sc, best_sc - second_sc)

    def _classify_crop(
        self,
        crop_bgr: np.ndarray,
        seat: str,
        box: Tuple[int, int, int, int],
        roi_shape: Tuple[int, int],
        is_meld: bool = False,
    ) -> Optional[Tuple[str, int, float]]:
        if self._t_gray is None or not self._meta:
            return None
        is_side = seat in ("kamicha", "shimocha")
        rh, rw = roi_shape
        bx1, by1, bx2, by2 = box
        cw, ch = (bx2 - bx1), (by2 - by1)
        if by2 >= rh - 1 and is_side and ch < 22:
            return None
        if (by1 <= 0 or bx1 <= 0 or bx2 >= rw) and (ch < 22 or cw < 22):
            return None

        if is_meld and seat == "self":
            ar_box = cw / float(max(1, ch))
            if ar_box < 0.50 or ar_box > 1.75:
                return None
            face0 = _trim_self_meld_face_bevel(crop_bgr)
        else:
            face0 = _trim_unrotated_river_bevel(crop_bgr, is_side=is_side)
        base_k = _SEAT_ROT_K.get(seat, 0)

        looks_sideways = (cw > ch * 1.10) if not is_side else (ch > cw * 0.86)
        rot_candidates: List[Tuple[int, float]] = [(base_k, 0.0)]
        if looks_sideways or is_meld:
            rot_candidates.append(((base_k + 3) % 4, 0.02))
            rot_candidates.append(((base_k + 1) % 4, 0.02))

        eff_min = self.min_score if (not is_side) else max(self.min_score, 0.39)
        if is_meld and seat != "self":
            eff_min = max(eff_min, 0.48)
        elif is_meld and seat == "self":
            eff_min = max(eff_min, 0.42)

        best_valid: Optional[Tuple[str, int, float]] = None
        for k, pen in rot_candidates:
            face = np.rot90(face0, k=k).copy() if k else face0
            res = self._score_face(face)
            if res is None:
                continue
            code, tid, sc, gap = res
            if code == "5z" and tid == 31 and sc == 0.90:
                ar_box = cw / float(max(1, ch))
                if is_side and not (ch >= 26 and 1.25 <= ar_box <= 2.30):
                    continue
                if (not is_side) and not (ch >= 30 and 0.55 <= ar_box <= 1.65):
                    continue
                if k != base_k:
                    continue
            need_sc = eff_min + pen
            need_gap = (0.08 if (is_meld and seat != "self") else self.min_margin) + (0.01 if k != base_k else 0.0)
            if sc >= need_sc and gap >= need_gap:
                if best_valid is None or (sc - pen) > best_valid[2]:
                    best_valid = (code, tid, round(sc - pen, 4))
        return best_valid

    def scan_frame(
        self,
        frame_bgr: np.ndarray,
        hand_counts: Optional[List[int]] = None,
        dora_indicators: Optional[List[int]] = None,
        force: bool = False,
        hand_right_norm_x: Optional[float] = None,
        scan_melds: bool = True,
    ) -> RiverScanResult:
        """
        扫描整帧客户区中的四家牌河与四家副露（吃/碰/杠），
        返回高精度过滤且满足全局 <=4 张约束的结果。
        """
        res = RiverScanResult()
        if self._t_gray is None or frame_bgr.size == 0:
            return res

        all_items: List[Tuple[str, bool, str, int, float]] = []

        # 1. 四家牌河
        for seat, roi in self.river_rois.items():
            sub = crop_normalized_roi(frame_bgr, roi)
            if sub.size == 0:
                continue
            thumb = sub[::4, ::4]
            prev = self._seat_thumbs.get(seat)
            same = (
                not force
                and prev is not None
                and prev.shape == thumb.shape
                and float(np.abs(thumb.astype(np.int16) - prev.astype(np.int16)).mean()) < 1.5
            )
            if same and seat in self._seat_cache:
                seat_items = self._seat_cache[seat]
            else:
                boxes = _segment_river_tiles(sub, is_side=seat in ("kamicha", "shimocha"))
                seat_items = []
                for box, crop in boxes:
                    cls = self._classify_crop(crop, seat, box, sub.shape[:2], is_meld=False)
                    if cls is not None:
                        seat_items.append(cls)
                self._seat_thumbs[seat] = thumb.copy()
                self._seat_cache[seat] = seat_items

            for code, tid, sc in seat_items:
                all_items.append((seat, False, code, tid, sc))

        # 2. 四家副露（吃/碰/杠）
        if scan_melds:
            for seat, roi in self.meld_rois.items():
                eff_roi = roi
                if seat == "self":
                    min_x = max(roi[0], float(hand_right_norm_x)) if hand_right_norm_x is not None else 0.72
                    end_x = min(0.965, roi[0] + roi[2])
                    if end_x - min_x < 0.06:
                        continue
                    eff_roi = (min_x, roi[1], end_x - min_x, roi[3])
                sub = crop_normalized_roi(frame_bgr, eff_roi)
                if sub.size == 0 or sub.shape[0] < 24 or sub.shape[1] < 24:
                    continue
                thumb = sub[::4, ::4]
                prev = self._meld_thumbs.get(seat)
                same = (
                    not force
                    and prev is not None
                    and prev.shape == thumb.shape
                    and float(np.abs(thumb.astype(np.int16) - prev.astype(np.int16)).mean()) < 1.5
                )
                if same and seat in self._meld_cache:
                    meld_items = self._meld_cache[seat]
                else:
                    if seat == "self":
                        boxes = _segment_self_meld_tiles(
                            sub,
                            roi_x_range=(eff_roi[0], eff_roi[0] + eff_roi[2]),
                            roi_h_norm=eff_roi[3],
                        )
                    else:
                        boxes = _segment_river_tiles(sub, is_side=seat in ("kamicha", "shimocha"))
                    meld_items = []
                    for box, crop in boxes:
                        cls = self._classify_crop(crop, seat, box, sub.shape[:2], is_meld=True)
                        if cls is not None:
                            meld_items.append(cls)
                    self._meld_thumbs[seat] = thumb.copy()
                    self._meld_cache[seat] = meld_items

                for code, tid, sc in meld_items:
                    all_items.append((seat, True, code, tid, sc))

        # 3. 全局 <= 4 张一致性裁剪（扣除手牌与宝牌指示牌后，优先保留高置信牌河/副露）
        base_counts = [0] * 34
        if hand_counts:
            for tid, c in enumerate(hand_counts):
                base_counts[tid] += c
        if dora_indicators:
            for tid in dora_indicators:
                if 0 <= tid < 34:
                    base_counts[tid] += 1

        by_tid: Dict[int, List[Tuple[int, str, bool, str, int, float]]] = {}
        for idx, item in enumerate(all_items):
            by_tid.setdefault(item[3], []).append((idx, *item))

        kept_riv: Dict[str, List[Tuple[int, str, int, float]]] = {
            s: [] for s in ("self", "kamicha", "toimen", "shimocha")
        }
        kept_mld: Dict[str, List[Tuple[int, str, int, float]]] = {
            s: [] for s in ("self", "kamicha", "toimen", "shimocha")
        }
        for tid, group in by_tid.items():
            allowed = max(0, 4 - base_counts[tid])
            if allowed <= 0:
                continue
            if len(group) > allowed:
                group = sorted(group, key=lambda x: x[5], reverse=True)[:allowed]
            for idx, seat, is_m, code, t_id, sc in group:
                if is_m:
                    kept_mld[seat].append((idx, code, t_id, sc))
                else:
                    kept_riv[seat].append((idx, code, t_id, sc))

        for seat in ("self", "kamicha", "toimen", "shimocha"):
            kr = sorted(kept_riv[seat], key=lambda x: x[0])
            km = sorted(kept_mld[seat], key=lambda x: x[0])
            res.discards[seat] = [t_id for _, _, t_id, _ in kr]
            res.discard_codes[seat] = [code for _, code, _, _ in kr]
            res.discard_scores[seat] = [sc for _, _, _, sc in kr]
            res.melds[seat] = [t_id for _, _, t_id, _ in km]
            res.meld_codes[seat] = [code for _, code, _, _ in km]
            res.meld_scores[seat] = [sc for _, _, _, sc in km]
        return res
