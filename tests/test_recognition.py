"""手牌切分、多特征抗偏移识别、自动 ROI 定位、时序稳定器与运行时端到端测试."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from src.capture import HandStabilizer, crop_normalized_roi
from src.recorder import SessionRecorder
from src.tile_segmenter import (
    FastSlotRecognizer,
    TileSlot,
    auto_locate_hand_roi,
    segment_hand_tiles,
)
from web_monitor import MonitorRuntime

BACK_COLORS = {
    "orange": (218, 128, 38),
    "blue": (52, 118, 198),
    "green": (58, 148, 86),
    "white": (222, 224, 228),
}


def _draw_synthetic_tile(
    code: str,
    tile_w: int = 62,
    face_h: int = 78,
    back_color: Tuple[int, int, int] = (218, 128, 38),
    dim: float = 1.0,
) -> np.ndarray:
    """绘制一张风格接近雀魂的立牌 BGR 图像（顶部彩色牌背 + 白底牌面 + 辨识图案）。"""
    back_h = max(8, int(round(face_h * 0.18)))
    total_h = back_h + face_h
    img = Image.new("RGB", (tile_w, total_h), (24, 62, 48))
    draw = ImageDraw.Draw(img)

    # 顶部彩色牌背
    draw.rectangle([1, 0, tile_w - 2, back_h], fill=back_color)
    # 白色牌面主体 + 左右暗缝边框
    draw.rectangle([0, back_h, tile_w - 1, total_h - 1], fill=(242, 240, 234))
    draw.line([(0, back_h), (0, total_h - 1)], fill=(125, 122, 115), width=2)
    draw.line([(tile_w - 1, back_h), (tile_w - 1, total_h - 1)], fill=(125, 122, 115), width=1)
    draw.line([(0, total_h - 1), (tile_w - 1, total_h - 1)], fill=(135, 130, 122), width=2)

    digit = int(code[0])
    suit = code[1]
    is_aka = digit == 0
    num = 5 if is_aka else digit

    cx = tile_w // 2
    fy1 = back_h + 6
    fy2 = total_h - 8
    fh = fy2 - fy1
    fw = tile_w - 14

    if suit == "m":
        # 万子：顶部黑色数字条形结构 + 底部红色“万”字框
        top_col = (210, 32, 32) if is_aka else (24, 26, 30)
        bot_col = (205, 30, 30)
        bars = max(1, (num + 1) // 2)
        for i in range(bars):
            y = fy1 + 4 + i * max(4, int(fh * 0.10))
            x_off = (num % 3) * 3 + i
            draw.rectangle([12 + x_off, y, tile_w - 12 - (i % 2) * 4, y + 4], fill=top_col)
        # 下部红色特征图案（按数字微调形状，确保 1m..9m 可分）
        for j in range(num):
            rx = 12 + (j % 3) * int(fw / 3.2)
            ry = fy1 + int(fh * 0.48) + (j // 3) * int(fh * 0.14)
            draw.rectangle([rx, ry, rx + 7, ry + 7], fill=bot_col)
        if is_aka:
            draw.ellipse([tile_w - 16, fy1 + 2, tile_w - 8, fy1 + 10], fill=(225, 20, 20))
    elif suit == "p":
        # 筒子：圆点阵列；赤五 0p 全部高亮红圆
        dot_r = max(3, int(min(fw, fh) * 0.12))
        positions = [
            (0.25, 0.22), (0.75, 0.22),
            (0.25, 0.50), (0.75, 0.50),
            (0.25, 0.78), (0.75, 0.78),
            (0.50, 0.34), (0.50, 0.66),
            (0.50, 0.50),
        ]
        # 特殊区分 1p
        if num == 1:
            rr = int(min(fw, fh) * 0.34)
            draw.ellipse([cx - rr, (fy1 + fy2) // 2 - rr, cx + rr, (fy1 + fy2) // 2 + rr], fill=(32, 68, 168))
            draw.ellipse([cx - rr // 2, (fy1 + fy2) // 2 - rr // 2, cx + rr // 2, (fy1 + fy2) // 2 + rr // 2], fill=(205, 42, 42))
        else:
            sel = positions[:num]
            for idx, (px, py) in enumerate(sel):
                dx = int(7 + px * fw)
                dy = int(fy1 + py * fh)
                if is_aka:
                    col = (228, 22, 22)
                elif idx == num - 1 and num == 5:
                    col = (210, 35, 35)
                elif idx % 2 == 0:
                    col = (30, 62, 162)
                else:
                    col = (36, 132, 66)
                draw.ellipse([dx - dot_r, dy - dot_r, dx + dot_r, dy + dot_r], fill=col)
    elif suit == "s":
        # 索子：竖条竹节；赤五 0s 全红，普通 5s 绿为主仅中间红
        if num == 1:
            draw.polygon([(cx, fy1 + 6), (tile_w - 10, fy1 + fh // 2), (cx, fy2 - 4), (10, fy1 + fh // 2)], fill=(38, 138, 72))
            draw.ellipse([cx - 6, fy1 + fh // 2 - 6, cx + 6, fy1 + fh // 2 + 6], fill=(205, 42, 42))
        else:
            cols = min(3, num)
            rows = (num + cols - 1) // cols
            bw = max(4, int(fw / (cols * 1.9)))
            bh = max(6, int(fh / (rows * 1.45)))
            for k in range(num):
                r_i = k // cols
                c_i = k % cols
                bx = int(9 + (c_i + 0.5) * (fw / cols))
                by = int(fy1 + (r_i + 0.5) * (fh / rows))
                if is_aka:
                    col = (228, 22, 22)
                elif num == 5 and k == 2:
                    col = (205, 35, 35)
                elif k % 3 == 0 and num in (2, 3, 4, 6, 8, 9):
                    col = (30, 128, 60)
                else:
                    col = (28, 118, 68)
                draw.rectangle([bx - bw // 2, by - bh // 2, bx + bw // 2, by + bh // 2], fill=col)
    elif suit == "z":
        if num == 5:
            # 白板 (5z)：几乎纯白，仅极浅蓝灰细框
            draw.rectangle([8, fy1 + 4, tile_w - 9, fy2 - 4], outline=(218, 222, 228), width=1)
        elif num == 6:
            # 发 (6z)：鲜绿厚实字符形
            draw.rectangle([14, fy1 + 8, tile_w - 14, fy2 - 8], outline=(24, 152, 62), width=5)
            draw.line([(16, fy1 + fh // 2), (tile_w - 16, fy1 + fh // 2)], fill=(24, 152, 62), width=4)
            draw.line([(cx, fy1 + 10), (cx, fy2 - 10)], fill=(24, 152, 62), width=4)
        elif num == 7:
            # 中 (7z)：鲜红粗十字框
            draw.rectangle([12, fy1 + 12, tile_w - 12, fy2 - 18], outline=(218, 26, 26), width=5)
            draw.line([(cx, fy1 + 4), (cx, fy2 - 4)], fill=(218, 26, 26), width=5)
        else:
            # 东南西北 1z..4z：深灰蓝区分几何笔画
            col = (26, 30, 38)
            draw.rectangle([14, fy1 + 10 + num * 2, tile_w - 14, fy2 - 10 - (4 - num) * 2], outline=col, width=3)
            if num == 1:  # 东
                draw.line([(cx, fy1 + 4), (cx, fy2 - 4)], fill=col, width=4)
                draw.line([(10, fy1 + fh // 2), (tile_w - 10, fy1 + fh // 2)], fill=col, width=3)
            elif num == 2:  # 南
                draw.line([(cx, fy1 + 4), (cx, fy1 + fh // 2)], fill=col, width=4)
                draw.ellipse([18, fy1 + fh // 2 - 4, tile_w - 18, fy2 - 6], outline=col, width=3)
            elif num == 3:  # 西
                draw.line([(10, fy1 + 8), (tile_w - 10, fy1 + 8)], fill=col, width=4)
                draw.line([(cx - 8, fy1 + 8), (cx - 8, fy2 - 10)], fill=col, width=3)
                draw.line([(cx + 8, fy1 + 8), (cx + 8, fy2 - 10)], fill=col, width=3)
            elif num == 4:  # 北
                draw.line([(cx - 10, fy1 + 10), (cx - 10, fy2 - 8)], fill=col, width=4)
                draw.line([(cx + 10, fy1 + 10), (cx + 10, fy2 - 8)], fill=col, width=4)
                draw.line([(10, fy1 + fh // 2), (cx - 10, fy1 + fh // 2 - 4)], fill=col, width=3)
                draw.line([(cx + 10, fy1 + fh // 2 - 4), (tile_w - 10, fy1 + fh // 2)], fill=col, width=3)

    arr = np.asarray(img, dtype=np.float32) * float(dim)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr[:, :, ::-1].copy()


def _compose_hand_roi(
    codes: List[str],
    tile_w: int = 62,
    face_h: int = 78,
    back_name: str = "orange",
    has_tsumo_gap: bool = False,
    hover_idx: Optional[int] = None,
    dim: float = 1.0,
    with_action_buttons: bool = False,
    with_lying_meld: bool = False,
) -> np.ndarray:
    """将一组牌合成接近雀魂底部手牌区的 ROI 图像。"""
    back_color = BACK_COLORS[back_name]
    back_h = max(8, int(round(face_h * 0.18)))
    tile_h = back_h + face_h

    gap_w = int(round(tile_w * 0.34)) if has_tsumo_gap else 0
    meld_w = int(round(tile_w * 2.5)) if with_lying_meld else 0
    pad_x = int(round(tile_w * 0.45))
    top_pad = int(round(face_h * (0.75 if with_action_buttons else 0.38)))
    bot_pad = int(round(face_h * 0.16))

    canvas_w = pad_x * 2 + len(codes) * tile_w + gap_w + meld_w
    canvas_h = top_pad + tile_h + bot_pad
    # 深绿麻将桌布背景
    canvas = np.full((canvas_h, canvas_w, 3), (48, 72, 26), dtype=np.uint8)

    if with_action_buttons:
        # 上方模拟亮白色“吃/碰/跳过”悬浮按钮，不应干扰主手牌带定位
        btn_y1 = 4
        btn_y2 = max(14, top_pad - int(face_h * 0.18))
        if btn_y2 - btn_y1 >= 12:
            for bx in (canvas_w // 2 - 120, canvas_w // 2 + 20):
                canvas[btn_y1:btn_y2, max(0, bx) : min(canvas_w, bx + 86)] = (230, 232, 235)

    x = pad_x
    for i, code in enumerate(codes):
        if has_tsumo_gap and i == len(codes) - 1:
            x += gap_w
        tile = _draw_synthetic_tile(code, tile_w=tile_w, face_h=face_h, back_color=back_color, dim=dim)
        lift = int(round(face_h * 0.20)) if (hover_idx is not None and i == hover_idx) else 0
        ty = max(0, top_pad - lift)
        canvas[ty : ty + tile_h, x : x + tile_w] = tile
        x += tile_w

    if with_lying_meld:
        mx = x + int(round(tile_w * 0.5))
        meld_h = int(round(face_h * 0.52))
        my = top_pad + tile_h - meld_h
        for k in range(3):
            canvas[my : my + meld_h, mx + k * (int(tile_w * 0.72) + 2) : mx + k * (int(tile_w * 0.72) + 2) + int(tile_w * 0.72)] = (238, 236, 230)

    return canvas


def _compose_full_window_1080p(codes: List[str], with_lying_meld: bool = True) -> np.ndarray:
    """合成带浏览器地址栏与 16:9 黑边的 1920x1080 窗口截图。"""
    frame = np.full((1080, 1920, 3), (42, 68, 24), dtype=np.uint8)
    # 顶部浏览器 UI 工具栏
    frame[0:86, :] = (52, 54, 58)
    # 左右黑边
    frame[86:, 0:110] = (12, 12, 14)
    frame[86:, 1810:] = (12, 12, 14)

    hand = _compose_hand_roi(
        codes,
        tile_w=72,
        face_h=92,
        has_tsumo_gap=(len(codes) in (14, 11)),
        with_action_buttons=True,
        with_lying_meld=with_lying_meld,
    )
    hh, hw = hand.shape[:2]
    start_x = 180
    start_y = 1080 - hh - 10
    if start_x + hw <= 1810:
        frame[start_y : start_y + hh, start_x : start_x + hw] = hand
    return frame


class TestSegmentationAndRecognition(unittest.TestCase):
    SAMPLE_14 = ["1m", "2m", "3m", "4m", "5m", "0m", "5p", "0p", "5s", "0s", "5z", "6z", "7z", "1z"]

    def test_segment_all_back_colors_and_scales(self) -> None:
        for back_name in ("orange", "blue", "green", "white"):
            for tile_w, face_h in ((44, 56), (62, 78), (82, 104)):
                roi = _compose_hand_roi(
                    self.SAMPLE_14,
                    tile_w=tile_w,
                    face_h=face_h,
                    back_name=back_name,
                    has_tsumo_gap=True,
                )
                slots = segment_hand_tiles(roi)
                self.assertEqual(
                    len(slots),
                    14,
                    f"back={back_name}, size=({tile_w},{face_h}) got {len(slots)} slots",
                )

    def test_segment_action_buttons_hover_dim_and_counts(self) -> None:
        # 带动作按钮 + 悬停抬起 + 变暗 + 14张
        roi14 = _compose_hand_roi(
            self.SAMPLE_14,
            has_tsumo_gap=True,
            hover_idx=5,
            dim=0.72,
            with_action_buttons=True,
        )
        slots14 = segment_hand_tiles(roi14)
        self.assertEqual(len(slots14), 14)
        # 悬停牌 y1 应明显高于相邻牌
        self.assertLess(slots14[5].box[1], slots14[4].box[1] - 5)

        # 13 张等待态
        roi13 = _compose_hand_roi(self.SAMPLE_14[:13], has_tsumo_gap=False)
        self.assertEqual(len(segment_hand_tiles(roi13)), 13)

        # 11 张（1 副露）+ 右侧矮横置副露不应混入立牌
        roi11 = _compose_hand_roi(
            self.SAMPLE_14[:11],
            has_tsumo_gap=True,
            with_lying_meld=True,
        )
        self.assertEqual(len(segment_hand_tiles(roi11)), 11)

    def test_recognizer_confusable_shift_scale_dim_and_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 生成标准 62x78 模板（含 0m/0p/0s、5m/5p/5s、5z/6z/7z 及密墨 8s/9s/9p）
            codes = [
                "1m", "2m", "3m", "4m", "5m", "0m", "6m", "7m", "8m", "9m",
                "1p", "5p", "0p", "9p",
                "1s", "5s", "0s", "8s", "9s",
                "1z", "2z", "3z", "4z", "5z", "6z", "7z",
            ]
            for c in codes:
                tile = _draw_synthetic_tile(c, tile_w=62, face_h=78)
                Image.fromarray(tile[:, :, ::-1]).save(tdir / f"{c}.png")

            rec = FastSlotRecognizer(templates_dir=tdir, threshold=0.72)
            self.assertEqual(rec.unique_tile_count, len(codes))

            # 1) 缩放 0.8x & 1.25x（模拟浏览器真实画布缩放）+ 暗化 0.72x + 悬停
            base_roi = _compose_hand_roi(
                self.SAMPLE_14,
                tile_w=62,
                face_h=78,
                has_tsumo_gap=True,
                hover_idx=6,
                dim=1.0,
            )
            for scale, dim in ((0.8, 1.0), (1.25, 1.0), (1.0, 0.72)):
                if scale == 1.0:
                    roi = _compose_hand_roi(
                        self.SAMPLE_14,
                        tile_w=62,
                        face_h=78,
                        has_tsumo_gap=True,
                        hover_idx=6,
                        dim=dim,
                    )
                else:
                    nw = int(round(base_roi.shape[1] * scale))
                    nh = int(round(base_roi.shape[0] * scale))
                    roi = np.asarray(
                        Image.fromarray(base_roi[:, :, ::-1]).resize(
                            (nw, nh), Image.Resampling.BILINEAR
                        )
                    )[:, :, ::-1].copy()
                slots = rec.recognize_slots(roi)
                self.assertEqual(len(slots), 14)
                got = [s.code for s in slots]
                self.assertEqual(got, self.SAMPLE_14, f"scale={scale}, dim={dim}, got={got}")

            # 2) 2-3px 非回绕偏移抖动测试（模拟切框略偏/额外边框或裁掉边距）
            for c in ("5p", "0p", "5s", "0s", "5z", "6z", "7z", "9s", "9p"):
                base = _draw_synthetic_tile(c, tile_w=62, face_h=78)
                shifted = np.pad(base, ((3, 0), (2, 0), (0, 0)), mode="edge")[
                    : base.shape[0], : base.shape[1]
                ]
                slots = rec.recognize_crops([shifted])
                self.assertEqual(
                    slots[0].code,
                    c,
                    f"shift jitter failed for {c}: got {slots[0].code} ({slots[0].best_score:.3f})",
                )
                trimmed = base[3:, 2:]
                t_slots = rec.recognize_crops([trimmed])
                self.assertEqual(
                    t_slots[0].code,
                    c,
                    f"trimmed jitter failed for {c}: got {t_slots[0].code} ({t_slots[0].best_score:.3f})",
                )

            # 3) 多样本变体保存 (<code>__2.png)
            dim_tile = _draw_synthetic_tile("5z", tile_w=62, face_h=78, dim=0.55)
            p1 = rec.save_template_sample(dim_tile, "5z", max_variants=4)
            # 确认不覆盖已有的唯一计数
            self.assertEqual(rec.unique_tile_count, len(codes))
            self.assertTrue(p1.exists())

    def test_global_four_copy_conflict_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            for c in ("1m", "2m", "5p", "0p"):
                tile = _draw_synthetic_tile(c, tile_w=62, face_h=78)
                Image.fromarray(tile[:, :, ::-1]).save(tdir / f"{c}.png")

            rec = FastSlotRecognizer(templates_dir=tdir, threshold=0.72)
            # 故意放 5 张 1m（麻将中非法）：全局约束必须确保识别出 <= 4 张 1m
            crops = [_draw_synthetic_tile("1m", tile_w=62, face_h=78) for _ in range(5)]
            slots = rec.recognize_crops(crops)
            count_1m = sum(1 for s in slots if s.tile_id == 0)
            self.assertLessEqual(count_1m, 4)

            # 故意放 2 张 0p（赤五最多 1 张）：<= 1 张 0p
            aka_crops = [_draw_synthetic_tile("0p", tile_w=62, face_h=78) for _ in range(2)]
            aka_slots = rec.recognize_crops(aka_crops)
            count_0p = sum(1 for s in aka_slots if s.is_aka and s.code == "0p")
            self.assertLessEqual(count_0p, 1)

    def test_auto_locate_hand_roi_in_1080p_window(self) -> None:
        frame = _compose_full_window_1080p(self.SAMPLE_14[:13], with_lying_meld=True)
        roi = auto_locate_hand_roi(frame)
        self.assertIsNotNone(roi)
        cropped = crop_normalized_roi(frame, tuple(roi))  # type: ignore[arg-type]
        slots = segment_hand_tiles(cropped)
        self.assertEqual(len(slots), 13)

    def test_segment_ignores_white_bottom_window_border(self) -> None:
        # 模拟真实 Edge 窗口底部：牌底 7px 深蓝桌布空隙 + 5px 纯白窗口边框，不应粘连到切片底部
        roi = _compose_hand_roi(self.SAMPLE_14, tile_w=72, face_h=92, has_tsumo_gap=True)
        # 在顶部/底部构造类似真实雀魂窗口的 7px 暗缝 + 6px 白边
        h, w = roi.shape[:2]
        padded = np.full((h + 14, w, 3), (88, 51, 28), dtype=np.uint8)
        padded[:h, :] = roi
        padded[h + 7 :, :] = (245, 245, 245)
        slots = segment_hand_tiles(padded)
        self.assertEqual(len(slots), 14)
        for s in slots:
            # 切出的牌底绝不能落入最底部 6px 白边区域
            self.assertLess(s.box[3], h + 7, f"slot {s.index} leaked into white bottom border: {s.box}")

    def test_hand_stabilizer(self) -> None:
        stab = HandStabilizer(required_stable_frames=2, hold_seconds=2.5, high_conf_instant=0.88)
        # 首帧低置信度需等第 2 帧确认
        eff, held = stab.update("A", {"v": "A"}, True, mean_conf=0.80, now=1.0)
        self.assertIsNone(eff)
        eff, held = stab.update("A", {"v": "A"}, True, mean_conf=0.80, now=1.3)
        self.assertEqual(eff, {"v": "A"})
        self.assertFalse(held)

        # 瞬态异常帧在 hold_seconds 内保持 A
        eff, held = stab.update(None, None, False, mean_conf=0.0, now=2.0)
        self.assertEqual(eff, {"v": "A"})
        self.assertTrue(held)

        # 超过 hold_seconds 后清空
        eff, held = stab.update(None, None, False, mean_conf=0.0, now=4.5)
        self.assertIsNone(eff)
        self.assertFalse(held)

        # 无历史且高置信度可即时确认
        eff, held = stab.update("B", {"v": "B"}, True, mean_conf=0.95, now=5.0)
        self.assertEqual(eff, {"v": "B"})
        self.assertFalse(held)

    def test_runtime_no_fake_melds_and_screenshot_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tdir = tmp_path / "templates"
            tdir.mkdir()
            cfg_path = tmp_path / "regions.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "window_title_keyword": "雀魂",
                        "match_threshold": 0.72,
                        "rois": {"hand": [0.10, 0.835, 0.76, 0.155]},
                    }
                ),
                encoding="utf-8",
            )

            hand_14 = ["1m", "2m", "3m", "9m", "4p", "5p", "6p", "2s", "3s", "7s", "8s", "9s", "1z", "1z"]
            # 只录入其中 11 张模板（故意缺少 7s/8s/9s）
            for c in set(hand_14) - {"7s", "8s", "9s"}:
                tile = _draw_synthetic_tile(c, tile_w=72, face_h=92)
                Image.fromarray(tile[:, :, ::-1]).save(tdir / f"{c}.png")

            rt = MonitorRuntime(
                config_path=cfg_path,
                templates_dir=tdir,
                data_dir=tmp_path / "data",
            )
            frame = _compose_full_window_1080p(hand_14, with_lying_meld=False)
            buf = io.BytesIO()
            Image.fromarray(frame[:, :, ::-1]).save(buf, format="PNG")
            data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

            res = rt.parse_uploaded_screenshot(data_url)
            self.assertEqual(len(res["slots"]), 14)
            # 未全部识别前绝不能虚构副露并输出错误出牌建议！
            self.assertEqual(res["advices"], [])
            self.assertIn("已认出", res["message"])

            # 过期 snapshot_id 必须拒绝保存，防止并发抓取时贴错标签
            stale_res = rt.save_labeled_templates(
                [{"index": 0, "code": "1m"}],
                snapshot_id=res["snapshot_id"] - 1,
            )
            self.assertFalse(stale_res["ok"])

            # 通过 save_labeled_templates 补录缺失的 3 张后应立即得出“切 9m 听 1s/4s”
            items = []
            for idx, c in enumerate(hand_14):
                if c in {"7s", "8s", "9s"}:
                    items.append({"index": idx, "code": c})
            save_res = rt.save_labeled_templates(items, snapshot_id=res["snapshot_id"])
            self.assertTrue(save_res["ok"])
            self.assertTrue(len(save_res["advices"]) > 0)
            self.assertEqual(save_res["advices"][0]["tile_code"], "9m")

            # 删除模板后确认生效
            del_res = rt.delete_template("9m")
            self.assertTrue(del_res["ok"])
            self.assertEqual(rt.recognizer.unique_tile_count, len(set(hand_14)) - 1)

    def test_session_recorder_dedup_and_logging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            rec = SessionRecorder(data_dir=data_dir, max_unlabeled=10, max_snapshots=10, dedup_sim=0.88)

            crop_1m = _draw_synthetic_tile("1m", tile_w=62, face_h=78)
            crop_7z = _draw_synthetic_tile("7z", tile_w=62, face_h=78)
            slots = [
                TileSlot(index=0, box=(0, 0, 62, 92), crop_bgr=crop_1m, best_guess="2m", best_score=0.61),
                TileSlot(index=1, box=(62, 0, 124, 92), crop_bgr=crop_1m.copy(), best_guess="2m", best_score=0.61),
                TileSlot(index=2, box=(124, 0, 186, 92), crop_bgr=crop_7z, best_guess="5m", best_score=0.40),
            ]
            # 同批次 2 张相同 1m + 1 张 7z -> 应去重只保存 2 个唯一切片
            saved_1 = rec.record_unlabeled_slots(slots, hand_bgr=crop_1m)
            self.assertEqual(saved_1, 2)
            # 再次出现同一张 1m -> 不新增文件，seen_count 增加
            saved_2 = rec.record_unlabeled_slots(slots[:1])
            self.assertEqual(saved_2, 0)
            items = rec.list_unlabeled()
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0]["seen_count"], 3)

            # 记录对局事件（重复签名应去重）
            wrote_1 = rec.record_state_event(
                hand_mpsz="1239m456p23789s11z",
                dora_indicators=[],
                open_melds=0,
                advices=[{"tile_code": "9m", "tile_cn": "九万", "reason": "0向听"}],
                waiting_info=None,
                avg_conf=0.98,
                slot_count=14,
                detected_count=14,
                hand_bgr=crop_1m,
            )
            wrote_2 = rec.record_state_event(
                hand_mpsz="1239m456p23789s11z",
                dora_indicators=[],
                open_melds=0,
                advices=[{"tile_code": "9m", "tile_cn": "九万", "reason": "0向听"}],
                waiting_info=None,
                avg_conf=0.98,
                slot_count=14,
                detected_count=14,
                hand_bgr=crop_1m,
            )
            self.assertTrue(wrote_1)
            self.assertFalse(wrote_2)

            summary = rec.summary()
            self.assertEqual(summary["unlabeled_count"], 2)
            self.assertEqual(summary["log_count"], 1)
            self.assertTrue(Path(summary["log_file"]).exists())

            # 删除一个未标注样本后重新检查
            self.assertTrue(rec.remove_unlabeled_file(items[0]["filename"]))
            self.assertEqual(rec.summary()["unlabeled_count"], 1)

    def test_main_image_mode_without_cv2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "shot.png"
            frame = _compose_full_window_1080p(self.SAMPLE_14, with_lying_meld=False)
            Image.fromarray(frame[:, :, ::-1]).save(img_path)

            proc = subprocess.run(
                [sys.executable, "main.py", "--image", str(img_path), "--auto-roi"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                cwd=str(Path(__file__).resolve().parent.parent),
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertNotIn("ImportError", proc.stderr)
            self.assertNotIn("numpy.core.multiarray", proc.stderr)


if __name__ == "__main__":
    unittest.main()
