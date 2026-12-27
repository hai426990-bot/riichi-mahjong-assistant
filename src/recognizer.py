"""牌面视觉识别模块（纯 NumPy + Pillow，无 OpenCV ABI 冲突风险）."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from src.capture import crop_normalized_roi
from src.state import GameState
from src.tile_segmenter import FastSlotRecognizer
from src.tiles import code_to_tile


@dataclass
class Detection:
    """单个识别出的麻将牌框。"""

    code: str
    tile_id: int
    is_aka: bool
    score: float
    box: Tuple[int, int, int, int]  # (x1, y1, x2, y2)


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _nms(detections: List[Detection], iou_threshold: float) -> List[Detection]:
    """按置信度降序执行非极大值抑制，去除重叠检测框。"""
    sorted_dets = sorted(detections, key=lambda d: d.score, reverse=True)
    kept: List[Detection] = []
    for det in sorted_dets:
        if all(_iou(det.box, k.box) < iou_threshold for k in kept):
            kept.append(det)
    # 按从左到右排序，方便对应手牌位置
    kept.sort(key=lambda d: d.box[0])
    return kept


class TemplateTileRecognizer:
    """
    基于纯 NumPy + Pillow 的牌面识别器：
    - 手牌区 (`hand`) 委托给 FastSlotRecognizer（自动切分 + 多特征抗偏移 + 全局 <=4 约束）
    - 宝牌/牌河区 (`dora`, `river_self`) 采用亮度+对立色度多通道滑窗匹配
    """

    def __init__(
        self,
        templates_dir: Path,
        match_threshold: float = 0.72,
        nms_iou_threshold: float = 0.35,
        scales: Tuple[float, ...] = (1.0,),
    ) -> None:
        self.templates_dir = templates_dir
        self.match_threshold = match_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.scales = scales
        self.templates: Dict[str, Tuple[int, bool, np.ndarray]] = {}
        self._variants: List[Tuple[str, int, bool, np.ndarray]] = []
        self._slot_recognizer = FastSlotRecognizer(
            templates_dir=templates_dir,
            threshold=match_threshold,
        )
        self._load_templates(templates_dir)

    def _load_templates(self, templates_dir: Path) -> None:
        self.templates.clear()
        self._variants.clear()
        if not templates_dir.exists():
            return

        for path in sorted(templates_dir.glob("*.png")):
            code = path.stem.split("__")[0].lower()
            try:
                tile_id, is_aka = code_to_tile(code)
            except ValueError:
                continue
            try:
                rgb = np.asarray(Image.open(path).convert("RGB"))
                img = rgb[:, :, ::-1].copy()
                self._variants.append((code, tile_id, is_aka, img))
                if code not in self.templates:
                    self.templates[code] = (tile_id, is_aka, img)
            except Exception:
                continue

    @staticmethod
    def _ncc_2d(img_s: np.ndarray, tpl_s: np.ndarray) -> np.ndarray:
        """单通道 2D 零均值归一化互相关 (NCC)。"""
        sh, sw = tpl_s.shape
        if sh > img_s.shape[0] or sw > img_s.shape[1]:
            return np.zeros((1, 1), dtype=np.float32)
        tpl_zero = tpl_s - tpl_s.mean()
        tpl_ss = float(np.sum(tpl_zero * tpl_zero))
        if tpl_ss < 1e-6:
            return np.zeros((img_s.shape[0] - sh + 1, img_s.shape[1] - sw + 1), dtype=np.float32)

        windows = np.lib.stride_tricks.sliding_window_view(img_s, (sh, sw))
        win_zero = windows - windows.mean(axis=(2, 3), keepdims=True)
        num = np.sum(win_zero * tpl_zero, axis=(2, 3))
        den = np.sqrt(np.sum(win_zero * win_zero, axis=(2, 3)) * tpl_ss) + 1e-6
        return (num / den).astype(np.float32)

    @classmethod
    def _match_template_numpy(cls, roi_bgr: np.ndarray, tmpl_bgr: np.ndarray) -> np.ndarray:
        """
        纯 NumPy 多通道 (亮度 + 红绿/红蓝对立色度) 归一化互相关匹配，
        在保持实时速度的同时区分赤五 (0m/0p/0s) 与普通五及字牌。
        """
        step = 2
        img_rgb = roi_bgr[::step, ::step, ::-1].astype(np.float32)
        tpl_rgb = tmpl_bgr[::step, ::step, ::-1].astype(np.float32)
        sh, sw = tpl_rgb.shape[:2]
        if sh < 4 or sw < 4 or sh > img_rgb.shape[0] or sw > img_rgb.shape[1]:
            return np.zeros((1, 1), dtype=np.float32)

        img_y = 0.299 * img_rgb[:, :, 0] + 0.587 * img_rgb[:, :, 1] + 0.114 * img_rgb[:, :, 2]
        tpl_y = 0.299 * tpl_rgb[:, :, 0] + 0.587 * tpl_rgb[:, :, 1] + 0.114 * tpl_rgb[:, :, 2]
        res_y = cls._ncc_2d(img_y, tpl_y)

        img_rg = img_rgb[:, :, 0] - img_rgb[:, :, 1]
        tpl_rg = tpl_rgb[:, :, 0] - tpl_rgb[:, :, 1]
        img_rb = img_rgb[:, :, 0] - img_rgb[:, :, 2]
        tpl_rb = tpl_rgb[:, :, 0] - tpl_rgb[:, :, 2]

        tpl_c_rms = float(np.sqrt(0.5 * (np.mean(tpl_rg * tpl_rg) + np.mean(tpl_rb * tpl_rb))))
        if tpl_c_rms < 7.0:
            # 低色度模板（字牌等）：以亮度相关为主
            return res_y

        res_rg = cls._ncc_2d(img_rg, tpl_rg)
        res_rb = cls._ncc_2d(img_rb, tpl_rb)
        return (0.58 * res_y + 0.21 * res_rg + 0.21 * res_rb).astype(np.float32)

    def detect_tiles(self, roi_bgr: np.ndarray) -> List[Detection]:
        """在单个 ROI 区域内滑窗检测麻将牌（用于宝牌/牌河）。"""
        if not self._variants:
            return []

        rh, rw = roi_bgr.shape[:2]
        raw_dets: List[Detection] = []
        step = 2

        for code, tile_id, is_aka, tmpl in self._variants:
            for scale in self.scales:
                if scale == 1.0:
                    t_img = tmpl
                else:
                    pil_t = Image.fromarray(tmpl[:, :, ::-1])
                    nw = max(1, int(round(tmpl.shape[1] * scale)))
                    nh = max(1, int(round(tmpl.shape[0] * scale)))
                    t_img = np.asarray(pil_t.resize((nw, nh), Image.Resampling.BILINEAR))[:, :, ::-1].copy()

                th, tw = t_img.shape[:2]
                if th > rh or tw > rw:
                    continue

                res = self._match_template_numpy(roi_bgr, t_img)
                ys, xs = np.where(res >= self.match_threshold)
                for y, x in zip(ys.tolist(), xs.tolist()):
                    px, py = x * step, y * step
                    raw_dets.append(
                        Detection(
                            code=code,
                            tile_id=tile_id,
                            is_aka=is_aka,
                            score=float(res[y, x]),
                            box=(px, py, px + tw, py + th),
                        )
                    )

        return _nms(raw_dets, self.nms_iou_threshold)

    def parse_frame(
        self, frame_bgr: np.ndarray, rois: Dict[str, List[float]]
    ) -> Tuple[GameState, List[Detection]]:
        """解析整帧游戏截图，构建 GameState 并返回手牌检测框用于叠加展示。"""
        state = GameState()

        hand_dets: List[Detection] = []
        if "hand" in rois:
            hand_roi = crop_normalized_roi(frame_bgr, tuple(rois["hand"]))
            slots = self._slot_recognizer.recognize_slots(hand_roi)
            for slot in slots:
                if slot.code is not None and slot.tile_id is not None:
                    det = Detection(
                        code=slot.code,
                        tile_id=slot.tile_id,
                        is_aka=slot.is_aka,
                        score=slot.score,
                        box=slot.box,
                    )
                    hand_dets.append(det)
                    state.hand_counts[det.tile_id] += 1
                    if det.is_aka:
                        state.aka_in_hand.append(det.code)

        if "dora" in rois:
            dora_roi = crop_normalized_roi(frame_bgr, tuple(rois["dora"]))
            for det in self.detect_tiles(dora_roi):
                state.dora_indicators.append(det.tile_id)

        if "river_self" in rois:
            river_roi = crop_normalized_roi(frame_bgr, tuple(rois["river_self"]))
            for det in self.detect_tiles(river_roi):
                state.discards["self"].append(det.tile_id)

        return state, hand_dets
