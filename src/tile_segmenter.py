"""雀魂手牌自动切分、自动 ROI 定位与多特征抗偏移槽位识别器（纯 NumPy + Pillow，无需 OpenCV）."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.tiles import code_to_tile

# 统一归一化模板尺寸（含 shift 边距）
PAD_W = 38
PAD_H = 50
MAX_SHIFT = 2
CORE_W = PAD_W - 2 * MAX_SHIFT  # 34
CORE_H = PAD_H - 2 * MAX_SHIFT  # 46

# 兼容旧引用
NORM_W = CORE_W
NORM_H = CORE_H

_STATS_WEIGHTS = np.array([3.8, 4.5, 2.5, 2.0, 2.2, 2.4], dtype=np.float32)


@dataclass
class TileSlot:
    """手牌 ROI 内自动切分出的单个牌位。"""

    index: int
    box: Tuple[int, int, int, int]  # (x1, y1, x2, y2) 相对于 hand ROI 的像素坐标
    crop_bgr: np.ndarray
    code: Optional[str] = None
    tile_id: Optional[int] = None
    is_aka: bool = False
    score: float = 0.0
    best_guess: Optional[str] = None
    best_score: float = 0.0
    candidates: List[Tuple[str, int, bool, float]] = field(default_factory=list)


def _compute_face_mask(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    自适应计算白底牌面掩码，兼容标准亮度与暗场/略微变暗手牌。
    返回: (white_mask, luminance_Y, rgb_float32)
    """
    rgb = bgr[:, :, ::-1].astype(np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    y_lum = 0.299 * r + 0.587 * g + 0.114 * b
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = max_c - min_c

    # 收紧饱和度并排除粉红樱花/肤色过场干扰（白牌面 R-G<=2 / R-B<=5；樱花 R-G=38..92；肤色过场 R-G>=15 / R-B>=18），
    # 防止摸牌间隙飘过的樱花或人物手掌把相邻牌拉宽导致最左侧 1m 等牌整体错位
    not_pink_or_skin = ~(((r - g > 24.0) & (b - g > 12.0)) | ((r - g > 14.0) & (r - b > 16.0)))
    mask = (y_lum > 145.0) & (sat < 55.0) & not_pink_or_skin
    if float(mask.mean()) < 0.05:
        p85 = float(np.percentile(y_lum, 85))
        if p85 >= 92.0:
            thr = max(88.0, p85 * 0.76)
            mask = (y_lum > thr) & (sat < 52.0) & not_pink_or_skin

    return mask, y_lum, rgb


def _find_contiguous_true_intervals(
    flags: np.ndarray, max_gap: int = 0
) -> List[Tuple[int, int]]:
    """将布尔数组中的 True 片段提取为 [start, end) 区间列表，可桥接 <= max_gap 的小空隙。"""
    work = flags.copy()
    n = len(work)
    if max_gap > 0 and n > 0:
        gap_start = -1
        for i in range(n):
            if not work[i]:
                if gap_start == -1:
                    gap_start = i
            else:
                if gap_start != -1:
                    if gap_start > 0 and (i - gap_start) <= max_gap:
                        work[gap_start:i] = True
                    gap_start = -1

    intervals: List[Tuple[int, int]] = []
    in_seg = False
    start = 0
    for i, val in enumerate(work.tolist()):
        if val and not in_seg:
            start = i
            in_seg = True
        elif not val and in_seg:
            intervals.append((start, i))
            in_seg = False
    if in_seg:
        intervals.append((start, n))
    return intervals


def _find_dominant_tile_band(
    white_mask: np.ndarray, min_band_h: Optional[int] = None
) -> Optional[Tuple[int, int]]:
    """
    定位主手牌行区间，选择面积不低于最大候选 40% 的最靠下区间，
    自动剔除手牌上方的 吃/碰/杠/立直/跳过 等悬浮按钮。
    """
    h = white_mask.shape[0]
    row_ratio = white_mask.mean(axis=1)
    max_rr = float(row_ratio.max()) if h > 0 else 0.0
    if max_rr < 0.08:
        return None

    thr = max(0.08, 0.25 * max_rr)
    active = row_ratio > thr
    min_h = max(20, int(h * 0.22)) if min_band_h is None else min_band_h

    intervals = [
        (y1, y2)
        for (y1, y2) in _find_contiguous_true_intervals(active, max_gap=2)
        if (y2 - y1) >= min_h
    ]
    if not intervals:
        return None

    areas = [(y2 - y1) * float(row_ratio[y1:y2].mean()) for y1, y2 in intervals]
    max_area = max(areas)
    dominant = [iv for iv, ar in zip(intervals, areas) if ar >= 0.40 * max_area]
    # 取最底部的主区间（即自己底部手牌）
    return dominant[-1]


def _extract_horizontal_runs(
    white_mask: np.ndarray, band_y1: int, band_y2: int
) -> List[Tuple[int, int]]:
    """
    在主牌面行带内提取水平连通牌组区间（保留摸牌间隙的自然分离）。
    额外联合顶部/底部 18% 纯白边距条带，防止 8s/9s/9p/6z 等密墨牌与赤五断裂。
    """
    face_h = band_y2 - band_y1
    sub = white_mask[band_y1:band_y2, :]
    margin_h = max(2, int(round(face_h * 0.18)))

    col_ratio = sub.mean(axis=0)
    top_ratio = sub[:margin_h, :].mean(axis=0)
    bot_ratio = sub[face_h - margin_h :, :].mean(axis=0)

    active_cols = (col_ratio > 0.16) | (top_ratio > 0.25) | (bot_ratio > 0.25)
    max_internal_gap = max(2, int(face_h * 0.12))
    min_run_w = max(8, int(face_h * 0.42))

    raw_runs = [
        (rx1, rx2)
        for (rx1, rx2) in _find_contiguous_true_intervals(active_cols, max_gap=max_internal_gap)
        if (rx2 - rx1) >= min_run_w
    ]
    if len(raw_runs) <= 1:
        return raw_runs

    # 过滤右侧较矮的横置副露牌组
    filtered: List[Tuple[int, int]] = []
    heights: List[int] = []
    for rx1, rx2 in raw_runs:
        rr = sub[:, rx1:rx2].mean(axis=1)
        valid_rows = np.where(rr > 0.25)[0]
        local_h = int(valid_rows[-1] - valid_rows[0] + 1) if len(valid_rows) > 0 else 0
        heights.append(local_h)

    tall_threshold = int(face_h * 0.72)
    for (rx1, rx2), lh in zip(raw_runs, heights):
        if lh >= tall_threshold:
            filtered.append((rx1, rx2))

    return filtered if filtered else raw_runs


def _local_dip_1d(col: np.ndarray, pad: int = 4) -> np.ndarray:
    """向量化计算每一列相对于左右邻域高位（约 85 分位）的凹陷深度。"""
    n = len(col)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    padded = np.pad(col.astype(np.float32), pad, mode="edge")
    left_win = np.lib.stride_tricks.sliding_window_view(padded[: n + pad - 1], pad)
    right_win = np.lib.stride_tricks.sliding_window_view(padded[pad + 1 :], pad)
    rank_idx = max(0, min(pad - 1, pad - 2 if pad >= 2 else 0))
    left_ref = np.sort(left_win, axis=1)[:, rank_idx]
    right_ref = np.sort(right_win, axis=1)[:, rank_idx]
    return np.maximum(0.0, np.minimum(left_ref, right_ref) - col)


def _compute_seam_profile(
    y_lum: np.ndarray, band_y1: int, band_y2: int
) -> np.ndarray:
    """
    计算高信噪比竖向牌缝得分曲线：
      - 50% 顶部/底部 15% 纯白边距条带凹陷
      - 35% 行级暗缝一致性（跨 k=2,3 像素两侧对比）
      - 15% 整面均值列凹陷
    """
    face_h = band_y2 - band_y1
    w = y_lum.shape[1]
    sub = y_lum[band_y1:band_y2, :]
    m_h = max(2, int(round(face_h * 0.15)))

    margin_rows = np.concatenate([sub[:m_h, :], sub[face_h - m_h :, :]], axis=0)
    margin_col = margin_rows.mean(axis=0)
    full_col = sub.mean(axis=0)

    margin_dip = _local_dip_1d(margin_col, pad=4)
    full_dip = _local_dip_1d(full_col, pad=4)

    pad_sub = np.pad(sub, ((0, 0), (3, 3)), mode="edge")
    center = pad_sub[:, 3 : 3 + w]
    d2 = np.minimum(pad_sub[:, 1 : 1 + w], pad_sub[:, 5 : 5 + w]) - center
    d3 = np.minimum(pad_sub[:, 0:w], pad_sub[:, 6 : 6 + w]) - center
    row_cons = (np.maximum(d2, d3) > 7.0).mean(axis=0).astype(np.float32)

    seam_score = (
        0.50 * np.clip(margin_dip / 35.0, 0.0, 1.5)
        + 0.35 * row_cons
        + 0.15 * np.clip(full_dip / 35.0, 0.0, 1.5)
    )
    return seam_score.astype(np.float32)


def _dp_refine_cuts(
    rx1: int,
    rx2: int,
    n_tiles: int,
    seam_score: np.ndarray,
    tile_w: float,
) -> List[int]:
    """轻量级 1D 动态规划微调内部切缝，约束相邻牌宽接近全局节距 T*。"""
    if n_tiles <= 1:
        return [rx1, rx2]

    span = rx2 - rx1
    step = span / float(n_tiles)
    win = max(2, int(round(0.14 * step)))
    lo_w = min(step * 0.90, max(4.0, 0.85 * tile_w))
    hi_w = max(step * 1.10, 1.15 * tile_w)

    # 内部切点候选列表（共 n_tiles - 1 个节点）
    knots: List[List[Tuple[int, float]]] = []
    for k in range(1, n_tiles):
        approx = int(round(rx1 + k * step))
        lo = max(rx1 + 1, approx - win)
        hi = min(rx2 - 1, approx + win)
        if hi < lo:
            cands = [(min(max(rx1 + 1, approx), rx2 - 1), 0.0)]
        else:
            cands = [
                (
                    x,
                    float(seam_score[x]) - 0.18 * abs(x - approx) / max(1.0, step),
                )
                for x in range(lo, hi + 1)
            ]
        knots.append(cands)

    num_k = len(knots)
    dp: List[List[float]] = [[-1e9] * len(cands) for cands in knots]
    parent: List[List[int]] = [[-1] * len(cands) for cands in knots]

    # 初始化第 0 个内部切点
    for j, (x, rew) in enumerate(knots[0]):
        w0 = x - rx1
        if lo_w <= w0 <= hi_w:
            dp[0][j] = rew

    # 递推
    for i in range(1, num_k):
        prev_cands = knots[i - 1]
        curr_cands = knots[i]
        for j, (xj, rew) in enumerate(curr_cands):
            best_val = -1e9
            best_p = -1
            for p, (xp, _) in enumerate(prev_cands):
                pv = dp[i - 1][p]
                if pv <= -1e8:
                    continue
                seg_w = xj - xp
                if lo_w <= seg_w <= hi_w and pv > best_val:
                    best_val = pv
                    best_p = p
            if best_p != -1:
                dp[i][j] = best_val + rew
                parent[i][j] = best_p

    # 收尾连接 rx2
    best_last_val = -1e9
    best_last_j = -1
    for j, (xj, _) in enumerate(knots[-1]):
        pv = dp[-1][j]
        if pv <= -1e8:
            continue
        last_w = rx2 - xj
        if lo_w <= last_w <= hi_w and pv > best_last_val:
            best_last_val = pv
            best_last_j = j

    if best_last_j == -1:
        # 宽松回退：在均匀网格附近取最高暗缝
        cuts = [rx1]
        for k in range(1, n_tiles):
            approx = int(round(rx1 + k * step))
            lo = max(cuts[-1] + 2, approx - win)
            hi = min(rx2 - 2, approx + win)
            if hi >= lo:
                best_x = lo + int(np.argmax(seam_score[lo : hi + 1]))
            else:
                best_x = min(max(cuts[-1] + 1, approx), rx2 - 1)
            cuts.append(best_x)
        cuts.append(rx2)
        return cuts

    rev_cuts: List[int] = []
    cur_j = best_last_j
    for i in range(num_k - 1, -1, -1):
        rev_cuts.append(knots[i][cur_j][0])
        cur_j = parent[i][cur_j]
    rev_cuts.reverse()
    return [rx1] + rev_cuts + [rx2]


def _segment_runs_globally(
    runs: List[Tuple[int, int]],
    seam_score: np.ndarray,
    face_h: int,
) -> Tuple[List[List[int]], float]:
    """
    全局牌宽梳状滤波 + 1D DP 切分，统一估计所有连通区间共享的单张牌宽 T*。
    返回: (每个 run 对应的切点列表, 最优牌宽 T*)
    """
    if not runs:
        return [], max(16.0, face_h * 0.78)

    t_min = max(12.0, face_h * 0.58)
    t_max = max(t_min + 2.0, face_h * 0.96)
    max_span = max(rx2 - rx1 for rx1, rx2 in runs)

    raw_candidates: List[float] = []
    n_lo = max(1, int(math.floor(max_span / t_max)))
    n_hi = max(n_lo, int(math.ceil(max_span / t_min)))
    for n in range(n_lo, n_hi + 1):
        t = max_span / float(n)
        if t_min <= t <= t_max:
            raw_candidates.append(t)

    # 若存在孤立单张区间（如第 14 张摸牌），直接加入其宽度候选
    for rx1, rx2 in runs:
        span = float(rx2 - rx1)
        if 0.55 * face_h <= span <= 1.05 * face_h:
            clamped = min(max(span, t_min), t_max)
            raw_candidates.append(clamped)

    if not raw_candidates:
        raw_candidates = [min(max(face_h * 0.78, t_min), t_max)]

    # 去重 (0.5px 内)
    raw_candidates.sort()
    candidates: List[float] = []
    for t in raw_candidates:
        if not candidates or abs(t - candidates[-1]) >= 0.5:
            candidates.append(t)

    best_t = candidates[0]
    best_score = -1e9
    for t in candidates:
        total_n = 0
        fit_err = 0.0
        comb_sum = 0.0
        comb_cnt = 0

        for rx1, rx2 in runs:
            span = rx2 - rx1
            n_r = max(1, int(round(span / t)))
            total_n += n_r
            fit_err += abs(span - n_r * t) / t
            if n_r >= 2:
                step = span / float(n_r)
                win = max(2, int(round(0.14 * t)))
                for k in range(1, n_r):
                    approx = int(round(rx1 + k * step))
                    lo = max(rx1 + 2, approx - win)
                    hi = min(rx2 - 2, approx + win + 1)
                    if hi > lo:
                        comb_sum += float(seam_score[lo:hi].max())
                    comb_cnt += 1

        avg_comb = (comb_sum / comb_cnt) if comb_cnt > 0 else 0.0
        avg_fit_err = fit_err / float(len(runs))
        ratio = t / max(1.0, float(face_h))
        # 兼容真机立牌 (~0.64) 与合成/缩放比例 (~0.78)，让真实竖向牌缝得分占主导
        prior = math.exp(-0.5 * ((ratio - 0.70) / 0.16) ** 2)
        count_pen = 1.5 * (total_n - 14) if total_n > 14 else 0.0

        score = 2.2 * avg_comb - 1.8 * avg_fit_err + 0.35 * prior - count_pen
        if score > best_score:
            best_score = score
            best_t = t

    cuts_per_run: List[List[int]] = []
    for rx1, rx2 in runs:
        n_r = max(1, int(round((rx2 - rx1) / best_t)))
        cuts_per_run.append(_dp_refine_cuts(rx1, rx2, n_r, seam_score, best_t))

    return cuts_per_run, best_t


def _split_intervals_at_bottom_border(
    intervals: List[Tuple[int, int]],
    row_ratio: np.ndarray,
    border_thr: float = 0.16,
) -> List[Tuple[int, int]]:
    """
    仅在“紧邻连续纯白底边（前 3 行均 >= 0.72 且前 1 行 >= 0.65）之后骤降到 < border_thr”
    的真实牌底暗边框行处截断，绝不误切 9p/8p/6p 等密排筒子牌内部的低白率圆环行。
    """
    out: List[Tuple[int, int]] = []
    for iv_y1, iv_y2 in intervals:
        cur_start = iv_y1
        for y in range(iv_y1, iv_y2):
            if (
                row_ratio[y] < border_thr
                and (y - cur_start) >= 12
                and y >= 3
                and float(row_ratio[y - 1]) >= 0.65
                and float(row_ratio[y - 3 : y].mean()) >= 0.72
            ):
                out.append((cur_start, y))
                cur_start = y + 1
        if iv_y2 > cur_start:
            out.append((cur_start, iv_y2))
    return out


def _refine_slot_vertical(
    white_mask: np.ndarray,
    tx1: int,
    tx2: int,
    band_y1: int,
    band_y2: int,
) -> Tuple[int, int]:
    """针对单张牌微调垂直上下边界，适配悬停抬起或轻微透视偏移的牌。"""
    h = white_mask.shape[0]
    face_h = band_y2 - band_y1
    sy1 = max(0, band_y1 - int(round(face_h * 0.38)))
    sy2 = min(h, band_y2 + int(round(face_h * 0.16)))
    ix1 = tx1 + 2 if (tx2 - tx1) > 6 else tx1
    ix2 = tx2 - 2 if (tx2 - tx1) > 6 else tx2

    rr = white_mask[sy1:sy2, ix1:ix2].mean(axis=1)
    # 仅桥接密墨牌内部 2~5px 的细小墨线行，并在真实牌底暗边框（纯白底边后骤降）处截断
    max_gap = max(2, min(5, int(round(face_h * 0.04))))
    intervals = _find_contiguous_true_intervals(rr > 0.25, max_gap=max_gap)
    intervals = _split_intervals_at_bottom_border(intervals, rr, border_thr=0.16)
    if not intervals:
        return band_y1, band_y2

    band_rel_y1 = band_y1 - sy1
    band_rel_y2 = band_y2 - sy1
    overlapping = [
        iv for iv in intervals if iv[1] > band_rel_y1 and iv[0] < band_rel_y2
    ]
    if overlapping:
        chosen = max(
            overlapping,
            key=lambda iv: (
                min(iv[1], band_rel_y2) - max(iv[0], band_rel_y1),
                iv[1] - iv[0],
            ),
        )
    else:
        chosen = max(intervals, key=lambda iv: iv[1] - iv[0])
    vy1 = max(0, sy1 + chosen[0] - 1)
    vy2 = min(h, sy1 + chosen[1] + 1)
    if (vy2 - vy1) < int(face_h * 0.65):
        return band_y1, band_y2
    return vy1, vy2


def segment_hand_tiles(hand_roi_bgr: np.ndarray) -> List[TileSlot]:
    """
    从雀魂底部手牌 ROI 中自动切分出每一张立着的手牌。
    采用自适应白面掩码、主牌行带定位、全局牌宽梳状滤波 + 1D DP 精切与单牌垂向贴合。
    对高分辨率 ROI 先做 2x 下采样定位与切分，再映射回原图无损裁剪。
    """
    h, w = hand_roi_bgr.shape[:2]
    if h < 20 or w < 40:
        return []

    scale = 2 if (w >= 600 and h >= 90) else 1
    work_bgr = hand_roi_bgr[::scale, ::scale] if scale > 1 else hand_roi_bgr

    white_mask, y_lum, _ = _compute_face_mask(work_bgr)
    band = _find_dominant_tile_band(white_mask)
    if band is None:
        return []

    band_y1, band_y2 = band
    face_h = band_y2 - band_y1
    if face_h < max(9, 18 // scale):
        return []

    runs = _extract_horizontal_runs(white_mask, band_y1, band_y2)
    if not runs:
        return []

    seam_score = _compute_seam_profile(y_lum, band_y1, band_y2)
    cuts_per_run, est_t = _segment_runs_globally(runs, seam_score, face_h)

    slots: List[TileSlot] = []
    min_slot_w = max(8 // scale, int(est_t * 0.45))
    for cuts in cuts_per_run:
        for i in range(len(cuts) - 1):
            tx1, tx2 = cuts[i], cuts[i + 1]
            if (tx2 - tx1) < min_slot_w:
                continue
            ty1, ty2 = _refine_slot_vertical(white_mask, tx1, tx2, band_y1, band_y2)
            fx1 = max(0, tx1 * scale)
            fx2 = min(w, tx2 * scale)
            fy1 = max(0, ty1 * scale)
            fy2 = min(h, ty2 * scale)
            if (fx2 - fx1) < 8 or (fy2 - fy1) < 12:
                continue
            crop = hand_roi_bgr[fy1:fy2, fx1:fx2].copy()
            slots.append(
                TileSlot(
                    index=len(slots),
                    box=(fx1, fy1, fx2, fy2),
                    crop_bgr=crop,
                )
            )

    return slots[:14]


def auto_locate_hand_roi(frame_bgr: np.ndarray) -> Optional[List[float]]:
    """
    在完整游戏/浏览器窗口截图中自动定位底部手牌归一化 ROI [rx, ry, rw, rh]。
    兼容浏览器地址栏、16:9 黑边、窗口化缩放及右侧横置副露。
    """
    h, w = frame_bgr.shape[:2]
    if h < 120 or w < 240:
        return None

    y0 = int(round(h * 0.65))
    bottom_bgr = frame_bgr[y0:, :]
    bh = bottom_bgr.shape[0]
    white_mask, y_lum, _ = _compute_face_mask(bottom_bgr)

    band = _find_dominant_tile_band(white_mask, min_band_h=max(20, int(bh * 0.12)))
    if band is None:
        return None

    band_y1, band_y2 = band
    face_h = band_y2 - band_y1
    if face_h < 20:
        return None

    runs = _extract_horizontal_runs(white_mask, band_y1, band_y2)
    if not runs:
        return None

    seam_score = _compute_seam_profile(y_lum, band_y1, band_y2)
    cuts_per_run, est_t = _segment_runs_globally(runs, seam_score, face_h)
    detected_cnt = sum(max(0, len(c) - 1) for c in cuts_per_run)
    if detected_cnt < 1:
        return None

    x1 = min(rx1 for rx1, _ in runs)
    x2 = max(rx2 for _, rx2 in runs)
    pad_left = 0.35 * est_t
    pad_right = (1.50 * est_t) if detected_cnt <= 13 else (0.45 * est_t)
    pad_top = 0.30 * face_h
    pad_bot = 0.18 * face_h

    gx1 = max(0.0, float(x1) - pad_left)
    gx2 = min(float(w), float(x2) + pad_right)
    gy1 = max(0.0, float(y0 + band_y1) - pad_top)
    gy2 = min(float(h), float(y0 + band_y2) + pad_bot)

    rx = round(gx1 / w, 4)
    ry = round(gy1 / h, 4)
    rw = round(max(0.05, min(1.0 - rx, (gx2 - gx1) / w)), 4)
    rh = round(max(0.05, min(1.0 - ry, (gy2 - gy1) / h)), 4)
    return [rx, ry, rw, rh]


def _canonicalize_face_crop(bgr: np.ndarray) -> np.ndarray:
    """
    裁剪单张牌外围非白色边框（顶部彩色牌背、桌布边缘、暗角），
    保证旧模板与实时切分槽位都在统一的牌面坐标系下匹配。
    """
    h, w = bgr.shape[:2]
    if h < 12 or w < 10:
        return bgr

    white_mask, _, _ = _compute_face_mask(bgr)
    row_ratio = white_mask.mean(axis=1)

    row_gap = max(2, min(5, int(round(h * 0.04))))
    raw_ivs = _find_contiguous_true_intervals(row_ratio > 0.22, max_gap=row_gap)
    row_ivs = _split_intervals_at_bottom_border(raw_ivs, row_ratio, border_thr=0.16)
    if not row_ivs:
        return bgr

    ny1, ny2 = max(row_ivs, key=lambda iv: iv[1] - iv[0])
    if (ny2 - ny1) < int(h * 0.45):
        return bgr

    # 在已定位的牌面行带内裁剪左右暗边，联合顶/底 18% 白边防止 中(7z)/东(1z)/一万(1m) 等竖笔断切
    sub = white_mask[ny1:ny2, :]
    sub_h = ny2 - ny1
    m_h = max(2, int(round(sub_h * 0.18)))
    col_active = (
        (sub.mean(axis=0) > 0.20)
        | (sub[:m_h, :].mean(axis=0) > 0.25)
        | (sub[sub_h - m_h :, :].mean(axis=0) > 0.25)
    )
    valid_cols = np.where(col_active)[0]
    if len(valid_cols) == 0:
        return bgr

    nx1, nx2 = int(valid_cols[0]), int(valid_cols[-1]) + 1
    if (nx2 - nx1) < int(w * 0.55):
        return bgr
    return bgr[ny1:ny2, nx1:nx2]


@dataclass
class _TileFeatures:
    gray: np.ndarray      # (PAD_H, PAD_W)
    grad: np.ndarray      # (2, PAD_H, PAD_W)  [gx, gy]
    chroma: np.ndarray    # (2, PAD_H, PAD_W)  [rg, rb]
    stats: np.ndarray     # (6,)


def _extract_tile_features(bgr: np.ndarray) -> _TileFeatures:
    """提取归一化多通道特征：亮度、水平/垂直梯度、红绿/红蓝对立色度与墨量统计。"""
    face = _canonicalize_face_crop(bgr)
    rgb_u8 = face[:, :, ::-1]
    pil_img = Image.fromarray(rgb_u8).resize((PAD_W, PAD_H), Image.Resampling.BILINEAR)
    rgb = np.asarray(pil_img, dtype=np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    gray = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.float32)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
    gy[1:-1, :] = 0.5 * (gray[2:, :] - gray[:-2, :])
    grad = np.stack([gx, gy], axis=0).astype(np.float32)

    rg = r - g
    rb = r - b
    chroma = np.stack([rg, rb], axis=0).astype(np.float32)

    # 内部核心区域墨量/色度统计（排除外围 10% 边框）
    mx = max(2, int(round(PAD_W * 0.10)))
    my = max(2, int(round(PAD_H * 0.10)))
    in_r = r[my : PAD_H - my, mx : PAD_W - mx]
    in_g = g[my : PAD_H - my, mx : PAD_W - mx]
    in_b = b[my : PAD_H - my, mx : PAD_W - mx]
    in_gray = gray[my : PAD_H - my, mx : PAD_W - mx]
    in_rg = rg[my : PAD_H - my, mx : PAD_W - mx]
    in_rb = rb[my : PAD_H - my, mx : PAD_W - mx]

    bg = float(np.percentile(in_gray, 90))
    bg_safe = max(1.0, bg)
    ink_ratio = float((in_gray < (bg - 35.0)).mean())
    red_ink_ratio = float(((in_r - np.maximum(in_g, in_b)) > 35.0).mean())
    green_ink_ratio = float(((in_g - np.maximum(in_r, in_b)) > 20.0).mean())
    blue_dark_ratio = float((((in_b - in_r) > 15.0) | (in_gray < bg * 0.45)).mean())
    gray_std_norm = float(in_gray.std()) / bg_safe
    chroma_energy = float(np.sqrt((in_rg * in_rg + in_rb * in_rb).mean())) / bg_safe

    stats = np.array(
        [
            ink_ratio,
            red_ink_ratio,
            green_ink_ratio,
            blue_dark_ratio,
            gray_std_norm,
            chroma_energy,
        ],
        dtype=np.float32,
    )
    return _TileFeatures(gray=gray, grad=grad, chroma=chroma, stats=stats)


def _core_view_flat(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr[MAX_SHIFT : MAX_SHIFT + CORE_H, MAX_SHIFT : MAX_SHIFT + CORE_W].reshape(-1)
    return arr[:, MAX_SHIFT : MAX_SHIFT + CORE_H, MAX_SHIFT : MAX_SHIFT + CORE_W].reshape(-1)


def _to_norm_vec(bgr: np.ndarray) -> np.ndarray:
    """兼容辅助函数：返回亮度+梯度拼接的单位归一化向量。"""
    feat = _extract_tile_features(bgr)
    g = _core_view_flat(feat.gray)
    g = g - g.mean()
    d = _core_view_flat(feat.grad)
    d = d - d.mean()
    vec = np.concatenate([g, d], axis=0)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else np.zeros_like(vec)


def compute_slot_pairwise_similarity(slots: List[TileSlot]) -> List[List[float]]:
    """
    计算手牌切片两两之间的多特征相似度矩阵（用于前端同牌自动填充）。
    返回 N x N 浮点列表（区间约 [-1, 1]）。
    """
    n = len(slots)
    if n == 0:
        return []
    feats = [_extract_tile_features(s.crop_bgr) for s in slots]
    t_gray = np.stack([_core_view_flat(f.gray) for f in feats], axis=0)
    t_grad = np.stack([_core_view_flat(f.grad) for f in feats], axis=0)
    t_chroma = np.stack([_core_view_flat(f.chroma) for f in feats], axis=0)
    t_stats = np.stack([f.stats for f in feats], axis=0)

    # 预处理中心化单位向量
    d_gray = t_gray.shape[1]
    d_grad = t_grad.shape[1]
    g_z = t_gray - t_gray.mean(axis=1, keepdims=True)
    g_norm = np.linalg.norm(g_z, axis=1)
    g_std = g_norm / math.sqrt(d_gray)
    g_u = g_z / np.maximum(g_norm[:, None], 1e-6)

    gr_z = t_grad - t_grad.mean(axis=1, keepdims=True)
    gr_norm = np.linalg.norm(gr_z, axis=1)
    gr_std = gr_norm / math.sqrt(d_grad)
    gr_u = gr_z / np.maximum(gr_norm[:, None], 1e-6)

    c_rms = np.sqrt((t_chroma * t_chroma).mean(axis=1))
    c_norm = np.linalg.norm(t_chroma, axis=1)
    c_u = t_chroma / np.maximum(c_norm[:, None], 1e-6)

    mat: List[List[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        mat[i][i] = 1.0
        for j in range(i + 1, n):
            if g_std[i] < 8.0 and g_std[j] < 8.0:
                sg = 1.0
            elif g_std[i] < 8.0 or g_std[j] < 8.0:
                sg = 0.0
            else:
                sg = float(np.dot(g_u[i], g_u[j]))

            if gr_std[i] < 4.5 and gr_std[j] < 4.5:
                sgr = 1.0
            elif gr_std[i] < 4.5 or gr_std[j] < 4.5:
                sgr = 0.0
            else:
                sgr = float(np.dot(gr_u[i], gr_u[j]))

            if c_rms[i] < 7.0 and c_rms[j] < 7.0:
                sc = 1.0
            else:
                raw_c = float(np.dot(c_u[i], c_u[j]))
                er = min(float(c_rms[i]), float(c_rms[j])) / (
                    max(float(c_rms[i]), float(c_rms[j])) + 1e-6
                )
                sc = raw_c * (0.4 + 0.6 * er)

            l1 = float(np.sum(np.abs(t_stats[i] - t_stats[j]) * _STATS_WEIGHTS))
            ink_sim = math.exp(-2.2 * l1)
            sim = 0.82 * (0.42 * sg + 0.36 * sgr + 0.22 * sc) + 0.18 * ink_sim
            sim_val = round(float(sim), 4)
            mat[i][j] = sim_val
            mat[j][i] = sim_val
    return mat


def _resolve_hand_assignments(slots: List[TileSlot], threshold: float) -> None:
    """
    执行麻将全局合法性约束求解：
      - 同一种牌 (tile_id) 最多出现 4 张
      - 同一种赤宝牌 (0m/0p/0s) 最多出现 1 张
    当发生超限冲突时，优先将 (top1 - next_valid) 间隔最小的槽位重分配到次优候选，
    次优得分低于 (threshold - 0.08) 时置空以避免输出非法手牌。
    """
    # 初始赋值
    for s in slots:
        s.code = None
        s.tile_id = None
        s.is_aka = False
        s.score = 0.0
        if s.candidates:
            c_code, c_tid, c_aka, c_score = s.candidates[0]
            s.best_guess = c_code
            s.best_score = c_score
            if c_score >= threshold:
                s.code = c_code
                s.tile_id = c_tid
                s.is_aka = c_aka
                s.score = c_score
        else:
            s.best_guess = None
            s.best_score = 0.0

    # 记录每个槽位当前选中的候选下标 (-1 表示未分配)
    chosen_idx: List[int] = [0 if s.code is not None else -1 for s in slots]
    fallback_floor = threshold - 0.08

    def _find_violations() -> Tuple[Dict[int, List[int]], Dict[str, List[int]]]:
        by_tid: Dict[int, List[int]] = {}
        by_aka: Dict[str, List[int]] = {}
        for i, s in enumerate(slots):
            if s.code is None or s.tile_id is None:
                continue
            by_tid.setdefault(s.tile_id, []).append(i)
            if s.is_aka:
                by_aka.setdefault(s.code, []).append(i)
        tid_viol = {k: v for k, v in by_tid.items() if len(v) > 4}
        aka_viol = {k: v for k, v in by_aka.items() if len(v) > 1}
        return tid_viol, aka_viol

    for _ in range(len(slots) * 3):
        tid_viol, aka_viol = _find_violations()
        if not tid_viol and not aka_viol:
            break

        # 统计当前占用
        tid_counts: Dict[int, int] = {}
        aka_counts: Dict[str, int] = {}
        for s in slots:
            if s.code is not None and s.tile_id is not None:
                tid_counts[s.tile_id] = tid_counts.get(s.tile_id, 0) + 1
                if s.is_aka:
                    aka_counts[s.code] = aka_counts.get(s.code, 0) + 1

        # 先处理赤五重复 (<=1)，再处理同种牌超限 (<=4)
        conflict_indices: List[int] = []
        if aka_viol:
            conflict_indices = next(iter(aka_viol.values()))
        elif tid_viol:
            conflict_indices = next(iter(tid_viol.values()))

        # 为每个冲突槽位寻找合法次优候选与代价间隔 margin
        best_action: Optional[Tuple[float, int, int]] = None  # (margin, slot_i, next_cand_idx_or_-1)
        for i in conflict_indices:
            s = slots[i]
            cur_ci = chosen_idx[i]
            cur_score = s.candidates[cur_ci][3]
            next_ci = -1
            next_score = fallback_floor
            for ci in range(cur_ci + 1, len(s.candidates)):
                cc, ctid, caka, csc = s.candidates[ci]
                if csc < fallback_floor:
                    break
                if tid_counts.get(ctid, 0) >= 4:
                    continue
                if caka and aka_counts.get(cc, 0) >= 1:
                    continue
                next_ci = ci
                next_score = csc
                break
            margin = cur_score - next_score
            if best_action is None or margin < best_action[0]:
                best_action = (margin, i, next_ci)

        if best_action is None:
            break

        _, target_i, next_ci = best_action
        ts = slots[target_i]
        chosen_idx[target_i] = next_ci
        if next_ci >= 0:
            cc, ctid, caka, csc = ts.candidates[next_ci]
            ts.code = cc
            ts.tile_id = ctid
            ts.is_aka = caka
            ts.score = csc
        else:
            ts.code = None
            ts.tile_id = None
            ts.is_aka = False
            ts.score = 0.0


class FastSlotRecognizer:
    """
    基于自动切分 + 多通道抗偏移特征匹配的牌面识别器。
    支持同一牌种多样本变体模板（1m.png, 1m__2.png, ...）与全局 <=4 张约束求解。
    """

    def __init__(self, templates_dir: Path, threshold: float = 0.72) -> None:
        self.templates_dir = templates_dir
        self.threshold = threshold
        # 兼容字段：按唯一牌代码索引主模板 (tile_id, is_aka, _TileFeatures)
        self.templates: Dict[str, Tuple[int, bool, np.ndarray]] = {}
        self._variants_by_code: Dict[str, List[Path]] = {}
        self._variant_meta: List[Tuple[str, int, bool, Path]] = []

        self._t_gray_u: Optional[np.ndarray] = None
        self._t_gray_std: Optional[np.ndarray] = None
        self._t_grad_u: Optional[np.ndarray] = None
        self._t_grad_std: Optional[np.ndarray] = None
        self._t_chroma_u: Optional[np.ndarray] = None
        self._t_chroma_rms: Optional[np.ndarray] = None
        self._t_stats: Optional[np.ndarray] = None
        self._t_gray_raw: Optional[np.ndarray] = None
        self._t_grad_raw: Optional[np.ndarray] = None
        self._t_chroma_raw: Optional[np.ndarray] = None
        self._slot_cache: Dict[
            int,
            Tuple[Tuple[int, ...], np.ndarray, List[Tuple[str, int, bool, float]]],
        ] = {}
        self.reload_templates()

    @property
    def unique_tile_count(self) -> int:
        return len(self.templates)

    def template_variants_by_code(self) -> Dict[str, List[Path]]:
        return {k: list(v) for k, v in self._variants_by_code.items()}

    def reload_templates(self) -> int:
        self.templates.clear()
        self._variants_by_code.clear()
        self._variant_meta.clear()
        self._t_gray_u = None
        self._t_gray_std = None
        self._t_grad_u = None
        self._t_grad_std = None
        self._t_chroma_u = None
        self._t_chroma_rms = None
        self._t_stats = None
        self._t_gray_raw = None
        self._t_grad_raw = None
        self._t_chroma_raw = None
        self._slot_cache.clear()

        if not self.templates_dir.exists():
            return 0

        gray_list: List[np.ndarray] = []
        gray_raw_list: List[np.ndarray] = []
        gray_std_list: List[float] = []
        grad_list: List[np.ndarray] = []
        grad_raw_list: List[np.ndarray] = []
        grad_std_list: List[float] = []
        chroma_list: List[np.ndarray] = []
        chroma_raw_list: List[np.ndarray] = []
        chroma_rms_list: List[float] = []
        stats_list: List[np.ndarray] = []

        for path in sorted(self.templates_dir.glob("*.png")):
            code = path.stem.split("__")[0].lower()
            try:
                tile_id, is_aka = code_to_tile(code)
            except ValueError:
                continue
            try:
                rgb = np.asarray(Image.open(path).convert("RGB"))
                bgr = rgb[:, :, ::-1].copy()
                feat = _extract_tile_features(bgr)
            except Exception:
                continue

            g = _core_view_flat(feat.gray)
            d_gray = len(g)
            gz = g - g.mean()
            gn = float(np.linalg.norm(gz))
            g_std = gn / math.sqrt(d_gray)
            gu = gz / gn if gn > 1e-6 else np.zeros_like(gz)

            gr = _core_view_flat(feat.grad)
            d_grad = len(gr)
            grz = gr - gr.mean()
            grn = float(np.linalg.norm(grz))
            gr_std = grn / math.sqrt(d_grad)
            gru = grz / grn if grn > 1e-6 else np.zeros_like(grz)

            ch = _core_view_flat(feat.chroma)
            c_rms = float(np.sqrt((ch * ch).mean()))
            cn = float(np.linalg.norm(ch))
            cu = ch / cn if cn > 1e-6 else np.zeros_like(ch)

            gray_list.append(gu.astype(np.float32))
            gray_raw_list.append(g.astype(np.float32))
            gray_std_list.append(g_std)
            grad_list.append(gru.astype(np.float32))
            grad_raw_list.append(gr.astype(np.float32))
            grad_std_list.append(gr_std)
            chroma_list.append(cu.astype(np.float32))
            chroma_raw_list.append(ch.astype(np.float32))
            chroma_rms_list.append(c_rms)
            stats_list.append(feat.stats.astype(np.float32))

            self._variant_meta.append((code, tile_id, is_aka, path))
            self._variants_by_code.setdefault(code, []).append(path)
            if code not in self.templates:
                self.templates[code] = (tile_id, is_aka, gu)

        if self._variant_meta:
            self._t_gray_u = np.stack(gray_list, axis=0)
            self._t_gray_raw = np.stack(gray_raw_list, axis=0)
            self._t_gray_std = np.array(gray_std_list, dtype=np.float32)
            self._t_grad_u = np.stack(grad_list, axis=0)
            self._t_grad_raw = np.stack(grad_raw_list, axis=0)
            self._t_grad_std = np.array(grad_std_list, dtype=np.float32)
            self._t_chroma_u = np.stack(chroma_list, axis=0)
            self._t_chroma_raw = np.stack(chroma_raw_list, axis=0)
            self._t_chroma_rms = np.array(chroma_rms_list, dtype=np.float32)
            self._t_stats = np.stack(stats_list, axis=0)

        return len(self.templates)

    def _score_crop_with_shifts(
        self,
        feat: _TileFeatures,
        shifts: Tuple[Tuple[int, int], ...],
    ) -> np.ndarray:
        """在指定平移集合上批量计算所有模板变体的综合得分 (M,)."""
        n_shifts = len(shifts)
        d_gray = CORE_H * CORE_W
        d_grad = 2 * d_gray
        d_chroma = 2 * d_gray

        q_gray = np.empty((n_shifts, d_gray), dtype=np.float32)
        q_grad = np.empty((n_shifts, d_grad), dtype=np.float32)
        q_chroma = np.empty((n_shifts, d_chroma), dtype=np.float32)
        q_g_std = np.empty(n_shifts, dtype=np.float32)
        q_gr_std = np.empty(n_shifts, dtype=np.float32)
        q_c_rms = np.empty(n_shifts, dtype=np.float32)

        for idx, (dy, dx) in enumerate(shifts):
            y1 = MAX_SHIFT + dy
            y2 = y1 + CORE_H
            x1 = MAX_SHIFT + dx
            x2 = x1 + CORE_W

            gp = feat.gray[y1:y2, x1:x2].reshape(-1)
            gp_z = gp - gp.mean()
            gp_ss = float(np.dot(gp_z, gp_z))
            gp_norm = math.sqrt(gp_ss)
            q_g_std[idx] = math.sqrt(gp_ss / d_gray)
            q_gray[idx] = gp_z / gp_norm if gp_norm > 1e-6 else 0.0

            dp = feat.grad[:, y1:y2, x1:x2].reshape(-1)
            dp_z = dp - dp.mean()
            dp_ss = float(np.dot(dp_z, dp_z))
            dp_norm = math.sqrt(dp_ss)
            q_gr_std[idx] = math.sqrt(dp_ss / d_grad)
            q_grad[idx] = dp_z / dp_norm if dp_norm > 1e-6 else 0.0

            cp = feat.chroma[:, y1:y2, x1:x2].reshape(-1)
            cp_ss = float(np.dot(cp, cp))
            cp_norm = math.sqrt(cp_ss)
            q_c_rms[idx] = math.sqrt(cp_ss / d_chroma)
            q_chroma[idx] = cp / cp_norm if cp_norm > 1e-6 else 0.0

        sim_gray = self._t_gray_u @ q_gray.T
        sim_grad = self._t_grad_u @ q_grad.T
        raw_c = self._t_chroma_u @ q_chroma.T

        # 低方差防护（关键：白板 5z）
        t_low_g = self._t_gray_std[:, None] < 8.0
        q_low_g = q_g_std[None, :] < 8.0
        sim_gray = np.where(
            t_low_g & q_low_g, 1.0, np.where(t_low_g | q_low_g, 0.0, sim_gray)
        )

        t_low_gr = self._t_grad_std[:, None] < 4.5
        q_low_gr = q_gr_std[None, :] < 4.5
        sim_grad = np.where(
            t_low_gr & q_low_gr, 1.0, np.where(t_low_gr | q_low_gr, 0.0, sim_grad)
        )

        # 对立色度能量比防护（关键：赤五 0m/0p/0s 与普通 5m/5p/5s、发 6z 与 中 7z）
        t_rms = self._t_chroma_rms[:, None]
        q_rms = q_c_rms[None, :]
        both_low_c = (t_rms < 7.0) & (q_rms < 7.0)
        energy_ratio = np.minimum(t_rms, q_rms) / (np.maximum(t_rms, q_rms) + 1e-6)
        sim_chroma = np.where(both_low_c, 1.0, raw_c * (0.4 + 0.6 * energy_ratio))

        shift_combined = 0.42 * sim_gray + 0.36 * sim_grad + 0.22 * sim_chroma
        best_shift_scores = shift_combined.max(axis=1)  # (M,)

        l1_diff = np.sum(
            np.abs(self._t_stats - feat.stats[None, :]) * _STATS_WEIGHTS[None, :],
            axis=1,
        )
        ink_sim = np.exp(-2.2 * l1_diff)
        return 0.82 * best_shift_scores + 0.18 * ink_sim

    def _score_crop_sheen_masked(
        self,
        feat: _TileFeatures,
        glare_thr: float = 233.0,
    ) -> Optional[np.ndarray]:
        """
        宝牌闪光/斜向白光条带抗眩光掩码匹配：
        仅在常规匹配低于阈值且检测到局部过曝白带 (gray > glare_thr) 时触发，
        使用未过曝像素执行向量化掩码 NCC，保持高置信与高区分度。
        """
        if (
            self._t_gray_raw is None
            or self._t_grad_raw is None
            or self._t_chroma_raw is None
        ):
            return None

        glare = feat.gray > glare_thr
        core_glare = glare[
            MAX_SHIFT : MAX_SHIFT + CORE_H, MAX_SHIFT : MAX_SHIFT + CORE_W
        ]
        gfrac = float(core_glare.mean())
        if gfrac < 0.05 or gfrac > 0.65:
            return None

        # 膨胀 1px 以剔除斜向高光边缘的伪梯度
        glare_dil = glare.copy()
        glare_dil[:-1, :] |= glare[1:, :]
        glare_dil[1:, :] |= glare[:-1, :]
        glare_dil[:, :-1] |= glare[:, 1:]
        glare_dil[:, 1:] |= glare[:, :-1]

        best_scores: Optional[np.ndarray] = None
        shifts = (
            (0, 0),
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1),
        )
        for dy, dx in shifts:
            y1 = MAX_SHIFT + dy
            y2 = y1 + CORE_H
            x1 = MAX_SHIFT + dx
            x2 = x1 + CORE_W
            valid = (~glare_dil[y1:y2, x1:x2]).reshape(-1)
            n_val = int(valid.sum())
            if n_val < int(0.35 * CORE_H * CORE_W):
                continue

            # 灰度通道掩码 NCC
            qv = feat.gray[y1:y2, x1:x2].reshape(-1)[valid]
            qv_z = qv - qv.mean()
            q_ss = float(np.dot(qv_z, qv_z))
            q_norm = math.sqrt(q_ss)
            q_std = math.sqrt(q_ss / n_val)

            tv = self._t_gray_raw[:, valid]
            tv_z = tv - tv.mean(axis=1, keepdims=True)
            t_ss = np.sum(tv_z * tv_z, axis=1)
            t_norm = np.sqrt(t_ss)
            t_std = np.sqrt(t_ss / n_val)
            raw_g = (tv_z @ qv_z) / (t_norm * q_norm + 1e-6)
            t_low_g = t_std < 8.0
            q_low_g = q_std < 8.0
            sim_g = np.where(
                t_low_g & q_low_g, 1.0, np.where(t_low_g | q_low_g, 0.0, raw_g)
            )

            # 梯度通道掩码 NCC (2 通道拼接)
            valid2 = np.concatenate([valid, valid], axis=0)
            qd = feat.grad[:, y1:y2, x1:x2].reshape(-1)[valid2]
            qd_z = qd - qd.mean()
            qd_ss = float(np.dot(qd_z, qd_z))
            qd_norm = math.sqrt(qd_ss)
            qd_std = math.sqrt(qd_ss / (2 * n_val))

            td = self._t_grad_raw[:, valid2]
            td_z = td - td.mean(axis=1, keepdims=True)
            td_ss = np.sum(td_z * td_z, axis=1)
            td_norm = np.sqrt(td_ss)
            td_std = np.sqrt(td_ss / (2 * n_val))
            raw_gr = (td_z @ qd_z) / (td_norm * qd_norm + 1e-6)
            t_low_gr = td_std < 4.5
            q_low_gr = qd_std < 4.5
            sim_gr = np.where(
                t_low_gr & q_low_gr,
                1.0,
                np.where(t_low_gr | q_low_gr, 0.0, raw_gr),
            )

            # 对立色度通道掩码 NCC（含能量比防护，区分赤五与普通五）
            qc = feat.chroma[:, y1:y2, x1:x2].reshape(-1)[valid2]
            qc_ss = float(np.dot(qc, qc))
            qc_norm = math.sqrt(qc_ss)
            qc_rms = math.sqrt(qc_ss / (2 * n_val))

            tc = self._t_chroma_raw[:, valid2]
            tc_ss = np.sum(tc * tc, axis=1)
            tc_norm = np.sqrt(tc_ss)
            tc_rms = np.sqrt(tc_ss / (2 * n_val))
            raw_c = (tc @ qc) / (tc_norm * qc_norm + 1e-6)
            both_low_c = (tc_rms < 7.0) & (qc_rms < 7.0)
            er = np.minimum(tc_rms, qc_rms) / (np.maximum(tc_rms, qc_rms) + 1e-6)
            sim_c = np.where(both_low_c, 1.0, raw_c * (0.4 + 0.6 * er))

            comb = (0.45 * sim_g + 0.33 * sim_gr + 0.22 * sim_c).astype(np.float32)
            if best_scores is None:
                best_scores = comb
            else:
                best_scores = np.maximum(best_scores, comb)

        return best_scores

    def _score_crop(self, crop_bgr: np.ndarray) -> List[Tuple[str, int, bool, float]]:
        """计算单张牌裁剪图相对所有唯一牌代码的相似度列表（按得分降序）。"""
        if self._t_gray_u is None or not self._variant_meta:
            return []

        feat = _extract_tile_features(crop_bgr)
        # 三级平移快速通道：(0,0) -> ±1 邻域 (8) -> ±2 外圈 (16)
        variant_scores = self._score_crop_with_shifts(feat, ((0, 0),))
        if float(variant_scores.max()) < 0.88:
            shifts_r1 = tuple(
                (dy, dx)
                for dy in range(-1, 2)
                for dx in range(-1, 2)
                if not (dy == 0 and dx == 0)
            )
            r1_scores = self._score_crop_with_shifts(feat, shifts_r1)
            variant_scores = np.maximum(variant_scores, r1_scores)
            if MAX_SHIFT >= 2 and float(variant_scores.max()) < 0.86:
                shifts_r2 = tuple(
                    (dy, dx)
                    for dy in range(-MAX_SHIFT, MAX_SHIFT + 1)
                    for dx in range(-MAX_SHIFT, MAX_SHIFT + 1)
                    if max(abs(dy), abs(dx)) >= 2
                )
                r2_scores = self._score_crop_with_shifts(feat, shifts_r2)
                variant_scores = np.maximum(variant_scores, r2_scores)

        # 宝牌闪光回退：常规匹配未达阈值且检测到斜向白光条带时，启用抗眩光掩码匹配
        if float(variant_scores.max()) < self.threshold:
            masked_scores = self._score_crop_sheen_masked(feat)
            if masked_scores is not None:
                m_by_code: Dict[str, float] = {}
                for idx, (code, _, _, _) in enumerate(self._variant_meta):
                    sc = float(masked_scores[idx])
                    if code not in m_by_code or sc > m_by_code[code]:
                        m_by_code[code] = sc
                m_vals = sorted(m_by_code.values(), reverse=True)
                m_top1 = m_vals[0] if m_vals else 0.0
                m_top2 = m_vals[1] if len(m_vals) > 1 else 0.0
                if m_top1 >= max(0.86, self.threshold) and (m_top1 - m_top2) >= 0.08:
                    variant_scores = np.maximum(variant_scores, masked_scores)

        # 对同牌种多变体取最大值
        best_by_code: Dict[str, Tuple[int, bool, float]] = {}
        for idx, (code, tid, is_aka, _) in enumerate(self._variant_meta):
            sc = float(variant_scores[idx])
            prev = best_by_code.get(code)
            if prev is None or sc > prev[2]:
                best_by_code[code] = (tid, is_aka, sc)

        ranked = [
            (code, tid, is_aka, sc)
            for code, (tid, is_aka, sc) in best_by_code.items()
        ]
        ranked.sort(key=lambda item: item[3], reverse=True)
        return ranked

    def detect_dora_indicators(
        self, dora_roi_bgr: np.ndarray, min_score: float = 0.72
    ) -> List[Tuple[str, int, float]]:
        """
        从左上角宝牌指示牌托盘 ROI 中直接切分翻开的白色牌面，并复用全部立牌模板识别。
        先定位包含橙色牌背/白色牌面的宝牌托盘行带（自动剔除下方「×0 ×0」场况条），
        避免垂直均值被底部黑条稀释导致漏检；返回从左到右的 [(code, tile_id, score), ...]。
        """
        if not self._variant_meta or dora_roi_bgr.size == 0:
            return []
        h_d, w_d = dora_roi_bgr.shape[:2]
        if h_d < 30 or w_d < 40:
            return []

        rgb = dora_roi_bgr[:, :, ::-1].astype(np.float32)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        orange_back = (r > 160.0) & (g > 90.0) & (b < 85.0) & ((r - b) > 95.0)
        wm, _, _ = _compute_face_mask(dora_roi_bgr)

        # 优先根据橙色牌背+白牌面定位托盘垂直区间，避开下方「×0 ×0」条与顶部边框
        tray_row_ratio = (wm | orange_back).mean(axis=1)
        tray_ivs = [
            iv
            for iv in _find_contiguous_true_intervals(tray_row_ratio > 0.30, max_gap=2)
            if (iv[1] - iv[0]) >= max(18, int(h_d * 0.25))
        ]
        if tray_ivs:
            # 若存在多个行带，取橙色牌背最集中的那个（即 5 张指示牌托盘）
            y_start, y_end = max(
                tray_ivs,
                key=lambda iv: float(orange_back[iv[0] : iv[1], :].mean()) * 2.0
                + float(tray_row_ratio[iv[0] : iv[1]].mean()),
            )
        else:
            y_start, y_end = int(h_d * 0.12), int(h_d * 0.72)

        sub_wm = wm[y_start:y_end, :]
        sub_ob = orange_back[y_start:y_end, :]
        if sub_wm.shape[0] < 16:
            return []
        col_r = sub_wm.mean(axis=0)
        ob_col_r = sub_ob.mean(axis=0)
        # 放宽单列白率至 0.14 并排除橙色牌背列，避免 6m/9p/发 等密墨牌在中部被切成两半
        mh = max(2, int(round(sub_wm.shape[0] * 0.18)))
        col_active = (
            ((col_r > 0.14) & (ob_col_r < 0.55))
            | (sub_wm[:mh, :].mean(axis=0) > 0.25)
            | (sub_wm[-mh:, :].mean(axis=0) > 0.25)
        )
        col_ivs = _find_contiguous_true_intervals(col_active, max_gap=2)

        results: List[Tuple[str, int, float]] = []
        eff_min = max(0.70, min(min_score, self.threshold - 0.10))
        for x1, x2 in col_ivs:
            if (x2 - x1) < max(16, int(w_d * 0.08)):
                continue
            if float(sub_wm[:, x1:x2].mean()) < 0.28:
                continue
            rr = sub_wm[:, x1:x2].mean(axis=1)
            row_ivs = _find_contiguous_true_intervals(rr > 0.20, max_gap=2)
            if not row_ivs:
                continue
            ry1, ry2 = max(row_ivs, key=lambda iv: iv[1] - iv[0])
            gy1 = y_start + max(0, ry1 - 2)
            gy2 = min(h_d, y_start + ry2 + 2)
            gx1 = max(0, x1 - 2)
            gx2 = min(w_d, x2 + 2)
            cw = gx2 - gx1
            ch = gy2 - gy1
            if ch < max(22, int(h_d * 0.25)) or not (0.45 <= cw / max(1, ch) <= 0.96):
                continue
            ranked = self._score_crop(dora_roi_bgr[gy1:gy2, gx1:gx2])
            if not ranked:
                continue
            top1 = ranked[0]
            top2_sc = ranked[1][3] if len(ranked) > 1 else 0.0
            if top1[3] >= eff_min and (top1[3] - top2_sc) >= 0.08:
                results.append((top1[0], top1[1], float(top1[3])))
        return results[:5]

    def recognize_slots(
        self, hand_roi_bgr: np.ndarray, use_cache: bool = True
    ) -> List[TileSlot]:
        slots = segment_hand_tiles(hand_roi_bgr)
        if not slots or not self.templates:
            self._slot_cache.clear()
            return slots

        # 清理超出当前槽位数的过期缓存
        stale_keys = [k for k in self._slot_cache if k >= len(slots)]
        for k in stale_keys:
            self._slot_cache.pop(k, None)

        for slot in slots:
            ranked: Optional[List[Tuple[str, int, bool, float]]] = None
            crop = slot.crop_bgr
            if use_cache:
                fp = crop[::6, ::6]
                cached = self._slot_cache.get(slot.index)
                if (
                    cached is not None
                    and cached[0] == crop.shape
                    and cached[1].shape == fp.shape
                    and int(
                        np.max(
                            np.abs(
                                fp.astype(np.int16) - cached[1].astype(np.int16)
                            )
                        )
                    )
                    <= 2
                ):
                    ranked = cached[2]
                if ranked is None:
                    ranked = self._score_crop(crop)
                    self._slot_cache[slot.index] = (
                        crop.shape,
                        fp.copy(),
                        ranked,
                    )
            else:
                ranked = self._score_crop(crop)

            slot.candidates = ranked[:3]
            if ranked:
                slot.best_guess = ranked[0][0]
                slot.best_score = ranked[0][3]

        _resolve_hand_assignments(slots, self.threshold)
        return slots

    def recognize_crops(self, crops_bgr: List[np.ndarray]) -> List[TileSlot]:
        """直接对已切分的牌面列表执行重识别（用于录入/上传截图后即时刷新结果）。"""
        slots = [
            TileSlot(
                index=i,
                box=(0, 0, c.shape[1], c.shape[0]),
                crop_bgr=c.copy(),
            )
            for i, c in enumerate(crops_bgr)
        ]
        if not slots or not self.templates:
            return slots

        for slot in slots:
            ranked = self._score_crop(slot.crop_bgr)
            slot.candidates = ranked[:3]
            if ranked:
                slot.best_guess = ranked[0][0]
                slot.best_score = ranked[0][3]

        _resolve_hand_assignments(slots, self.threshold)
        return slots

    def save_template_sample(
        self, crop_bgr: np.ndarray, code: str, max_variants: int = 4
    ) -> Path:
        """
        保存单张牌模板样本：
          - 首次保存为 `<code>.png`
          - 若已有样本且新样本与现有样本差异显著 (sim < 0.96)，追加为 `<code>__2.png`..`<code>__N.png`
        """
        clean = code.strip().lower()
        code_to_tile(clean)  # 校验合法性
        self.templates_dir.mkdir(parents=True, exist_ok=True)

        primary_path = self.templates_dir / f"{clean}.png"
        existing = self._variants_by_code.get(clean, [])
        if not primary_path.exists() and not existing:
            Image.fromarray(crop_bgr[:, :, ::-1]).save(primary_path, format="PNG")
            self.reload_templates()
            return primary_path

        # 检查与现有同名变体的最高相似度
        ranked = self._score_crop(crop_bgr)
        existing_sim = 0.0
        for rcode, _, _, rsc in ranked:
            if rcode == clean:
                existing_sim = rsc
                break

        if existing and existing_sim >= 0.96:
            return existing[0]

        for k in range(2, max(2, max_variants) + 1):
            candidate = self.templates_dir / f"{clean}__{k}.png"
            if not candidate.exists():
                Image.fromarray(crop_bgr[:, :, ::-1]).save(candidate, format="PNG")
                self.reload_templates()
                return candidate

        # 已达上限，覆盖最后一个变体文件
        overwrite_path = self.templates_dir / f"{clean}__{max(2, max_variants)}.png"
        Image.fromarray(crop_bgr[:, :, ::-1]).save(overwrite_path, format="PNG")
        self.reload_templates()
        return overwrite_path
