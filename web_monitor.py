"""轻量级实时桌面监控 + 网页独立弹窗（自动 ROI 校准、多样本模板、时序稳定、13张听牌提示）."""

from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageDraw

from src.call_detector import DEFAULT_ACTIONS_ROI, CallPromptDetector
from src.capture import (
    HandStabilizer,
    crop_normalized_roi,
    find_window_info,
    grab_window_bgr,
    is_region_unoccluded,
)
from src.engine.riichi_shanten import (
    RiichiHeqieEngine,
    analyze_waiting_hand,
    compare_discard_choice,
    evaluate_call_decision,
)
from src.engine.yaku_analyzer import (
    analyze_yaku_directions,
    get_learning_reference,
    score_winning_hand,
)
from src.recognizer import TemplateTileRecognizer
from src.recorder import SessionRecorder
from src.state import GameState, Meld
from src.table_scanner import DEFAULT_RIVER_ROIS, TableScanner
from src.tile_segmenter import (
    FastSlotRecognizer,
    TileSlot,
    auto_locate_hand_roi,
    compute_slot_pairwise_similarity,
)
from src.tiles import code_to_tile, counts_to_mpsz, parse_mpsz, tile_to_cn, tile_to_code

HOST = "127.0.0.1"
PORT = 8765
CONFIG_PATH = Path("config/regions.json")
TEMPLATES_DIR = Path("assets/templates")
DATA_DIR = Path("data")

ALL_TILE_CODES: List[str] = (
    [f"{i}m" for i in range(1, 10)] + ["0m"]
    + [f"{i}p" for i in range(1, 10)] + ["0p"]
    + [f"{i}s" for i in range(1, 10)] + ["0s"]
    + [f"{i}z" for i in range(1, 8)]
)

VALID_COMPLETE_SIZES = (1, 2, 4, 5, 7, 8, 10, 11, 13, 14)


class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


_DASHBOARD_PATH = Path(__file__).resolve().parent / "src" / "dashboard.html"


def _load_html_page() -> str:
    if _DASHBOARD_PATH.exists():
        return _DASHBOARD_PATH.read_text(encoding="utf-8")
    return "<h1>dashboard.html missing</h1>"


HTML_PAGE = _load_html_page()


def _encode_crop_b64(crop_bgr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(crop_bgr[:, :, ::-1]).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_similar_groups(slots: List[TileSlot], sim_threshold: float = 0.88) -> List[List[Any]]:
    if len(slots) < 2:
        return []
    mat = compute_slot_pairwise_similarity(slots)
    groups: List[List[Any]] = []
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            if mat[i][j] >= sim_threshold:
                groups.append([i, j, mat[i][j]])
    return groups


def _render_boxed_hand_jpg(
    hand_bgr: np.ndarray,
    slots: List[TileSlot],
    best_code: Optional[str],
    is_aka_discard: bool = False,
    is_tsumo: bool = False,
) -> bytes:
    img = Image.fromarray(hand_bgr[:, :, ::-1])
    draw = ImageDraw.Draw(img)
    highlighted_idx: Optional[int] = None

    if not is_tsumo and best_code:
        # 若不切赤五，优先匹配非赤五槽位
        if best_code in ("5m", "5p", "5s") and not is_aka_discard:
            for i, s in enumerate(slots):
                if s.code == best_code and not s.is_aka:
                    highlighted_idx = i
                    break
        if highlighted_idx is None:
            for i, s in enumerate(slots):
                if s.code == best_code:
                    highlighted_idx = i
                    break

    for i, s in enumerate(slots):
        x1, y1, x2, y2 = s.box
        if i == highlighted_idx:
            draw.rectangle([x1, y1, x2, y2], outline=(16, 185, 129), width=5)
            label = f"CUT {s.code}"
            draw.rectangle([x1, y1, min(x2, x1 + 54), min(y2, y1 + 20)], fill=(6, 95, 70))
            draw.text((x1 + 4, y1 + 3), label, fill=(255, 255, 255))
        elif s.code:
            draw.rectangle([x1, y1, x2, y2], outline=(56, 189, 248), width=2)
            label = f"{s.code} {int(round(s.score * 100))}%"
            draw.rectangle([x1, y1, min(x2, x1 + 50), min(y2, y1 + 16)], fill=(15, 23, 42))
            draw.text((x1 + 2, y1 + 2), label, fill=(255, 255, 255))
        else:
            draw.rectangle([x1, y1, x2, y2], outline=(251, 191, 36), width=2)
            label = f"{s.best_guess}?" if s.best_guess else "?"
            draw.rectangle([x1, y1, min(x2, x1 + 32), min(y2, y1 + 16)], fill=(69, 26, 3))
            draw.text((x1 + 2, y1 + 2), label, fill=(253, 224, 71))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def _advice_to_dict(a: Any, include_wait_detail: bool = True) -> Dict[str, Any]:
    out = {
        "tile_cn": a.tile_cn,
        "tile_code": a.tile_code,
        "shanten": a.shanten_after,
        "ukeire": a.ukeire_count,
        "ukeire_tiles": list(a.ukeire_tiles),
        "avg_waits": round(float(getattr(a, "avg_tenpai_waits", 0.0)), 2),
        "wait_shape_label": str(getattr(a, "wait_shape_label", "")),
        "is_katagari": bool(getattr(a, "is_katagari", False)),
        "all_no_yaku_damaten": bool(getattr(a, "all_no_yaku_damaten", False)),
        "why_short": str(getattr(a, "why_short", "")),
        "score": round(float(getattr(a, "score", 0.0)), 2),
        "tags": list(a.tags),
        "reason": a.reason,
        "is_tsumo": bool(a.is_tsumo),
        "is_aka_discard": bool(a.is_aka_discard),
        "furiten": bool(a.furiten),
    }
    if include_wait_detail and getattr(a, "wait_detail", None):
        out["wait_detail"] = a.wait_detail
    return out


def _waiting_to_dict(w: Any) -> Dict[str, Any]:
    return {
        "shanten": w.shanten,
        "ukeire_count": w.ukeire_count,
        "ukeire_tiles": list(w.ukeire_tiles),
        "tile_remaining": [
            {
                "tile_id": int(t),
                "code": tile_to_code(int(t)),
                "cn": tile_to_cn(int(t)),
                "remaining": int(r),
            }
            for t, r in (getattr(w, "tile_remaining", None) or [])
        ],
        "is_tenpai": bool(w.is_tenpai),
        "is_furiten": bool(w.is_furiten),
        "summary": w.summary,
        "wait_detail": dict(getattr(w, "wait_detail", None) or {}),
        "yaku_directions": list(getattr(w, "yaku_directions", None) or []),
    }


def _build_hand_tile_codes(state: GameState) -> List[str]:
    """返回有序手牌代码列表（保留赤五 0m/0p/0s 区分）。"""
    aka_left = list(state.aka_in_hand)
    out: List[str] = []
    aka_map = {4: "0m", 13: "0p", 22: "0s"}
    for tid in range(34):
        cnt = state.hand_counts[tid]
        if cnt <= 0:
            continue
        aka_c = aka_map.get(tid)
        for _ in range(cnt):
            if aka_c and aka_c in aka_left:
                out.append(aka_c)
                aka_left.remove(aka_c)
            else:
                out.append(tile_to_code(tid))
    return out


def _group_self_melds(meld_ids: List[int], expected_count: int) -> List[Meld]:
    """将检测到的自家副露牌列表按 expected_count 分组为真实 Meld（保持 open_meld_count 精确）。"""
    if expected_count <= 0:
        return []
    ids = [t for t in meld_ids if 0 <= t < 34]
    if not ids:
        return [Meld(kind="pon", tiles=[]) for _ in range(expected_count)]
    # 若恰好检测到 3*k 张（常见吃/碰），逐组判定刻子/顺子
    if len(ids) == expected_count * 3:
        out: List[Meld] = []
        for i in range(expected_count):
            grp = sorted(ids[i * 3 : (i + 1) * 3])
            kind = "pon" if (grp[0] == grp[1] == grp[2]) else "chi"
            out.append(Meld(kind=kind, tiles=grp))
        return out
    # 数量不整除时（如杠 4 张或部分漏检 2 张），仍尽量保留已知副露牌供役种与残牌统计使用
    if expected_count == 1:
        grp = sorted(ids[:4])
        if len(grp) == 4 and len(set(grp)) == 1:
            return [Meld(kind="kan", tiles=grp)]
        if len(grp) >= 3 and grp[0] == grp[1] == grp[2]:
            return [Meld(kind="pon", tiles=grp[:3])]
        if len(grp) >= 3 and grp[0] < 27 and grp[2] < 27 and grp[0] // 9 == grp[2] // 9 and grp[1] == grp[0] + 1 and grp[2] == grp[0] + 2:
            return [Meld(kind="chi", tiles=grp[:3])]
        return [Meld(kind="pon", tiles=grp[:3])]
    # 多副露但局部漏检：先按 3 张切片填入，保证 open_meld_count == expected_count
    out_multi: List[Meld] = []
    pos = 0
    for i in range(expected_count):
        chunk = ids[pos : pos + 3]
        pos += 3
        if len(chunk) == 3:
            s_c = sorted(chunk)
            kind = "pon" if (s_c[0] == s_c[1] == s_c[2]) else "chi"
            out_multi.append(Meld(kind=kind, tiles=s_c))
        else:
            out_multi.append(Meld(kind="pon", tiles=chunk))
    return out_multi


def _build_remaining_stats(
    state: GameState,
    auto_discards: Optional[Dict[str, List[int]]] = None,
    manual_vis_counts: Optional[List[int]] = None,
    auto_melds: Optional[Dict[str, List[int]]] = None,
) -> Dict[str, Any]:
    """构造完整 34 种牌的残牌统计矩阵与可见来源分解（含四家副露）。"""
    self_river = state.discards.get("self", [])
    opp_river_all: List[int] = []
    for k in ("kamicha", "toimen", "shimocha"):
        opp_river_all.extend(state.discards.get(k, []))
    meld_counts = [0] * 34
    for m in state.melds:
        for t in m.tiles:
            if 0 <= t < 34:
                meld_counts[t] += 1
    for opp_list in state.opponent_melds.values():
        for t in opp_list:
            if 0 <= t < 34:
                meld_counts[t] += 1
    ind_counts = [0] * 34
    for t in state.dora_indicators:
        if 0 <= t < 34:
            ind_counts[t] += 1
    dora_set = set(state.dora_tiles)
    vis = state.visible_counts()
    self_set = set(self_river)

    tiles: List[Dict[str, Any]] = []
    for tid in range(34):
        sr = self_river.count(tid)
        op = opp_river_all.count(tid)
        mc = meld_counts[tid]
        ic = ind_counts[tid]
        hd = state.hand_counts[tid]
        mv = manual_vis_counts[tid] if (manual_vis_counts and tid < len(manual_vis_counts)) else 0
        tiles.append(
            {
                "id": tid,
                "code": tile_to_code(tid),
                "cn": tile_to_cn(tid),
                "rem": max(0, 4 - vis[tid]),
                "hand": hd,
                "self_river": sr,
                "opp_river": max(0, op - mv),
                "manual_vis": mv,
                "dora_ind": ic,
                "melds": mc,
                "is_dora": tid in dora_set,
                "is_furiten_src": tid in self_set,
            }
        )

    river_codes = {
        seat: [tile_to_code(t) for t in state.discards.get(seat, [])]
        for seat in ("self", "kamicha", "toimen", "shimocha")
    }
    self_meld_flat: List[str] = []
    for m in state.melds:
        self_meld_flat.extend(tile_to_code(t) for t in m.tiles)
    meld_codes = {
        "self": self_meld_flat,
        "kamicha": [tile_to_code(t) for t in state.opponent_melds.get("kamicha", [])],
        "toimen": [tile_to_code(t) for t in state.opponent_melds.get("toimen", [])],
        "shimocha": [tile_to_code(t) for t in state.opponent_melds.get("shimocha", [])],
    }
    auto_river_total = sum(len(v) for v in (auto_discards or {}).values())
    auto_meld_total = sum(len(v) for v in (auto_melds or {}).values()) or sum(len(v) for v in meld_codes.values())
    vis_total = sum(vis)
    return {
        "tiles": tiles,
        "dora_codes": [tile_to_code(t) for t in state.dora_tiles],
        "dora_ind_codes": [tile_to_code(t) for t in state.dora_indicators],
        "river_codes": river_codes,
        "river_total": auto_river_total,
        "meld_codes": meld_codes,
        "meld_total": auto_meld_total,
        "visible_total": vis_total,
        "unseen_total": max(0, 136 - vis_total),
    }


class MonitorRuntime:
    def __init__(
        self,
        config_path: Path = CONFIG_PATH,
        templates_dir: Path = TEMPLATES_DIR,
        data_dir: Path = DATA_DIR,
    ) -> None:
        self.config_path = Path(config_path)
        self.templates_dir = Path(templates_dir)
        self.recorder = SessionRecorder(data_dir=data_dir)
        self.call_detector = CallPromptDetector(
            buttons_dir=Path("assets/buttons"),
            unlabeled_buttons_dir=Path(data_dir) / "unlabeled_buttons",
        )
        self.cfg = (
            json.loads(self.config_path.read_text(encoding="utf-8"))
            if self.config_path.exists()
            else {"rois": {"hand": [0.115, 0.835, 0.745, 0.155]}}
        )
        self.engine = RiichiHeqieEngine()
        self.recognizer = FastSlotRecognizer(
            templates_dir=self.templates_dir,
            threshold=float(self.cfg.get("match_threshold", 0.72)),
        )
        self._dora_recognizer = TemplateTileRecognizer(
            templates_dir=self.templates_dir,
            match_threshold=float(self.cfg.get("match_threshold", 0.72)),
            nms_iou_threshold=float(self.cfg.get("nms_iou_threshold", 0.35)),
        )
        river_rois_cfg = self.cfg.get("river_rois")
        self.table_scanner = TableScanner(
            templates_dir=self.templates_dir,
            river_rois=river_rois_cfg if isinstance(river_rois_cfg, dict) and len(river_rois_cfg) == 4 else None,
        )
        self._last_complete_state: Optional[GameState] = None
        self._last_all_advices: List[Any] = []
        self._last_dora_crop: Optional[np.ndarray] = None
        self._cached_dora_ids: List[int] = []
        self._cached_dora_codes: List[str] = []
        self._pending_dora_ids: Optional[List[int]] = None
        self._pending_dora_count: int = 0
        self._cached_discards: Dict[str, List[int]] = {
            "self": [], "kamicha": [], "toimen": [], "shimocha": []
        }
        self._cached_discard_codes: Dict[str, List[str]] = {
            "self": [], "kamicha": [], "toimen": [], "shimocha": []
        }
        self._cached_melds: Dict[str, List[int]] = {
            "self": [], "kamicha": [], "toimen": [], "shimocha": []
        }
        self._cached_meld_codes: Dict[str, List[str]] = {
            "self": [], "kamicha": [], "toimen": [], "shimocha": []
        }
        self._last_river_check_ts: float = 0.0
        self._prev_hand_thumb: Optional[np.ndarray] = None
        self._prev_bar_thumb: Optional[np.ndarray] = None
        self._prev_capture_mode: str = ""
        self._prev_win_size: Tuple[int, int] = (0, 0)
        self._prev_is_held: bool = False
        self._last_dora_check_ts: float = 0.0
        self._last_call_log_sig: Optional[Tuple[Any, ...]] = None
        self._last_call_prompt: Optional[Dict[str, Any]] = None
        self._last_call_advice: Optional[Dict[str, Any]] = None
        self._last_call_seen_ts: float = 0.0
        self._last_claimed_cache: Optional[Tuple[str, str, int, float, Optional[List[float]], str, float]] = None
        self.stabilizer = HandStabilizer(
            required_stable_frames=int(self.cfg.get("debounce_frames", 2)),
            hold_seconds=2.5,
            high_conf_instant=0.88,
        )
        self.context: Dict[str, Any] = {
            "dora": "",
            "melds": "auto",
            "round_wind": 27,
            "seat_wind": 27,
            "visible": "",
        }
        self.lock = threading.Lock()
        self.latest_hand_jpg: bytes = b""
        self.latest_slots: List[TileSlot] = []
        self.last_valid_slots: List[TileSlot] = []
        self.frozen_crops: List[np.ndarray] = []
        self.frozen_snapshot_id: int = 0
        self.state_payload: Dict[str, Any] = {
            "status_label": "监控中",
            "window_title": "",
            "window_size": "",
            "template_count": len(self.recognizer.templates),
            "frame_count": 0,
            "slot_count": 0,
            "detected_count": 0,
            "avg_conf": 0.0,
            "hand_mpsz": "",
            "is_held": False,
            "message": "正在轻量监控雀魂手牌区...",
            "advices": [],
            "waiting_info": None,
            "hand_roi": list(self.cfg.get("rois", {}).get("hand", [0.115, 0.835, 0.745, 0.155])),
            "context": dict(self.context),
            "slot_guesses": [],
            "slots": [],
            "hand_tiles": [],
            "yaku_directions": [],
            "discard_options": [],
            "remaining_stats": None,
            "river_rois": {k: list(v) for k, v in self.table_scanner.river_rois.items()},
            "call_prompt": None,
            "call_advice": None,
            "recorder_summary": self.recorder.summary(),
        }
        self._running = True

    def _save_config(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            json.dumps(self.cfg, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _invalidate_frame_cache(self) -> None:
        self._prev_hand_thumb = None
        self._prev_bar_thumb = None
        self._prev_is_held = False
        self._last_dora_check_ts = 0.0

    def _reload_all_recognizers(self) -> int:
        total = self.recognizer.reload_templates()
        self._dora_recognizer._load_templates(self.templates_dir)
        self.table_scanner.reload_templates()
        self._last_dora_crop = None
        self._cached_dora_ids = []
        self._cached_dora_codes = []
        self._pending_dora_ids = None
        self._pending_dora_count = 0
        self._cached_discards = {"self": [], "kamicha": [], "toimen": [], "shimocha": []}
        self._cached_discard_codes = {"self": [], "kamicha": [], "toimen": [], "shimocha": []}
        self._cached_melds = {"self": [], "kamicha": [], "toimen": [], "shimocha": []}
        self._cached_meld_codes = {"self": [], "kamicha": [], "toimen": [], "shimocha": []}
        self._last_river_check_ts = 0.0
        self._invalidate_frame_cache()
        self.stabilizer.reset()
        with self.lock:
            self.state_payload["template_count"] = total
        return total

    def get_state_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return dict(self.state_payload)

    def _serialize_slots_for_label(self, slots: List[TileSlot]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for s in slots:
            out.append(
                {
                    "index": s.index,
                    "code": s.code or "",
                    "score": round(float(s.score), 4),
                    "best_guess": s.best_guess or "",
                    "best_score": round(float(s.best_score), 4),
                    "b64": _encode_crop_b64(s.crop_bgr),
                }
            )
        return out

    def _evaluate_slots(
        self,
        slots: List[TileSlot],
        auto_dora_ids: Optional[List[int]] = None,
        auto_discards: Optional[Dict[str, List[int]]] = None,
        auto_melds: Optional[Dict[str, List[int]]] = None,
    ) -> Tuple[GameState, List[Dict[str, Any]], Optional[Dict[str, Any]], str, bool, float]:
        """
        根据识别槽位与当前场况构造 GameState 并评估出牌/听牌。
        关键保护：auto 模式下仅当所有切分槽位全部识别成功且张数合法时才推断副露，
        避免未识别残缺帧虚构副露并给出错误建议。
        """
        recognized = [s for s in slots if s.tile_id is not None]
        mean_conf = (
            float(sum(s.score for s in recognized) / len(recognized))
            if recognized
            else 0.0
        )

        state = GameState(
            round_wind=int(self.context.get("round_wind", 27)),
            seat_wind=int(self.context.get("seat_wind", 27)),
        )
        for s in recognized:
            state.hand_counts[s.tile_id] += 1  # type: ignore[index]
            if s.is_aka and s.code:
                state.aka_in_hand.append(s.code)

        # 宝牌指示牌：优先使用手动配置
        dora_str = str(self.context.get("dora", "")).strip()
        if dora_str:
            try:
                dcnts, _ = parse_mpsz(dora_str)
                for tid, c in enumerate(dcnts):
                    state.dora_indicators.extend([tid] * c)
            except ValueError:
                pass
        elif auto_dora_ids:
            state.dora_indicators = list(auto_dora_ids)

        # 全局可见牌：自动识别的四家牌河 + 手动补充的可见牌
        if auto_discards:
            for seat in ("self", "kamicha", "toimen", "shimocha"):
                state.discards[seat].extend(auto_discards.get(seat, []))
        manual_vis_counts = [0] * 34
        vis_str = str(self.context.get("visible", "")).strip()
        if vis_str:
            try:
                vcnts, _ = parse_mpsz(vis_str)
                manual_vis_counts = list(vcnts)
                for tid, c in enumerate(vcnts):
                    state.discards["toimen"].extend([tid] * c)
            except ValueError:
                pass
        self._last_manual_vis_counts = manual_vis_counts

        # 副露数：尊重手动覆盖；auto 模式严格要求 100% 槽位识别完成，并填入扫描到的真实副露牌面
        melds_cfg = self.context.get("melds", "auto")
        self_meld_ids = list((auto_melds or {}).get("self", []))
        if melds_cfg != "auto":
            meld_count = max(0, min(4, int(melds_cfg)))
            state.melds = _group_self_melds(self_meld_ids, meld_count)
        else:
            if (
                len(slots) > 0
                and len(recognized) == len(slots)
                and len(slots) in VALID_COMPLETE_SIZES
            ):
                if state.hand_size in (2, 5, 8, 11, 14):
                    state.melds = _group_self_melds(self_meld_ids, (14 - state.hand_size) // 3)
                elif state.hand_size in (1, 4, 7, 10, 13):
                    state.melds = _group_self_melds(self_meld_ids, (13 - state.hand_size) // 3)
        if auto_melds:
            for seat in ("kamicha", "toimen", "shimocha"):
                state.opponent_melds[seat] = list(auto_melds.get(seat, []))

        if not self.recognizer.templates:
            return (
                state,
                [],
                None,
                f"已切分 {len(slots)} 张牌，点“1. 抓取手牌切片”或 Ctrl+V 粘贴截图录入模板",
                False,
                0.0,
            )

        if len(slots) == 0:
            return state, [], None, "手牌区未检测到站立手牌（可展开区域标定自动定位）", False, 0.0

        # 存在未识别槽位时，不给出误导性出牌建议
        if len(recognized) < len(slots):
            missing_n = len(slots) - len(recognized)
            return (
                state,
                [],
                None,
                f"已认出 {len(recognized)}/{len(slots)} 张（还有 {missing_n} 张待补录模板或调整 ROI）",
                False,
                mean_conf,
            )

        valid, msg = state.validate()
        expected_discard = 14 - 3 * state.open_meld_count
        if valid and state.hand_size == expected_discard:
            all_advices = self.engine.evaluate(state, top_k=14)
            advices_list = [_advice_to_dict(a, include_wait_detail=(i < 3)) for i, a in enumerate(all_advices[:5])]
            self._last_eval_all_advices = all_advices
            self._last_eval_yaku_dirs = analyze_yaku_directions(state)
            self._last_eval_discard_opts = [
                _advice_to_dict(a, include_wait_detail=False) for a in all_advices
            ]
            self._last_eval_rem_stats = _build_remaining_stats(
                state, auto_discards=auto_discards, manual_vis_counts=manual_vis_counts, auto_melds=auto_melds
            )
            self._last_eval_hand_tiles = _build_hand_tile_codes(state)
            return state, advices_list, None, "", True, mean_conf

        if valid and state.hand_size == expected_discard - 1:
            wait_info = analyze_waiting_hand(state)
            self._last_eval_all_advices = []
            self._last_eval_yaku_dirs = list(wait_info.yaku_directions)
            self._last_eval_discard_opts = []
            self._last_eval_rem_stats = _build_remaining_stats(
                state, auto_discards=auto_discards, manual_vis_counts=manual_vis_counts, auto_melds=auto_melds
            )
            self._last_eval_hand_tiles = _build_hand_tile_codes(state)
            return state, [], _waiting_to_dict(wait_info), wait_info.summary, True, mean_conf

        self._last_eval_all_advices = []
        self._last_eval_yaku_dirs = analyze_yaku_directions(state) if state.hand_size >= 4 else []
        self._last_eval_discard_opts = []
        self._last_eval_rem_stats = _build_remaining_stats(
            state, auto_discards=auto_discards, manual_vis_counts=manual_vis_counts, auto_melds=auto_melds
        ) if state.hand_size > 0 else None
        self._last_eval_hand_tiles = _build_hand_tile_codes(state)
        return state, [], None, msg, False, mean_conf

    def grab_current_slots(self) -> Dict[str, Any]:
        with self.lock:
            slots = list(self.latest_slots) if len(self.latest_slots) >= 4 else list(self.last_valid_slots)
            self.frozen_crops = [s.crop_bgr.copy() for s in slots]
            self.frozen_snapshot_id += 1
            snap_id = self.frozen_snapshot_id
        return {
            "snapshot_id": snap_id,
            "slots": self._serialize_slots_for_label(slots),
            "similar_groups": _extract_similar_groups(slots),
        }

    def set_context(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        dora = str(payload.get("dora", "")).strip()
        if dora:
            try:
                parse_mpsz(dora)
            except ValueError as exc:
                return {"ok": False, "error": f"宝牌格式错误: {exc}"}

        visible = str(payload.get("visible", "")).strip()
        if visible:
            try:
                parse_mpsz(visible)
            except ValueError as exc:
                return {"ok": False, "error": f"可见牌格式错误: {exc}"}

        melds_raw = payload.get("melds", "auto")
        if str(melds_raw) == "auto":
            melds_val: Any = "auto"
        else:
            try:
                mv = int(melds_raw)
                if not 0 <= mv <= 4:
                    raise ValueError("0~4")
                melds_val = mv
            except ValueError:
                return {"ok": False, "error": "副露组数需为 auto 或 0~4"}

        round_wind = int(payload.get("round_wind", 27))
        seat_wind = int(payload.get("seat_wind", 27))
        if round_wind not in (27, 28) or seat_wind not in (27, 28, 29, 30):
            return {"ok": False, "error": "风牌设置无效"}

        self.context = {
            "dora": dora,
            "melds": melds_val,
            "round_wind": round_wind,
            "seat_wind": seat_wind,
            "visible": visible,
        }
        self._invalidate_frame_cache()
        self.stabilizer.reset()
        with self.lock:
            self.state_payload["context"] = dict(self.context)
        return {"ok": True, "context": dict(self.context)}

    def set_hand_roi(self, roi: List[float]) -> Dict[str, Any]:
        if len(roi) != 4:
            return {"ok": False, "error": "ROI 必须包含 4 个数值"}
        rx = round(max(0.0, min(0.95, float(roi[0]))), 4)
        ry = round(max(0.0, min(0.95, float(roi[1]))), 4)
        rw = round(max(0.05, min(1.0 - rx, float(roi[2]))), 4)
        rh = round(max(0.04, min(1.0 - ry, float(roi[3]))), 4)
        clean_roi = [rx, ry, rw, rh]
        self.cfg.setdefault("rois", {})["hand"] = clean_roi
        self._save_config()
        self._invalidate_frame_cache()
        self.stabilizer.reset()
        with self.lock:
            self.state_payload["hand_roi"] = clean_roi
        return {"ok": True, "roi": clean_roi}

    def _capture_full_window_bgr(self) -> Tuple[np.ndarray, str]:
        keyword = self.cfg.get("window_title_keyword", "雀魂,Mahjong Soul,Majsoul")
        mon_idx = int(self.cfg.get("monitor_index", 1))
        win, matched_title, hwnd = find_window_info(keyword)
        if hwnd:
            pw_frame = grab_window_bgr(hwnd, client_area=True)
            if pw_frame is not None:
                return pw_frame, matched_title

        import mss

        with (mss.MSS() if hasattr(mss, "MSS") else mss.mss()) as sct:
            if win is None:
                monitors = sct.monitors
                win = monitors[min(max(1, mon_idx), len(monitors) - 1)]
                matched_title = ""
            raw = sct.grab(win)
            frame_bgr = np.asarray(raw)[:, :, :3].copy()
        return frame_bgr, matched_title

    def get_window_preview_jpg(self) -> bytes:
        frame_bgr, _ = self._capture_full_window_bgr()
        h, w = frame_bgr.shape[:2]
        roi = self.cfg.get("rois", {}).get("hand", [0.115, 0.835, 0.745, 0.155])
        img = Image.fromarray(frame_bgr[:, :, ::-1])
        draw = ImageDraw.Draw(img)
        # 绘出四家牌河 ROI（紫色）与四家副露 ROI（绿色），用于直观核对扫描区域
        for seat, rbox in self.table_scanner.river_rois.items():
            rx1 = int(round(rbox[0] * w))
            ry1 = int(round(rbox[1] * h))
            rx2 = int(round((rbox[0] + rbox[2]) * w))
            ry2 = int(round((rbox[1] + rbox[3]) * h))
            draw.rectangle([rx1, ry1, rx2, ry2], outline=(167, 139, 250), width=2)
            draw.text((rx1 + 3, ry1 + 2), seat, fill=(221, 214, 254))
        for seat, mbox in self.table_scanner.meld_rois.items():
            mx1 = int(round(mbox[0] * w))
            my1 = int(round(mbox[1] * h))
            mx2 = int(round((mbox[0] + mbox[2]) * w))
            my2 = int(round((mbox[1] + mbox[3]) * h))
            draw.rectangle([mx1, my1, mx2, my2], outline=(52, 211, 153), width=2)
            draw.text((mx1 + 3, my1 + 2), f"m:{seat}", fill=(167, 243, 208))
        # 宝牌 ROI
        dora_roi = self.cfg.get("rois", {}).get("dora")
        if dora_roi and len(dora_roi) == 4:
            dx1 = int(round(dora_roi[0] * w))
            dy1 = int(round(dora_roi[1] * h))
            dx2 = int(round((dora_roi[0] + dora_roi[2]) * w))
            dy2 = int(round((dora_roi[1] + dora_roi[3]) * h))
            draw.rectangle([dx1, dy1, dx2, dy2], outline=(251, 191, 36), width=2)
            draw.text((dx1 + 3, dy1 + 2), "dora", fill=(254, 240, 138))
        # 手牌 ROI
        x1 = int(round(roi[0] * w))
        y1 = int(round(roi[1] * h))
        x2 = int(round((roi[0] + roi[2]) * w))
        y2 = int(round((roi[1] + roi[3]) * h))
        draw.rectangle([x1, y1, x2, y2], outline=(56, 189, 248), width=4)
        # 吃/碰/杠/跳过动作栏 ROI
        arx, ary, arw, arh = self.cfg.get("rois", {}).get("actions", DEFAULT_ACTIONS_ROI)
        draw.rectangle(
            [int(round(arx * w)), int(round(ary * h)), int(round((arx + arw) * w)), int(round((ary + arh) * h))],
            outline=(251, 146, 60), width=2,
        )
        draw.text((int(round(arx * w)) + 3, int(round(ary * h)) + 2), "actions", fill=(254, 215, 170))
        if w > 720:
            nh = max(1, int(round(h * 720.0 / w)))
            img = img.resize((720, nh), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=78)
        return buf.getvalue()

    def auto_calibrate_roi(self) -> Dict[str, Any]:
        frame_bgr, _ = self._capture_full_window_bgr()
        located = auto_locate_hand_roi(frame_bgr)
        if located is None:
            return {"ok": False, "error": "当前画面未检测到站立手牌，请切到雀魂对局界面后重试"}
        hand_bgr = crop_normalized_roi(frame_bgr, tuple(located))
        slots = self.recognizer.recognize_slots(hand_bgr)
        self.set_hand_roi(located)
        return {"ok": True, "roi": located, "slot_count": len(slots)}

    def parse_uploaded_screenshot(self, data_url: str) -> Dict[str, Any]:
        if "," in data_url:
            _, b64_part = data_url.split(",", 1)
        else:
            b64_part = data_url
        raw = base64.b64decode(b64_part)
        rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
        frame_bgr = rgb[:, :, ::-1].copy()

        rois = self.cfg.get("rois", {"hand": [0.115, 0.835, 0.745, 0.155]})
        hand_roi = tuple(rois.get("hand", [0.115, 0.835, 0.745, 0.155]))
        hand_bgr = crop_normalized_roi(frame_bgr, hand_roi)
        slots = self.recognizer.recognize_slots(hand_bgr)

        auto_roi: Optional[List[float]] = None
        if len(slots) < 4:
            located = auto_locate_hand_roi(frame_bgr)
            if located is not None:
                auto_roi = located
                hand_bgr = crop_normalized_roi(frame_bgr, tuple(located))
                slots = self.recognizer.recognize_slots(hand_bgr)

        state, advices_list, wait_dict, status_msg, is_ok, _ = self._evaluate_slots(slots)
        yaku_dirs = list(getattr(self, "_last_eval_yaku_dirs", []))
        rem_stats = getattr(self, "_last_eval_rem_stats", None)
        disc_opts = list(getattr(self, "_last_eval_discard_opts", []))
        hand_tiles = list(getattr(self, "_last_eval_hand_tiles", []))
        with self.lock:
            self.frozen_crops = [s.crop_bgr.copy() for s in slots]
            self.frozen_snapshot_id += 1
            snap_id = self.frozen_snapshot_id
            if len(slots) >= 4:
                self.last_valid_slots = slots
            if is_ok:
                self._last_complete_state = state
                self._last_all_advices = list(getattr(self, "_last_eval_all_advices", []))

        return {
            "snapshot_id": snap_id,
            "slots": self._serialize_slots_for_label(slots),
            "similar_groups": _extract_similar_groups(slots),
            "advices": advices_list,
            "waiting_info": wait_dict,
            "yaku_directions": yaku_dirs,
            "remaining_stats": rem_stats,
            "discard_options": disc_opts,
            "hand_tiles": hand_tiles,
            "auto_roi": auto_roi,
            "hand_mpsz": counts_to_mpsz(state.hand_counts),
            "message": status_msg,
        }

    def save_labeled_templates(
        self,
        items: List[Dict[str, Any]],
        snapshot_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        saved = 0
        with self.lock:
            if snapshot_id is not None and int(snapshot_id) != self.frozen_snapshot_id:
                return {
                    "ok": False,
                    "error": "切片已刷新（可能有另一窗口重新抓取），请核对后再保存",
                }
            crops = list(self.frozen_crops)

        for item in items:
            idx = int(item.get("index", -1))
            code = str(item.get("code", "")).strip().lower()
            if not (0 <= idx < len(crops)):
                continue
            try:
                code_to_tile(code)
            except ValueError:
                continue
            self.recognizer.save_template_sample(crops[idx], code, max_variants=4)
            saved += 1

        total = self._reload_all_recognizers()
        slots_after = self.recognizer.recognize_crops(crops) if crops else []
        state, advices_list, wait_dict, status_msg, is_ok, mean_conf = self._evaluate_slots(slots_after)
        yaku_dirs = list(getattr(self, "_last_eval_yaku_dirs", []))
        rem_stats = getattr(self, "_last_eval_rem_stats", None)
        disc_opts = list(getattr(self, "_last_eval_discard_opts", []))
        hand_tiles = list(getattr(self, "_last_eval_hand_tiles", []))

        with self.lock:
            self.state_payload["template_count"] = total
            if slots_after:
                self.state_payload["hand_mpsz"] = counts_to_mpsz(state.hand_counts)
                self.state_payload["advices"] = advices_list
                self.state_payload["waiting_info"] = wait_dict
                self.state_payload["yaku_directions"] = yaku_dirs
                self.state_payload["remaining_stats"] = rem_stats
                self.state_payload["discard_options"] = disc_opts
                self.state_payload["hand_tiles"] = hand_tiles
                self.state_payload["message"] = status_msg
                self.state_payload["avg_conf"] = round(mean_conf, 4)
                if is_ok:
                    self._last_complete_state = state
                    self._last_all_advices = list(getattr(self, "_last_eval_all_advices", []))

        return {
            "ok": True,
            "saved": saved,
            "total": total,
            "slots": self._serialize_slots_for_label(slots_after),
            "advices": advices_list,
            "waiting_info": wait_dict,
            "yaku_directions": yaku_dirs,
            "remaining_stats": rem_stats,
            "discard_options": disc_opts,
            "hand_tiles": hand_tiles,
            "message": status_msg,
        }

    def list_templates(self) -> List[Dict[str, Any]]:
        variants = self.recognizer.template_variants_by_code()
        out: List[Dict[str, Any]] = []
        for code in ALL_TILE_CODES:
            paths = variants.get(code, [])
            b64 = ""
            if paths:
                try:
                    rgb = np.asarray(Image.open(paths[0]).convert("RGB"))
                    b64 = _encode_crop_b64(rgb[:, :, ::-1])
                except Exception:
                    b64 = ""
            out.append({"code": code, "count": len(paths), "b64": b64})
        return out

    def delete_template(self, code: str, variant: str = "") -> Dict[str, Any]:
        clean = code.strip().lower()
        try:
            code_to_tile(clean)
        except ValueError:
            return {"ok": False, "error": "无效的牌代码"}

        removed = 0
        if self.templates_dir.exists():
            if variant:
                target = self.templates_dir / Path(variant).name
                if target.exists() and target.stem.split("__")[0].lower() == clean:
                    target.unlink()
                    removed = 1
            else:
                for p in list(self.templates_dir.glob("*.png")):
                    if p.stem.split("__")[0].lower() == clean:
                        p.unlink()
                        removed += 1

        total = self._reload_all_recognizers()
        return {"ok": True, "removed": removed, "total": total}

    def _build_state_from_payload(self, payload: Dict[str, Any]) -> Tuple[Optional[GameState], str, List[int]]:
        hand_mpsz = str(payload.get("hand_mpsz", "")).strip()
        if not hand_mpsz:
            return None, "请输入 MPSZ 手牌（例如 223456m23678p678s）", [0] * 34
        try:
            hand_counts, akas = parse_mpsz(hand_mpsz)
        except ValueError as exc:
            return None, f"手牌格式错误: {exc}", [0] * 34
        dora_ids: List[int] = []
        dora_raw = payload.get("dora", "")
        if isinstance(dora_raw, list):
            dora_ids = [int(x) for x in dora_raw if 0 <= int(x) < 34]
        elif str(dora_raw).strip():
            try:
                dcnts, _ = parse_mpsz(str(dora_raw).strip())
                for tid, c in enumerate(dcnts):
                    dora_ids.extend([tid] * c)
            except ValueError as exc:
                return None, f"宝牌格式错误: {exc}", [0] * 34
        melds_raw = payload.get("melds", "auto")
        hand_sz = sum(hand_counts)
        if str(melds_raw) == "auto" or melds_raw is None or melds_raw == "":
            if hand_sz in (2, 5, 8, 11, 14):
                open_m = (14 - hand_sz) // 3
            elif hand_sz in (1, 4, 7, 10, 13):
                open_m = (13 - hand_sz) // 3
            else:
                open_m = 0
        else:
            open_m = max(0, min(4, int(melds_raw)))
        discards: Dict[str, List[int]] = {"self": [], "shimocha": [], "toimen": [], "kamicha": []}
        auto_disc = payload.get("auto_discards")
        if isinstance(auto_disc, dict):
            for seat in ("self", "kamicha", "toimen", "shimocha"):
                for item in auto_disc.get(seat) or []:
                    try:
                        tid, _ = code_to_tile(str(item))
                        discards[seat].append(tid)
                    except ValueError:
                        continue
        manual_vis = [0] * 34
        vis_str = str(payload.get("visible", "")).strip()
        if vis_str:
            try:
                vcnts, _ = parse_mpsz(vis_str)
                manual_vis = list(vcnts)
                for tid, c in enumerate(vcnts):
                    discards["toimen"].extend([tid] * c)
            except ValueError as exc:
                return None, f"可见牌格式错误: {exc}", [0] * 34
        round_wind = int(payload.get("round_wind", self.context.get("round_wind", 27)))
        seat_wind = int(payload.get("seat_wind", self.context.get("seat_wind", 27)))
        st = GameState(
            hand_counts=hand_counts,
            aka_in_hand=akas,
            melds=[Meld(kind="pon", tiles=[]) for _ in range(open_m)],
            dora_indicators=dora_ids,
            discards=discards,
            round_wind=round_wind if round_wind in (27, 28) else 27,
            seat_wind=seat_wind if seat_wind in (27, 28, 29, 30) else 27,
        )
        return st, "", manual_vis

    def analyze_custom_hand(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        st, err, manual_vis = self._build_state_from_payload(payload)
        if st is None:
            return {"ok": False, "error": err}
        valid, msg = st.validate()
        if not valid:
            return {"ok": False, "error": msg}
        expected_discard = 14 - 3 * st.open_meld_count
        auto_disc = payload.get("auto_discards")
        auto_disc_ids: Dict[str, List[int]] = {}
        if isinstance(auto_disc, dict):
            for seat in ("self", "kamicha", "toimen", "shimocha"):
                auto_disc_ids[seat] = []
                for item in auto_disc.get(seat) or []:
                    try:
                        tid, _ = code_to_tile(str(item))
                        auto_disc_ids[seat].append(tid)
                    except ValueError:
                        continue
        rem_stats = _build_remaining_stats(st, auto_discards=auto_disc_ids, manual_vis_counts=manual_vis)
        hand_tiles = _build_hand_tile_codes(st)
        if st.hand_size == expected_discard:
            all_adv = self.engine.evaluate(st, top_k=14)
            return {
                "ok": True,
                "mode": "discard",
                "hand_mpsz": counts_to_mpsz(st.hand_counts),
                "open_melds": st.open_meld_count,
                "hand_tiles": hand_tiles,
                "advices": [_advice_to_dict(a, include_wait_detail=(i < 3)) for i, a in enumerate(all_adv[:5])],
                "discard_options": [_advice_to_dict(a, include_wait_detail=False) for a in all_adv],
                "waiting_info": None,
                "yaku_directions": analyze_yaku_directions(st),
                "remaining_stats": rem_stats,
                "dora_ind_codes": [tile_to_code(t) for t in st.dora_indicators],
            }
        wait_info = analyze_waiting_hand(st)
        return {
            "ok": True,
            "mode": "wait",
            "hand_mpsz": counts_to_mpsz(st.hand_counts),
            "open_melds": st.open_meld_count,
            "hand_tiles": hand_tiles,
            "advices": [],
            "discard_options": [],
            "waiting_info": _waiting_to_dict(wait_info),
            "yaku_directions": list(wait_info.yaku_directions),
            "remaining_stats": rem_stats,
            "dora_ind_codes": [tile_to_code(t) for t in st.dora_indicators],
        }

    def compare_discard_api(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        chosen_code = str(payload.get("chosen_code", "")).strip().lower()
        if not chosen_code:
            return {"ok": False, "error": "缺少 chosen_code"}
        try:
            chosen_tid, _ = code_to_tile(chosen_code)
        except ValueError:
            return {"ok": False, "error": f"无效牌代码: {chosen_code}"}

        # 支持传入任意练习/复盘手牌，否则使用当前实时手牌
        if str(payload.get("hand_mpsz", "")).strip():
            st, err, _ = self._build_state_from_payload(payload)
            if st is None:
                return {"ok": False, "error": err}
            valid, msg = st.validate()
            if not valid:
                return {"ok": False, "error": msg}
            all_adv = self.engine.evaluate(st, top_k=14)
        else:
            with self.lock:
                st = self._last_complete_state
                all_adv = list(self._last_all_advices)
            if st is None or not all_adv:
                return {"ok": False, "error": "当前没有可对比的 14 张出牌手牌（请等待摸牌或在复盘 tab 载入历史手牌）"}

        res = compare_discard_choice(st, chosen_tid, all_adv)
        res["hand_mpsz"] = counts_to_mpsz(st.hand_counts)
        return res

    def score_simulation_api(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        win_code = str(payload.get("win_code", "")).strip().lower()
        hand_mpsz = str(payload.get("hand_mpsz", "")).strip()
        if hand_mpsz:
            st, err, _ = self._build_state_from_payload(payload)
            if st is None:
                return {"ok": False, "error": err}
        else:
            with self.lock:
                st = self._last_complete_state
            if st is None:
                return {"ok": False, "error": "当前无可用手牌，请先输入练习手牌"}

        counts = list(st.hand_counts)
        aka_cnt = int(payload.get("aka_count", len(st.aka_in_hand)))
        discard_first = str(payload.get("discard_first", "")).strip().lower()
        if discard_first:
            try:
                df_tid, _ = code_to_tile(discard_first)
                if counts[df_tid] > 0:
                    counts[df_tid] -= 1
                    aka_map = {4: "0m", 13: "0p", 22: "0s"}
                    ac = aka_map.get(df_tid)
                    if ac and ac in st.aka_in_hand and counts[df_tid] < st.aka_in_hand.count(ac):
                        aka_cnt = max(0, aka_cnt - 1)
            except ValueError:
                pass
        win_tid: Optional[int] = None
        if win_code:
            try:
                win_tid, is_aka = code_to_tile(win_code)
            except ValueError:
                return {"ok": False, "error": f"无效待牌: {win_code}"}
            expected_wait = 13 - 3 * st.open_meld_count
            if sum(counts) == expected_wait:
                counts[win_tid] += 1
        else:
            # 14张已和牌或取最后一张
            nz = [t for t in range(34) if counts[t] > 0]
            win_tid = nz[-1] if nz else 0

        if win_code in ("0m", "0p", "0s"):
            aka_cnt += 1
        sc = score_winning_hand(
            standing_counts=counts,
            win_tile=int(win_tid),
            melds=st.melds,
            is_tsumo=bool(payload.get("is_tsumo", False)),
            is_riichi=bool(payload.get("is_riichi", False)),
            is_ippatsu=bool(payload.get("is_ippatsu", False)),
            round_wind=int(payload.get("round_wind", st.round_wind)),
            seat_wind=int(payload.get("seat_wind", st.seat_wind)),
            dora_tiles=st.dora_tiles,
            aka_count=aka_cnt,
        )
        return {"ok": True, "win_code": tile_to_code(int(win_tid)), "score": sc.to_dict()}

    def loop(self) -> None:
        import mss

        frame_count = 0
        fps = max(1, min(6, int(self.cfg.get("fps", 3))))
        interval = 1.0 / float(fps)
        last_pw_ts = 0.0
        mss_cls = mss.MSS if hasattr(mss, "MSS") else mss.mss

        with mss_cls() as sct:
            while self._running:
                t_start = time.monotonic()
                try:
                    rois = self.cfg.get("rois", {"hand": [0.115, 0.835, 0.745, 0.155]})
                    rx, ry, rw, rh = rois.get("hand", [0.115, 0.835, 0.745, 0.155])
                    keyword = self.cfg.get("window_title_keyword", "雀魂,Mahjong Soul,Majsoul")
                    mon_idx = int(self.cfg.get("monitor_index", 1))

                    win, matched_title, hwnd = find_window_info(keyword)
                    dora_source = None
                    capture_mode = "mss"
                    hand_bgr: Optional[np.ndarray] = None

                    if win is not None and hwnd:
                        sub_region = {
                            "left": int(win["left"] + win["width"] * rx),
                            "top": int(win["top"] + win["height"] * ry),
                            "width": max(64, int(win["width"] * rw)),
                            "height": max(48, int(win["height"] * rh)),
                        }
                        if is_region_unoccluded(hwnd, sub_region):
                            # 窗口未被遮挡：优先使用 mss，绝不打扰 Chromium WebGL
                            raw = sct.grab(sub_region)
                            hand_bgr = np.asarray(raw)[:, :, :3].copy()
                            capture_mode = "mss"
                        else:
                            # 窗口被遮挡：限频使用 PrintWindow（约 1 FPS），避免高频触发 WebGL 丢帧
                            if (t_start - last_pw_ts) < 0.9:
                                time.sleep(0.1)
                                continue
                            last_pw_ts = t_start
                            pw_frame = grab_window_bgr(hwnd, client_area=True)
                            if pw_frame is not None:
                                fh, fw = pw_frame.shape[:2]
                                win = {"left": 0, "top": 0, "width": fw, "height": fh}
                                hand_bgr = crop_normalized_roi(pw_frame, (rx, ry, rw, rh)).copy()
                                dora_source = pw_frame
                                capture_mode = "printwindow"
                            else:
                                # 遮挡且 PrintWindow 返回黑屏（常见于 WebGL 休眠），保持当前显示不抓取遮挡窗口
                                with self.lock:
                                    self.state_payload["status_label"] = "等待前台"
                                    self.state_payload["window_title"] = matched_title
                                    self.state_payload["window_size"] = f"{win['width']}x{win['height']}"
                                    self.state_payload["message"] = "雀魂窗口被遮挡且画布未刷新（请将雀魂窗口切到前台或取消遮挡）"
                                time.sleep(0.4)
                                continue
                    else:
                        monitors = sct.monitors
                        win = monitors[min(max(1, mon_idx), len(monitors) - 1)]
                        matched_title = ""
                        sub_region = {
                            "left": int(win["left"] + win["width"] * rx),
                            "top": int(win["top"] + win["height"] * ry),
                            "width": max(64, int(win["width"] * rw)),
                            "height": max(48, int(win["height"] * rh)),
                        }
                        raw = sct.grab(sub_region)
                        hand_bgr = np.asarray(raw)[:, :, :3].copy()
                        capture_mode = "fallback"

                    frame_count += 1
                    actions_roi = tuple(rois.get("actions", DEFAULT_ACTIONS_ROI))
                    bar_bgr: Optional[np.ndarray] = None
                    if dora_source is None and win is not None:
                        arx, ary, arw, arh = actions_roi
                        ax = int(win["left"] + win["width"] * arx)
                        ay = int(win["top"] + win["height"] * ary)
                        aw = max(64, int(win["width"] * arw))
                        ah = max(40, int(win["height"] * arh))
                        bar_bgr = np.asarray(
                            sct.grab({"left": ax, "top": ay, "width": aw, "height": ah})
                        )[:, :, :3].copy()

                    # 帧差快速跳过：手牌区与动作栏均未变化时跳过切分、识别、动作检测与重绘
                    hand_thumb = hand_bgr[::4, ::4]
                    bar_thumb = (
                        bar_bgr[::4, ::4]
                        if bar_bgr is not None
                        else (
                            dora_source[
                                int(dora_source.shape[0] * actions_roi[1]) : int(
                                    dora_source.shape[0] * (actions_roi[1] + actions_roi[3])
                                ),
                                int(dora_source.shape[1] * actions_roi[0]) : int(
                                    dora_source.shape[1] * (actions_roi[0] + actions_roi[2])
                                ),
                            ][::4, ::4]
                            if dora_source is not None
                            else None
                        )
                    )
                    cur_win_size = (int(win["width"]), int(win["height"]))
                    hand_same = (
                        self._prev_hand_thumb is not None
                        and self._prev_hand_thumb.shape == hand_thumb.shape
                        and float(
                            np.abs(
                                hand_thumb.astype(np.int16)
                                - self._prev_hand_thumb.astype(np.int16)
                            ).mean()
                        )
                        < 0.8
                    )
                    bar_same = (
                        (bar_thumb is None and self._prev_bar_thumb is None)
                        or (
                            bar_thumb is not None
                            and self._prev_bar_thumb is not None
                            and self._prev_bar_thumb.shape == bar_thumb.shape
                            and float(
                                np.abs(
                                    bar_thumb.astype(np.int16)
                                    - self._prev_bar_thumb.astype(np.int16)
                                ).mean()
                            )
                            < 1.0
                        )
                    )
                    dora_due = (
                        not str(self.context.get("dora", "")).strip()
                        and "dora" in rois
                        and len(self.recognizer.templates) >= 1
                        and (t_start - self._last_dora_check_ts) >= 2.0
                    )
                    river_due = (
                        capture_mode != "fallback"
                        and win is not None
                        and len(self.recognizer.templates) >= 1
                        and (t_start - self._last_river_check_ts) >= 1.0
                    )
                    if (
                        hand_same
                        and bar_same
                        and not dora_due
                        and not river_due
                        and not self._prev_is_held
                        and self._prev_capture_mode == capture_mode
                        and self._prev_win_size == cur_win_size
                    ):
                        with self.lock:
                            self.state_payload["status_label"] = "监控中"
                            self.state_payload["capture_mode"] = capture_mode
                            self.state_payload["window_title"] = matched_title
                            self.state_payload["window_size"] = f"{win['width']}x{win['height']}"
                            self.state_payload["frame_count"] = frame_count
                        elapsed = time.monotonic() - t_start
                        time.sleep(max(0.05, interval - elapsed))
                        continue

                    # 按需轻量检测宝牌（仅在未手动指定且画面变化明显时）
                    auto_dora_ids: List[int] = list(self._cached_dora_ids)
                    if (
                        not str(self.context.get("dora", "")).strip()
                        and "dora" in rois
                        and len(self.recognizer.templates) >= 1
                        and (dora_due or not hand_same)
                    ):
                        self._last_dora_check_ts = t_start
                        drx, dry, drw, drh = rois["dora"]
                        if dora_source is not None:
                            dora_bgr = crop_normalized_roi(dora_source, (drx, dry, drw, drh)).copy()
                        else:
                            dora_region = {
                                "left": int(win["left"] + win["width"] * drx),
                                "top": int(win["top"] + win["height"] * dry),
                                "width": max(32, int(win["width"] * drw)),
                                "height": max(32, int(win["height"] * drh)),
                            }
                            dora_bgr = np.asarray(sct.grab(dora_region))[:, :, :3].copy()
                        need_scan = (
                            self._last_dora_crop is None
                            or self._last_dora_crop.shape != dora_bgr.shape
                            or float(np.abs(dora_bgr.astype(np.int16) - self._last_dora_crop.astype(np.int16)).mean()) > 4.0
                        )
                        if need_scan:
                            self._last_dora_crop = dora_bgr
                            ind_dets = self.recognizer.detect_dora_indicators(dora_bgr)
                            cand_ids = [tid for _, tid, _ in ind_dets]
                            cand_codes = [code for code, _, _ in ind_dets]
                            if cand_ids == self._cached_dora_ids:
                                self._pending_dora_ids = None
                                self._pending_dora_count = 0
                            elif not self._cached_dora_ids and cand_ids:
                                # 首次识别直接采纳高置信指示牌
                                self._cached_dora_ids = cand_ids
                                self._cached_dora_codes = cand_codes
                                self._pending_dora_ids = None
                                self._pending_dora_count = 0
                            elif cand_ids == self._pending_dora_ids:
                                self._pending_dora_count += 1
                                if self._pending_dora_count >= 2:
                                    self._cached_dora_ids = cand_ids
                                    self._cached_dora_codes = cand_codes
                                    self._pending_dora_ids = None
                                    self._pending_dora_count = 0
                            else:
                                self._pending_dora_ids = cand_ids
                                self._pending_dora_count = 1
                        auto_dora_ids = list(self._cached_dora_ids)

                    slots = self.recognizer.recognize_slots(hand_bgr)
                    recognized = [s for s in slots if s.tile_id is not None]
                    cur_hand_counts = [0] * 34
                    for s in recognized:
                        cur_hand_counts[s.tile_id] += 1  # type: ignore[index]

                    # 周期/手牌变动时扫描四家牌河与四家吃碰杠副露，将全局可见牌与自河振听接入牌效与算番
                    cached_full_frame: Optional[np.ndarray] = dora_source
                    if river_due or (not hand_same and capture_mode != "fallback" and win is not None):
                        self._last_river_check_ts = t_start
                        if cached_full_frame is None and win is not None:
                            cached_full_frame = np.asarray(sct.grab(win))[:, :, :3].copy()
                        if cached_full_frame is not None:
                            hand_right_norm_x: Optional[float] = None
                            if slots and hand_bgr.shape[1] > 0:
                                last_x2 = max(s.box[2] for s in slots)
                                # 仅留 0.002 的安全缝，避免切掉右下角横置鸣牌（如 碰东）的左半边
                                hand_right_norm_x = rx + (last_x2 / float(hand_bgr.shape[1])) * rw + 0.002
                                if len(slots) in (1, 2, 4, 5, 7, 8, 10, 11):
                                    hand_right_norm_x = min(hand_right_norm_x, 0.76)
                            rscan = self.table_scanner.scan_frame(
                                cached_full_frame,
                                hand_counts=cur_hand_counts if len(recognized) == len(slots) else None,
                                dora_indicators=auto_dora_ids,
                                hand_right_norm_x=hand_right_norm_x,
                                scan_melds=(len(slots) < 13),
                            )
                            self._cached_discards = {k: list(v) for k, v in rscan.discards.items()}
                            self._cached_discard_codes = {k: list(v) for k, v in rscan.discard_codes.items()}
                            if len(slots) >= 13:
                                # 新局开始（门清 13/14 张），清空自家旧副露缓存，仅保留他家已扫副露
                                self._cached_melds = {"self": [], "kamicha": list(rscan.melds.get("kamicha", [])), "toimen": list(rscan.melds.get("toimen", [])), "shimocha": list(rscan.melds.get("shimocha", []))}
                                self._cached_meld_codes = {"self": [], "kamicha": list(rscan.meld_codes.get("kamicha", [])), "toimen": list(rscan.meld_codes.get("toimen", [])), "shimocha": list(rscan.meld_codes.get("shimocha", []))}
                            else:
                                self._cached_melds = {k: list(v) for k, v in rscan.melds.items()}
                                self._cached_meld_codes = {k: list(v) for k, v in rscan.meld_codes.items()}

                    state, advices_list, wait_dict, status_msg, is_complete, mean_conf = (
                        self._evaluate_slots(
                            slots,
                            auto_dora_ids=auto_dora_ids,
                            auto_discards=self._cached_discards,
                            auto_melds=self._cached_melds,
                        )
                    )
                    cur_all_advices = list(getattr(self, "_last_eval_all_advices", []))
                    cur_yaku_dirs = list(getattr(self, "_last_eval_yaku_dirs", []))
                    cur_disc_opts = list(getattr(self, "_last_eval_discard_opts", []))
                    cur_rem_stats = getattr(self, "_last_eval_rem_stats", None)
                    cur_hand_tiles = list(getattr(self, "_last_eval_hand_tiles", []))

                    sig = (
                        (
                            tuple(state.hand_counts),
                            tuple(state.dora_indicators),
                            state.open_meld_count,
                            tuple(state.visible_counts()),
                            tuple(sorted(set(state.discards.get("self", [])))),
                        )
                        if is_complete
                        else None
                    )
                    frame_payload = {
                        "hand_mpsz": counts_to_mpsz(state.hand_counts),
                        "advices": advices_list,
                        "waiting_info": wait_dict,
                        "message": status_msg,
                        "yaku_directions": cur_yaku_dirs,
                        "discard_options": cur_disc_opts,
                        "remaining_stats": cur_rem_stats,
                        "hand_tiles": cur_hand_tiles,
                    }
                    effective_payload, is_held = self.stabilizer.update(
                        signature=sig,
                        payload=frame_payload,
                        is_valid_complete=is_complete,
                        mean_conf=mean_conf,
                        now=t_start,
                    )

                    if effective_payload is not None:
                        shown_advices = effective_payload["advices"]
                        shown_wait = effective_payload["waiting_info"]
                        shown_mpsz = effective_payload["hand_mpsz"]
                        shown_msg = effective_payload["message"]
                        shown_yaku_dirs = effective_payload.get("yaku_directions", cur_yaku_dirs)
                        shown_disc_opts = effective_payload.get("discard_options", cur_disc_opts)
                        shown_rem_stats = effective_payload.get("remaining_stats", cur_rem_stats)
                        shown_hand_tiles = effective_payload.get("hand_tiles", cur_hand_tiles)
                    else:
                        shown_advices = advices_list
                        shown_wait = wait_dict
                        shown_mpsz = counts_to_mpsz(state.hand_counts)
                        shown_msg = status_msg
                        shown_yaku_dirs = cur_yaku_dirs
                        shown_disc_opts = cur_disc_opts
                        shown_rem_stats = cur_rem_stats
                        shown_hand_tiles = cur_hand_tiles

                    best_code = shown_advices[0]["tile_code"] if shown_advices else None
                    is_aka_discard = bool(shown_advices[0]["is_aka_discard"]) if shown_advices else False
                    is_tsumo = bool(shown_advices[0]["is_tsumo"]) if shown_advices else False

                    # 检测吃/碰/杠/立直/荣和/跳过动作栏并给出只读推荐
                    call_prompt_dict: Optional[Dict[str, Any]] = None
                    call_advice_dict: Optional[Dict[str, Any]] = None
                    if dora_source is not None:
                        call_state = self.call_detector.detect_buttons_in_frame(
                            dora_source, actions_roi=actions_roi
                        )
                        full_for_river = dora_source
                    elif bar_bgr is not None and win is not None:
                        arx, ary, _, _ = actions_roi
                        call_state = self.call_detector.detect_buttons_in_bar(
                            bar_bgr,
                            origin_xy=(int(win["width"] * arx), int(win["height"] * ary)),
                            full_size_wh=(win["width"], win["height"]),
                        )
                        full_for_river = cached_full_frame
                    else:
                        call_state = None
                        full_for_river = None

                    if call_state is not None and call_state.active:
                        # 仅在确实出现动作弹窗时抓取完整桌面用于识别发光来牌（低开销）
                        if full_for_river is None and win is not None:
                            full_for_river = np.asarray(sct.grab(win))[:, :, :3].copy()
                        claimed_code = claimed_tid = None
                        claimed_score = 0.0
                        claimed_box = None
                        claimed_norm_box = None
                        claimed_source = ""
                        # 仅将真实模板命中的 ron/tsumo/riichi 传入自动决策，防止红色色带误报荣和
                        trusted_actions = [
                            b.kind
                            for b in call_state.buttons
                            if b.kind != "skip"
                            and not (b.source == "ribbon" and b.kind in ("ron", "tsumo", "riichi"))
                        ]
                        if not trusted_actions:
                            trusted_actions = [
                                "unknown_call"
                                for b in call_state.buttons
                                if b.kind != "skip"
                            ]
                        if full_for_river is not None:
                            claimed_code, claimed_tid, claimed_score, claimed_box = (
                                self.call_detector.identify_glowing_discard(
                                    full_for_river,
                                    self.recognizer,
                                    hand_counts=state.hand_counts,
                                    offered_actions=trusted_actions,
                                    table_scanner=self.table_scanner,
                                )
                            )
                            if claimed_tid is not None:
                                claimed_source = "river"
                            if claimed_box is not None:
                                fh_r, fw_r = full_for_river.shape[:2]
                                claimed_norm_box = [
                                    round(claimed_box[0] / max(1, fw_r), 4),
                                    round(claimed_box[1] / max(1, fh_r), 4),
                                    round(claimed_box[2] / max(1, fw_r), 4),
                                    round(claimed_box[3] / max(1, fh_r), 4),
                                ]
                        # 高亮呼吸闪烁短时保持：同一手牌下 0.8s 内复用刚确认的来牌，避免“定位/未定位”反复跳动
                        hand_mpsz_tmp = counts_to_mpsz(state.hand_counts)
                        if claimed_tid is not None and claimed_code:
                            self._last_claimed_cache = (
                                hand_mpsz_tmp, claimed_code, claimed_tid, claimed_score,
                                claimed_norm_box, claimed_source, t_start,
                            )
                        elif (
                            self._last_claimed_cache is not None
                            and self._last_claimed_cache[0] == hand_mpsz_tmp
                            and (t_start - self._last_claimed_cache[6]) < 0.8
                        ):
                            _, claimed_code, claimed_tid, claimed_score, claimed_norm_box, claimed_source, _ = self._last_claimed_cache
                        # 仅碰且手牌只有唯一对子/刻子时，作为诚实兜底推算来牌
                        if (
                            claimed_tid is None
                            and is_complete
                            and set(trusted_actions) == {"pon"}
                        ):
                            pair_ids = [t for t, c in enumerate(state.hand_counts) if c >= 2]
                            if len(pair_ids) == 1:
                                claimed_tid = pair_ids[0]
                                claimed_code = tile_to_code(claimed_tid)
                                claimed_source = "deduced"
                        call_prompt_dict = {
                            "active": True,
                            "has_skip": call_state.has_skip,
                            "offered_actions": trusted_actions,
                            "claimed_tile_code": claimed_code,
                            "claimed_tile_score": claimed_score,
                            "claimed_tile_source": claimed_source,
                            "claimed_tile_norm_box": claimed_norm_box,
                            "buttons": [
                                {
                                    "kind": b.kind,
                                    "label": b.label,
                                    "norm_box": b.norm_box,
                                    "score": b.score,
                                    "source": b.source,
                                }
                                for b in call_state.buttons
                            ],
                        }
                        if is_complete:
                            cd = evaluate_call_decision(
                                state,
                                offered_actions=trusted_actions,
                                claimed_tile=claimed_tid,
                            )
                            combo_codes = [tile_to_code(t) for t in cd.combo_tiles]
                            best_cut_code = tile_to_code(cd.best_discard_after) if cd.best_discard_after is not None else ""
                            best_cut_cn = tile_to_cn(cd.best_discard_after) if cd.best_discard_after is not None else ""
                            kuikae_codes = [tile_to_code(t) for t in cd.kuikae_blocked]
                            call_advice_dict = {
                                "action": cd.action,
                                "label_cn": cd.label_cn,
                                "should_call": cd.should_call,
                                "yaku_hint": cd.yaku_hint,
                                "yaku_confirmed": cd.yaku_confirmed,
                                "reason": cd.reason,
                                "shanten_before": cd.shanten_before,
                                "shanten_after": cd.shanten_after,
                                "ukeire_before": cd.ukeire_before,
                                "ukeire_after": cd.ukeire_after,
                                "combo_codes": combo_codes,
                                "best_discard_code": best_cut_code,
                                "best_discard_cn": best_cut_cn,
                                "compare_summary": cd.compare_summary,
                                "kuikae_blocked_codes": kuikae_codes,
                                "claimed_tile_source": claimed_source,
                                "candidate_options": list(getattr(cd, "candidate_options", None) or []),
                            }
                            hand_mpsz_now = counts_to_mpsz(state.hand_counts)
                            call_sig = (hand_mpsz_now, tuple(trusted_actions), claimed_code, cd.action, best_cut_code)
                            if call_sig != self._last_call_log_sig:
                                self._last_call_log_sig = call_sig
                                self.recorder.record_state_event(
                                    hand_mpsz=hand_mpsz_now,
                                    dora_indicators=state.dora_indicators,
                                    open_melds=state.open_meld_count,
                                    advices=[
                                        {
                                            "tile_cn": cd.label_cn,
                                            "tile_code": f"CALL:{cd.action}",
                                            "reason": cd.reason,
                                        }
                                    ],
                                    waiting_info=wait_dict,
                                    avg_conf=mean_conf,
                                    slot_count=len(slots),
                                    detected_count=len(recognized),
                                    hand_bgr=hand_bgr,
                                )
                        self._last_call_prompt = call_prompt_dict
                        self._last_call_advice = call_advice_dict
                        self._last_call_seen_ts = t_start
                    else:
                        if self._last_call_prompt is not None and (t_start - self._last_call_seen_ts) < 0.35:
                            call_prompt_dict = self._last_call_prompt
                            call_advice_dict = self._last_call_advice
                        else:
                            self._last_call_prompt = None
                            self._last_call_advice = None
                            self._last_call_log_sig = None
                            self._last_claimed_cache = None

                    jpg_bytes = _render_boxed_hand_jpg(
                        hand_bgr,
                        slots,
                        best_code,
                        is_aka_discard=is_aka_discard,
                        is_tsumo=is_tsumo,
                    )

                    # 仅在确实锁定雀魂窗口时自动存档，避免切走窗口回退全屏时录入桌面/任务栏杂图
                    if capture_mode != "fallback":
                        if len(slots) >= 4 and len(recognized) < len(slots):
                            self.recorder.record_unlabeled_slots(slots, hand_bgr=hand_bgr)
                        if is_complete and not is_held and effective_payload is not None:
                            self.recorder.record_state_event(
                                hand_mpsz=shown_mpsz,
                                dora_indicators=state.dora_indicators,
                                open_melds=state.open_meld_count,
                                advices=shown_advices[:3],
                                waiting_info=shown_wait,
                                avg_conf=mean_conf,
                                slot_count=len(slots),
                                detected_count=len(recognized),
                                hand_bgr=hand_bgr,
                                auto_discards={k: list(v) for k, v in self._cached_discard_codes.items()},
                            )

                    rh_px, rw_px = hand_bgr.shape[:2]
                    overlay_slots = [
                        {
                            "index": s.index,
                            "code": s.code or "",
                            "is_aka": bool(s.is_aka),
                            "guess": s.best_guess or "",
                            "score": round(float(s.best_score), 3),
                            "norm_box": [
                                round(s.box[0] / max(1, rw_px), 4),
                                round(s.box[1] / max(1, rh_px), 4),
                                round(s.box[2] / max(1, rw_px), 4),
                                round(s.box[3] / max(1, rh_px), 4),
                            ],
                        }
                        for s in slots
                    ]
                    slot_guesses = [
                        {
                            "index": s.index,
                            "code": s.code or "",
                            "guess": s.best_guess or "",
                            "score": round(float(s.best_score), 3),
                        }
                        for s in slots
                    ]

                    self._prev_hand_thumb = hand_thumb.copy()
                    self._prev_bar_thumb = bar_thumb.copy() if bar_thumb is not None else None
                    self._prev_capture_mode = capture_mode
                    self._prev_win_size = cur_win_size
                    self._prev_is_held = bool(is_held)

                    with self.lock:
                        self.latest_hand_jpg = jpg_bytes
                        self.latest_slots = slots
                        if len(slots) >= 4:
                            self.last_valid_slots = slots
                        self.state_payload["status_label"] = "监控中"
                        self.state_payload["capture_mode"] = capture_mode
                        self.state_payload["window_title"] = matched_title
                        self.state_payload["window_size"] = f"{win['width']}x{win['height']}"
                        self.state_payload["frame_count"] = frame_count
                        self.state_payload["slot_count"] = len(slots)
                        self.state_payload["detected_count"] = len(recognized)
                        self.state_payload["avg_conf"] = round(mean_conf, 4)
                        self.state_payload["hand_mpsz"] = shown_mpsz
                        self.state_payload["is_held"] = is_held
                        self.state_payload["advices"] = shown_advices
                        self.state_payload["waiting_info"] = shown_wait
                        self.state_payload["yaku_directions"] = shown_yaku_dirs
                        self.state_payload["discard_options"] = shown_disc_opts
                        self.state_payload["remaining_stats"] = shown_rem_stats
                        self.state_payload["hand_tiles"] = shown_hand_tiles
                        self.state_payload["message"] = shown_msg
                        if is_complete and not is_held:
                            self._last_complete_state = state
                            self._last_all_advices = cur_all_advices
                        self.state_payload["hand_roi"] = [rx, ry, rw, rh]
                        self.state_payload["auto_dora_codes"] = list(self._cached_dora_codes)
                        self.state_payload["auto_discards"] = {
                            k: list(v) for k, v in self._cached_discard_codes.items()
                        }
                        self.state_payload["auto_melds"] = {
                            k: list(v) for k, v in self._cached_meld_codes.items()
                        }
                        self.state_payload["global_river_count"] = sum(
                            len(v) for v in self._cached_discard_codes.values()
                        )
                        self.state_payload["global_meld_count"] = sum(
                            len(v) for v in self._cached_meld_codes.values()
                        )
                        self.state_payload["global_visible_count"] = sum(state.visible_counts())
                        self.state_payload["self_furiten"] = bool(
                            (wait_dict and wait_dict.get("is_furiten"))
                            or (advices_list and advices_list[0].get("furiten"))
                        )
                        self.state_payload["slot_guesses"] = slot_guesses
                        self.state_payload["slots"] = overlay_slots
                        self.state_payload["call_prompt"] = call_prompt_dict
                        self.state_payload["call_advice"] = call_advice_dict
                        self.state_payload["recorder_summary"] = self.recorder.summary()
                except Exception as exc:
                    with self.lock:
                        self.state_payload["status_label"] = "采集异常"
                        self.state_payload["message"] = str(exc)

                elapsed = time.monotonic() - t_start
                sleep_time = max(0.05, interval - elapsed)
                time.sleep(sleep_time)


runtime = MonitorRuntime()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/state":
            self._send_json(runtime.get_state_snapshot())
        elif parsed.path == "/api/hand.jpg":
            with runtime.lock:
                data = runtime.latest_hand_jpg
            if not data:
                self.send_response(204)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif parsed.path == "/api/window.jpg":
            try:
                data = runtime.get_window_preview_jpg()
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif parsed.path == "/api/grab_slots":
            self._send_json(runtime.grab_current_slots())
        elif parsed.path == "/api/templates":
            self._send_json({"templates": runtime.list_templates()})
        elif parsed.path == "/api/unlabeled":
            self._send_json({"items": runtime.recorder.list_unlabeled()})
        elif parsed.path == "/api/logs/summary":
            self._send_json(runtime.recorder.summary())
        elif parsed.path == "/api/learning_ref":
            self._send_json(get_learning_reference())
        elif parsed.path == "/api/history_logs":
            self._send_json({"items": runtime.recorder.list_recent_logs(limit=40)})
        elif parsed.path == "/api/study_notes":
            self._send_json({"items": runtime.recorder.list_study_notes(limit=60)})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json({"ok": False, "error": "invalid Content-Length"}, status=400)
            return
        if length < 0:
            self._send_json({"ok": False, "error": "invalid Content-Length"}, status=400)
            return
        if length > 16 * 1024 * 1024:
            self._send_json({"ok": False, "error": "payload too large (max 16MB)"}, status=413)
            return
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:
            self._send_json({"ok": False, "error": "invalid JSON body"}, status=400)
            return

        if parsed.path == "/api/save_templates":
            self._send_json(
                runtime.save_labeled_templates(
                    payload.get("items", []),
                    snapshot_id=payload.get("snapshot_id"),
                )
            )
        elif parsed.path == "/api/upload_screenshot":
            self._send_json(runtime.parse_uploaded_screenshot(payload.get("data_url", "")))
        elif parsed.path == "/api/auto_roi":
            try:
                self._send_json(runtime.auto_calibrate_roi())
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
        elif parsed.path == "/api/set_roi":
            self._send_json(runtime.set_hand_roi(payload.get("roi", [])))
        elif parsed.path == "/api/context":
            self._send_json(runtime.set_context(payload))
        elif parsed.path == "/api/delete_template":
            self._send_json(
                runtime.delete_template(
                    str(payload.get("code", "")),
                    str(payload.get("variant", "")),
                )
            )
        elif parsed.path == "/api/compare_discard":
            self._send_json(runtime.compare_discard_api(payload))
        elif parsed.path == "/api/analyze_hand":
            self._send_json(runtime.analyze_custom_hand(payload))
        elif parsed.path == "/api/score_sim":
            self._send_json(runtime.score_simulation_api(payload))
        elif parsed.path == "/api/study_notes":
            entry = runtime.recorder.add_study_note(payload)
            self._send_json({"ok": True, "item": entry})
        elif parsed.path == "/api/study_notes/delete":
            ok = runtime.recorder.delete_study_note(str(payload.get("id", "")))
            self._send_json({"ok": ok})
        else:
            self.send_response(404)
            self.end_headers()


def open_popup_window(url: str) -> None:
    edge_candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for exe in edge_candidates:
        if exe and Path(exe).exists():
            try:
                subprocess.Popen(
                    [exe, "--new-window", f"--app={url}", "--window-size=520,820", "--window-position=30,40"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except Exception:
                pass
    webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description="立直麻将浏览器内透明叠加监控与自动存档")
    parser.add_argument(
        "--popup",
        action="store_true",
        help="额外弹出独立 Edge 管理小窗（默认仅在浏览器画面上直接透明叠加提示）",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="禁用浏览器透明叠加层（仅启动后台服务）",
    )
    args = parser.parse_args()

    threading.Thread(target=runtime.loop, daemon=True).start()
    try:
        server = ReusableHTTPServer((HOST, PORT), Handler)
    except OSError as exc:
        print(f"[ERROR] Port {PORT} is already in use ({exc}). Close old monitor process first.", flush=True)
        return

    url = f"http://{HOST}:{PORT}"
    if getattr(sys, "stdout", None) is not None:
        print(f"Monitor API ready: {url} (overlay={'off' if args.no_overlay else 'on'}, popup={'on' if args.popup else 'off'})", flush=True)

    threading.Thread(target=server.serve_forever, daemon=True).start()
    if args.popup:
        threading.Timer(0.6, open_popup_window, args=(url,)).start()

    try:
        if not args.no_overlay:
            from src.browser_overlay import BrowserBoxOverlay

            keyword = runtime.cfg.get("window_title_keyword", "雀魂,Mahjong Soul,Majsoul")
            overlay = BrowserBoxOverlay(
                get_state_fn=runtime.get_state_snapshot,
                window_keyword=keyword,
            )
            overlay.run_forever()
        else:
            while runtime._running:
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        runtime._running = False
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
