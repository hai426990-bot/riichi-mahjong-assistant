"""对局过程与未识别新牌自动持久化模块（本地只读存档，便于复盘与补录模板）."""

from __future__ import annotations

import base64
from datetime import datetime
import io
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.tile_segmenter import TileSlot, _to_norm_vec


def _read_tail_lines(fpath: Path, max_bytes: int = 512 * 1024) -> List[str]:
    """仅读取文件尾部最多 max_bytes 字节并按行切分，保证长期运行大日志下内存占用 O(1)。"""
    size = fpath.stat().st_size
    with fpath.open("rb") as fh:
        if size > max_bytes:
            fh.seek(size - max_bytes)
            raw = fh.read()
            # 丢弃从字节偏移中间截断的第一行残缺记录
            nl = raw.find(b"\n")
            if nl >= 0:
                raw = raw[nl + 1 :]
        else:
            raw = fh.read()
    return raw.decode("utf-8", errors="replace").splitlines()


def _encode_png_b64(bgr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(bgr[:, :, ::-1]).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class SessionRecorder:
    """
    自动保存对局期间产生的所有内容：
      1. `data/unlabeled_tiles/`：自动去重保存未识别的新牌切片及元数据 (`index.json`)
      2. `data/logs/session_YYYYMMDD.jsonl`：自动追加每次有效手牌、听牌与出牌建议记录
      3. `data/snapshots/`：保存去重后的原始手牌长条快照（受容量上限保护）
    """

    def __init__(
        self,
        data_dir: Path = Path("data"),
        max_unlabeled: int = 200,
        max_snapshots: int = 300,
        dedup_sim: float = 0.88,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.unlabeled_dir = self.data_dir / "unlabeled_tiles"
        self.logs_dir = self.data_dir / "logs"
        self.snapshots_dir = self.data_dir / "snapshots"
        self.index_path = self.unlabeled_dir / "index.json"
        self.study_notes_path = self.data_dir / "study_notes.json"

        self.max_unlabeled = max(1, int(max_unlabeled))
        self.max_snapshots = max(1, int(max_snapshots))
        self.dedup_sim = float(dedup_sim)

        self._lock = threading.Lock()
        self._unlabeled_entries: List[Dict[str, Any]] = []
        self._unlabeled_vecs: List[np.ndarray] = []
        self._last_index_flush: float = 0.0
        self._index_dirty: bool = False
        self._last_event_sig: Any = None
        self._session_log_count: int = 0
        self._snapshot_count: int = 0
        self._load_existing()

    def _today_log_path(self) -> Path:
        return self.logs_dir / f"session_{datetime.now().strftime('%Y%m%d')}.jsonl"

    def _load_existing(self) -> None:
        self.unlabeled_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        if self.index_path.exists():
            try:
                raw = json.loads(self.index_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for item in raw:
                        fname = str(item.get("filename", ""))
                        fpath = self.unlabeled_dir / fname
                        if not fname or not fpath.exists():
                            continue
                        rgb = np.asarray(Image.open(fpath).convert("RGB"))
                        vec = _to_norm_vec(rgb[:, :, ::-1].copy())
                        self._unlabeled_entries.append(item)
                        self._unlabeled_vecs.append(vec)
            except Exception:
                self._unlabeled_entries.clear()
                self._unlabeled_vecs.clear()

        self._snapshot_count = len(list(self.snapshots_dir.glob("*.png")))
        log_path = self._today_log_path()
        if log_path.exists():
            try:
                with log_path.open("r", encoding="utf-8") as fh:
                    self._session_log_count = sum(1 for line in fh if line.strip())
            except Exception:
                self._session_log_count = 0

    def _flush_index(self, force: bool = False) -> None:
        now = time.monotonic()
        if not self._index_dirty:
            return
        if not force and (now - self._last_index_flush) < 5.0:
            return
        self.unlabeled_dir.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps(self._unlabeled_entries, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        self._index_dirty = False
        self._last_index_flush = now

    def _save_snapshot(self, hand_bgr: np.ndarray, tag: str = "hand") -> Optional[str]:
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(self.snapshots_dir.glob("*.png"))
        while len(existing) >= self.max_snapshots:
            oldest = existing.pop(0)
            try:
                oldest.unlink()
            except Exception:
                break
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        fname = f"{tag}_{stamp}.png"
        fpath = self.snapshots_dir / fname
        Image.fromarray(hand_bgr[:, :, ::-1]).save(fpath, format="PNG")
        self._snapshot_count = len(existing) + 1
        return fname

    def record_unlabeled_slots(
        self,
        slots: List[TileSlot],
        hand_bgr: Optional[np.ndarray] = None,
    ) -> int:
        """去重保存未识别的新牌切片。返回本次新入库的唯一切片数量。"""
        if not slots:
            return 0

        new_saved = 0
        now_iso = datetime.now().isoformat(timespec="seconds")

        with self._lock:
            for slot in slots:
                if slot.code is not None or slot.crop_bgr.size == 0:
                    continue
                sh, sw = slot.crop_bgr.shape[:2]
                if sh < 30 or sw < 20:
                    continue
                ratio = sw / float(sh)
                # 过滤摸切动画/重影导致的超宽或拉长残缺切片（雀魂正视立牌宽高比约 0.62~0.66）
                if not (0.52 <= ratio <= 0.80):
                    continue
                # 过滤结算/遮罩变暗画面（正常立牌白底亮度 P90 约 215~235）
                crop_y = (
                    0.299 * slot.crop_bgr[:, :, 2].astype(np.float32)
                    + 0.587 * slot.crop_bgr[:, :, 1].astype(np.float32)
                    + 0.114 * slot.crop_bgr[:, :, 0].astype(np.float32)
                )
                if float(np.percentile(crop_y, 90)) < 165.0:
                    continue
                vec = _to_norm_vec(slot.crop_bgr)
                if float(np.linalg.norm(vec)) < 1e-6:
                    continue

                best_idx = -1
                best_sim = -1.0
                for idx, evec in enumerate(self._unlabeled_vecs):
                    sim = float(np.dot(vec, evec))
                    if sim > best_sim:
                        best_sim = sim
                        best_idx = idx

                if best_idx >= 0 and best_sim >= self.dedup_sim:
                    entry = self._unlabeled_entries[best_idx]
                    entry["seen_count"] = int(entry.get("seen_count", 1)) + 1
                    entry["last_seen"] = now_iso
                    self._index_dirty = True
                    continue

                if len(self._unlabeled_entries) >= self.max_unlabeled:
                    continue

                next_num = len(self._unlabeled_entries) + 1
                fname = f"unlabeled_{next_num:04d}.png"
                while (self.unlabeled_dir / fname).exists():
                    next_num += 1
                    fname = f"unlabeled_{next_num:04d}.png"

                self.unlabeled_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(slot.crop_bgr[:, :, ::-1]).save(
                    self.unlabeled_dir / fname, format="PNG"
                )
                self._unlabeled_entries.append(
                    {
                        "filename": fname,
                        "first_seen": now_iso,
                        "last_seen": now_iso,
                        "seen_count": 1,
                        "best_guess": slot.best_guess or "",
                        "best_score": round(float(slot.best_score), 4),
                    }
                )
                self._unlabeled_vecs.append(vec)
                self._index_dirty = True
                new_saved += 1

            if new_saved > 0 and hand_bgr is not None:
                self._save_snapshot(hand_bgr, tag="unlabeled")

            self._flush_index(force=(new_saved > 0))

        return new_saved

    def record_state_event(
        self,
        hand_mpsz: str,
        dora_indicators: List[int],
        open_melds: int,
        advices: List[Dict[str, Any]],
        waiting_info: Optional[Dict[str, Any]],
        avg_conf: float,
        slot_count: int,
        detected_count: int,
        hand_bgr: Optional[np.ndarray] = None,
        auto_discards: Optional[Dict[str, List[str]]] = None,
    ) -> bool:
        """
        将每次变化的完整有效手牌/听牌/出牌建议追加保存到 JSONL 日志并附带手牌快照。
        返回: 是否新写入了一条记录。
        """
        best_code = advices[0]["tile_code"] if advices else ""
        is_tenpai = bool(waiting_info and waiting_info.get("is_tenpai"))
        sig = (hand_mpsz, tuple(dora_indicators), open_melds, best_code, is_tenpai)

        with self._lock:
            if sig == self._last_event_sig:
                return False
            self._last_event_sig = sig

            snapshot_name = None
            if hand_bgr is not None and hand_bgr.size > 0:
                snapshot_name = self._save_snapshot(hand_bgr, tag="hand")

            rec = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "hand_mpsz": hand_mpsz,
                "dora_indicators": list(dora_indicators),
                "open_melds": int(open_melds),
                "slot_count": int(slot_count),
                "detected_count": int(detected_count),
                "avg_conf": round(float(avg_conf), 4),
                "advices": advices,
                "waiting_info": waiting_info,
                "snapshot": snapshot_name,
            }
            if auto_discards:
                rec["auto_discards"] = {k: list(v) for k, v in auto_discards.items()}
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            log_path = self._today_log_path()
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._session_log_count += 1
            return True

    def list_recent_logs(self, limit: int = 40) -> List[Dict[str, Any]]:
        """读取最近的对局手牌日志（倒序，最新在前），便于同页复盘与纠错练习。"""
        if not self.logs_dir.exists():
            return []
        files = sorted(self.logs_dir.glob("session_*.jsonl"), reverse=True)
        out: List[Dict[str, Any]] = []
        for fpath in files:
            try:
                lines = _read_tail_lines(fpath, max_bytes=512 * 1024)
            except Exception:
                continue
            for raw in reversed(lines):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    item = json.loads(raw)
                except Exception:
                    continue
                # 跳过 CALL: 事件重复项或空手牌，保留最有复盘价值的出牌/听牌记录
                hand = str(item.get("hand_mpsz", "")).strip()
                if not hand:
                    continue
                out.append(item)
                if len(out) >= limit:
                    return out
        return out

    def list_study_notes(self, limit: int = 60) -> List[Dict[str, Any]]:
        with self._lock:
            if not self.study_notes_path.exists():
                return []
            try:
                raw = json.loads(self.study_notes_path.read_text(encoding="utf-8"))
                return list(raw[:limit]) if isinstance(raw, list) else []
            except Exception:
                return []

    def add_study_note(self, note: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            notes: List[Dict[str, Any]] = []
            if self.study_notes_path.exists():
                try:
                    raw = json.loads(self.study_notes_path.read_text(encoding="utf-8"))
                    if isinstance(raw, list):
                        notes = raw
                except Exception:
                    notes = []
            entry = {
                "id": f"n_{int(time.time() * 1000)}",
                "ts": datetime.now().strftime("%m-%d %H:%M"),
                "hand_mpsz": str(note.get("hand_mpsz", "")),
                "ai_cut": str(note.get("ai_cut", "")),
                "user_cut": str(note.get("user_cut", "")),
                "verdict": str(note.get("verdict", "")),
                "mistake_tags": list(note.get("mistake_tags") or [])[:5],
                "summary": str(note.get("summary", ""))[:260],
                "user_note": str(note.get("user_note", ""))[:200],
            }
            notes.insert(0, entry)
            notes = notes[:100]
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.study_notes_path.write_text(
                json.dumps(notes, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            return entry

    def delete_study_note(self, note_id: str) -> bool:
        with self._lock:
            if not self.study_notes_path.exists():
                return False
            try:
                raw = json.loads(self.study_notes_path.read_text(encoding="utf-8"))
                notes = raw if isinstance(raw, list) else []
            except Exception:
                return False
            kept = [n for n in notes if str(n.get("id")) != str(note_id)]
            if len(kept) == len(notes):
                return False
            self.study_notes_path.write_text(
                json.dumps(kept, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            return True

    def list_unlabeled(self, limit: int = 100) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        with self._lock:
            entries = list(self._unlabeled_entries[-limit:])
        for item in entries:
            fname = str(item.get("filename", ""))
            fpath = self.unlabeled_dir / fname
            if not fpath.exists():
                continue
            try:
                rgb = np.asarray(Image.open(fpath).convert("RGB"))
                b64 = _encode_png_b64(rgb[:, :, ::-1])
            except Exception:
                b64 = ""
            row = dict(item)
            row["b64"] = b64
            out.append(row)
        return out

    def remove_unlabeled_file(self, filename: str) -> bool:
        clean = Path(filename).name
        with self._lock:
            kept_entries: List[Dict[str, Any]] = []
            kept_vecs: List[np.ndarray] = []
            removed = False
            for entry, vec in zip(self._unlabeled_entries, self._unlabeled_vecs):
                if entry.get("filename") == clean:
                    removed = True
                    continue
                kept_entries.append(entry)
                kept_vecs.append(vec)
            if removed:
                self._unlabeled_entries = kept_entries
                self._unlabeled_vecs = kept_vecs
                fpath = self.unlabeled_dir / clean
                if fpath.exists():
                    try:
                        fpath.unlink()
                    except Exception:
                        pass
                self._index_dirty = True
                self._flush_index(force=True)
            return removed

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "unlabeled_count": len(self._unlabeled_entries),
                "log_count": self._session_log_count,
                "snapshot_count": self._snapshot_count,
                "log_file": str(self._today_log_path()),
                "unlabeled_dir": str(self.unlabeled_dir),
                "snapshots_dir": str(self.snapshots_dir),
            }
