"""长期运行内存稳定性、有界缓存与关键路径性能单元测试."""

from __future__ import annotations

import gc
import io
import json
from pathlib import Path
import tempfile
import time
import tracemalloc
import unittest

import numpy as np
from PIL import Image

from src.call_detector import CallPromptDetector
from src.engine.riichi_shanten import RiichiHeqieEngine, _calc_suit_blocks
from src.engine.yaku_analyzer import analyze_yaku_directions
from src.recorder import SessionRecorder, _read_tail_lines
from src.state import GameState
from src.table_scanner import TableScanner
from src.tile_segmenter import FastSlotRecognizer, TileSlot


class _FakePostHandler:
    """最小化内存 Handler 测试夹具，不开启本地监听端口。"""

    def __init__(self, content_length: str, body: bytes = b"{}") -> None:
        import web_monitor

        self.headers = {"Content-Length": content_length}
        self.path = "/api/context"
        self.rfile = io.BytesIO(body)
        self.status = 0
        self.resp: dict = {}

        def _capture_json(obj, status=200):
            self.status = status
            self.resp = obj

        self._send_json = _capture_json
        self._do_post = web_monitor.Handler.do_POST.__get__(self, web_monitor.Handler)

    def run(self) -> None:
        self._do_post()


class TestStabilityAndPerformance(unittest.TestCase):
    def test_caches_stay_strictly_bounded_under_repeated_calls(self) -> None:
        rec = FastSlotRecognizer(Path("assets/templates"), threshold=0.85)
        ts = TableScanner(Path("assets/templates"))
        cd = CallPromptDetector(buttons_dir=Path("assets/buttons"))
        eng = RiichiHeqieEngine()

        # 构造一张合成手牌区（避免依赖 data/ 私有快照）
        tmpl = np.asarray(Image.open("assets/templates/1m.png").convert("RGB"))[:, :, ::-1].copy()
        tile_sm = np.asarray(
            Image.fromarray(tmpl[:, :, ::-1]).resize((54, 78), Image.Resampling.BILINEAR)
        )[:, :, ::-1].copy()
        hand_strip = np.full((120, 920, 3), (120, 70, 40), dtype=np.uint8)
        for i in range(14):
            x = 20 + i * 58
            hand_strip[20:98, x : x + 54] = tile_sm

        full_frame = np.full((720, 1280, 3), (120, 70, 40), dtype=np.uint8)
        sample_hands = [
            "123m456p789s234m55z",
            "223456m23678p678s",
            "112m67p12449s677z",
            "345m234678p45688s",
        ]

        # 预热
        for i in range(10):
            rec.recognize_slots(hand_strip)
            ts.scan_frame(full_frame, force=(i % 2 == 0))
            cd.detect_buttons_in_frame(full_frame)
            st = GameState.from_mpsz(sample_hands[i % len(sample_hands)])
            eng.evaluate(st, top_k=5)
            analyze_yaku_directions(st)

        gc.collect()
        tracemalloc.start()
        snap_start = tracemalloc.take_snapshot()

        t0 = time.monotonic()
        iters = 80
        for i in range(iters):
            # 交替改动像素模拟连续对局帧变化
            hand_strip[0, 0, 0] = i % 255
            full_frame[0, 0, 0] = (i * 3) % 255
            rec.recognize_slots(hand_strip)
            ts.scan_frame(full_frame, force=False)
            cd.detect_buttons_in_frame(full_frame)
            st = GameState.from_mpsz(sample_hands[i % len(sample_hands)])
            eng.evaluate(st, top_k=5)
            analyze_yaku_directions(st)
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        gc.collect()
        snap_end = tracemalloc.take_snapshot()
        tracemalloc.stop()

        # 1. 有界缓存检查
        self.assertLessEqual(len(rec._slot_cache), 14)
        self.assertLessEqual(len(ts._seat_cache), 4)
        self.assertLessEqual(len(ts._meld_cache), 4)
        self.assertLessEqual(len(cd._saved_unlabeled_vecs), 40)
        self.assertEqual(_calc_suit_blocks.cache_info().maxsize, 65536)

        # 2. 内存净增长检查（稳态循环后不得持续泄漏 > 1.5 MB）
        stats = snap_end.compare_to(snap_start, "lineno")
        net_growth_bytes = sum(max(0, s.size_diff) for s in stats)
        self.assertLess(
            net_growth_bytes,
            1536 * 1024,
            msg=f"unexpected memory growth: {net_growth_bytes / 1024:.1f} KiB",
        )

        # 3. 性能基线检查（含 tracemalloc 开销，仍远低于优化前的 688 ms/iter）
        avg_ms = elapsed_ms / iters
        self.assertLess(avg_ms, 500.0, msg=f"loop too slow: {avg_ms:.2f} ms/iter")

    def test_recorder_caps_and_tail_read_on_large_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rec = SessionRecorder(
                data_dir=tmp_path,
                max_unlabeled=5,
                max_snapshots=3,
            )
            # 写入 > 1.5 MB 的 JSONL 日志验证 list_recent_logs 仅读尾部
            log_path = rec.logs_dir / "session_20261227.jsonl"
            pad = "x" * 900
            lines = []
            for idx in range(1800):
                lines.append(
                    json.dumps(
                        {"ts": f"2026-12-27T12:00:00", "hand_mpsz": f"123m456p789s11z", "idx": idx, "pad": pad},
                        ensure_ascii=False,
                    )
                )
            log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            self.assertGreater(log_path.stat().st_size, 1_500_000)

            tail_lines = _read_tail_lines(log_path, max_bytes=512 * 1024)
            self.assertLess(len(tail_lines), 1000)
            recent = rec.list_recent_logs(limit=20)
            self.assertEqual(len(recent), 20)
            self.assertEqual(recent[0]["idx"], 1799)

            # 快照数量受 max_snapshots=3 严格限制
            dummy_hand = np.full((60, 180, 3), 210, dtype=np.uint8)
            for i in range(6):
                rec.record_state_event(
                    hand_mpsz=f"123m456p789s112{i%5}z",
                    dora_indicators=[i % 3],
                    open_melds=0,
                    advices=[{"tile_code": "1z", "tile_cn": "东"}],
                    waiting_info=None,
                    avg_conf=0.95,
                    slot_count=14,
                    detected_count=14,
                    hand_bgr=dummy_hand,
                )
            self.assertLessEqual(len(list(rec.snapshots_dir.glob("*.png"))), 3)

            # 未识别切片数受 max_unlabeled=5 严格限制
            slots = []
            for i in range(8):
                crop = np.full((60, 40, 3), 220, dtype=np.uint8)
                crop[5:55, (i * 3) % 25 : (i * 3) % 25 + 10] = 30
                slots.append(
                    TileSlot(
                        index=i,
                        box=(0, 0, 40, 60),
                        crop_bgr=crop,
                        code=None,
                        tile_id=None,
                        is_aka=False,
                        score=0.0,
                        best_guess="1m",
                        best_score=0.5,
                    )
                )
            rec.record_unlabeled_slots(slots)
            self.assertLessEqual(len(rec._unlabeled_entries), 5)

    def test_post_payload_size_guard(self) -> None:
        h_big = _FakePostHandler(str(20 * 1024 * 1024))
        h_big.run()
        self.assertEqual(h_big.status, 413)

        h_bad = _FakePostHandler("not-a-number")
        h_bad.run()
        self.assertEqual(h_bad.status, 400)

        h_neg = _FakePostHandler("-5")
        h_neg.run()
        self.assertEqual(h_neg.status, 400)

        h_json = _FakePostHandler("5", b"{bad!")
        h_json.run()
        self.assertEqual(h_json.status, 400)

    def test_engine_evaluate_latency(self) -> None:
        eng = RiichiHeqieEngine()
        st = GameState.from_mpsz("223456m23678p678s", dora_str="5z")
        eng.evaluate(st, top_k=14)  # warmup
        t0 = time.monotonic()
        for _ in range(30):
            eng.evaluate(st, top_k=14)
        avg_ms = (time.monotonic() - t0) * 1000.0 / 30.0
        # 兼容共享 CI 虚拟机抖动，同时严防回退至优化前的 346 ms
        self.assertLess(avg_ms, 150.0, msg=f"engine eval too slow: {avg_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
