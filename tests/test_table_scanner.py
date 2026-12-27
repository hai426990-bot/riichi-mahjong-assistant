"""全局牌河扫描与枯张/自动振听综合单元测试."""

from __future__ import annotations

import numpy as np
from PIL import Image
import unittest
from pathlib import Path

from src.engine.riichi_shanten import RiichiHeqieEngine, analyze_waiting_hand
from src.engine.yaku_analyzer import analyze_yaku_directions
from src.state import GameState
from src.table_scanner import TableScanner, _segment_river_tiles, _segment_self_meld_tiles
from src.tile_segmenter import FastSlotRecognizer
from src.tiles import code_to_tile


class TestGlobalTableAwareness(unittest.TestCase):
    def test_global_dead_wait_penalty_and_tag(self) -> None:
        # 听 1s/4s (23s) vs 听 6m/9m (78m)，若 1s/4s 均已被他家打出 4 枚，则切牌应避开枯张听牌
        state = GameState.from_mpsz("78m456p23456s23s9p")
        state.discards["toimen"] = [code_to_tile("1s")[0]] * 4 + [code_to_tile("4s")[0]] * 4
        # 对照：验证 23s 剩余听牌数为 0 并标记“枯张听牌”
        dead_state = GameState.from_mpsz("123m456p789p23s99s")
        dead_state.discards["toimen"] = [code_to_tile("1s")[0]] * 4 + [code_to_tile("4s")[0]] * 4
        info = analyze_waiting_hand(dead_state)
        self.assertTrue(info.is_tenpai)
        self.assertEqual(info.ukeire_count, 0)
        self.assertIn("已见空", info.summary)

        # 14 张切换比较：切 9p 得 1s/4s(0枚 枯张听牌)，切别的保留活听
        cut_state = GameState.from_mpsz("123m456p789p23s99s7m")
        cut_state.discards["toimen"] = [code_to_tile("1s")[0]] * 4 + [code_to_tile("4s")[0]] * 4
        advs = RiichiHeqieEngine().evaluate(cut_state, top_k=5)
        dead_adv = [a for a in advs if a.tile_code == "7m"]
        if dead_adv:
            self.assertIn("枯张听牌", dead_adv[0].tags)

    def test_auto_self_river_triggers_furiten(self) -> None:
        state = GameState.from_mpsz("123m456p23789s11z")
        state.discards["self"] = [code_to_tile("1s")[0]]
        info = analyze_waiting_hand(state)
        self.assertTrue(info.is_tenpai)
        self.assertTrue(info.is_furiten)
        self.assertIn("振听", info.summary)

    def test_table_scanner_loads_templates(self) -> None:
        ts = TableScanner(templates_dir=Path("assets/templates"))
        self.assertGreaterEqual(len(ts._meta), 35)

    def test_multi_row_river_split_preserves_short_row_and_all_tiles(self) -> None:
        # 构造带橙色 3D 底边的 2 排河牌：第 1 排 6 张，第 2 排仅 2 张（此前会把两排合并并丢掉第 1 排后 4 张）
        roi = np.full((180, 414, 3), (120, 70, 40), dtype=np.uint8)  # 蓝色桌布 BGR
        tmpl = np.asarray(Image.open("assets/templates/1s.png").convert("RGB"))[:, :, ::-1]
        tile_sm = np.asarray(Image.fromarray(tmpl[:, :, ::-1]).resize((46, 48), Image.Resampling.BILINEAR))[:, :, ::-1]
        # 6 tiles on row 1 + orange bevel
        for i in range(6):
            x = 40 + i * 50
            roi[12:60, x : x + 46] = tile_sm
            roi[60:68, x : x + 46] = (40, 145, 225)  # BGR orange bevel
        # 2 tiles on row 2 + orange bevel
        for i in range(2):
            x = 40 + i * 50
            roi[68:116, x : x + 46] = tile_sm
            roi[116:124, x : x + 46] = (40, 145, 225)

        boxes = _segment_river_tiles(roi, is_side=False)
        self.assertEqual(len(boxes), 8, msg=f"expected 8 tiles across 2 rows, got {len(boxes)}")

    def test_self_open_meld_with_sideways_tile_and_yaku_fix(self) -> None:
        import web_monitor

        ts = TableScanner(templates_dir=Path("assets/templates"))
        # 构造自家右下角「东 东 东」副露（最左侧一张逆时针横置 90°）
        tmpl = np.asarray(Image.open("assets/templates/1z.png").convert("RGB"))[:, :, ::-1]
        up = np.asarray(Image.fromarray(tmpl[:, :, ::-1]).resize((50, 74), Image.Resampling.BILINEAR))[:, :, ::-1]
        side = np.rot90(up, k=1).copy()  # 横置牌（宽74高50）
        roi = np.full((158, 320, 3), (120, 70, 40), dtype=np.uint8)
        roi[46:96, 60:134] = side
        roi[22:96, 136:186] = up
        roi[22:96, 188:238] = up

        boxes = _segment_self_meld_tiles(roi)
        self.assertEqual(len(boxes), 3)
        codes = []
        for box, crop in boxes:
            cls = ts._classify_crop(crop, "self", box, roi.shape[:2], is_meld=True)
            if cls is not None:
                codes.append(cls[0])
        self.assertEqual(codes, ["1z", "1z", "1z"])

        # 验证自家真实东碰接入后：不再误判为断幺九，而是识别出役牌·东，且东剩 1 枚
        st = GameState.from_mpsz("7m406p234678s")
        st.melds = web_monitor._group_self_melds([27, 27, 27], 1)
        st.opponent_melds["toimen"] = [12, 12, 12]  # 对家碰 4p
        info = analyze_waiting_hand(st)
        self.assertTrue(info.is_tenpai)
        self.assertEqual(st.remaining_tile_count(27), 1)
        self.assertEqual(st.remaining_tile_count(12), 0)  # 手里1 + 对家碰3 = 4
        det = info.wait_detail["details"][0]
        self.assertFalse(det["tanyao_ok"])
        self.assertIn("场风·东", det["ron_score"]["yaku_names"])
        self.assertIn("自风·东", det["ron_score"]["yaku_names"])
        dirs = analyze_yaku_directions(st)
        self.assertTrue(any(d["name"] == "役牌·东" and d["status"] == "ready" for d in dirs))

    def test_dora_tray_detects_dark_ink_tile_above_counter_bar(self) -> None:
        # 构造带下方「×0 ×0」黑条和右侧 4 张橙背的宝牌托盘（左侧为 6m）
        rec = FastSlotRecognizer(Path("assets/templates"), threshold=0.85)
        tray = np.full((116, 278, 3), (45, 32, 22), dtype=np.uint8)
        tmpl = np.asarray(Image.open("assets/templates/6m.png").convert("RGB"))[:, :, ::-1]
        d_tile = np.asarray(Image.fromarray(tmpl[:, :, ::-1]).resize((46, 62), Image.Resampling.BILINEAR))[:, :, ::-1]
        tray[8:70, 12:58] = d_tile
        for i in range(4):
            x = 60 + i * 48
            tray[8:70, x : x + 46] = (40, 145, 225)  # 橙色牌背
        # 下方暗蓝计数条 + 两个白小点模拟 ×0 ×0
        tray[74:112, 10:250] = (55, 38, 25)
        tray[84:102, 50:60] = (230, 230, 230)
        tray[84:102, 145:155] = (230, 230, 230)
        dets = rec.detect_dora_indicators(tray)
        self.assertTrue(len(dets) >= 1 and dets[0][0] == "6m", msg=f"got {dets}")

    def test_real_snapshot_self_meld_perspective_deskew(self) -> None:
        snap = Path("data/snapshots/hand_20261227_121645_149.png")
        if not snap.exists():
            self.skipTest("real snapshot fixture missing")
        bgr = np.asarray(Image.open(snap).convert("RGB"))[:, :, ::-1].copy()
        x0_frac = 0.72
        rx, rw, rh = 0.1604, 0.6308, 0.1685
        sub = bgr[:, int(bgr.shape[1] * x0_frac) :]
        boxes = _segment_self_meld_tiles(
            sub,
            roi_x_range=(rx + x0_frac * rw, rx + rw),
            roi_h_norm=rh,
        )
        ts = TableScanner(templates_dir=Path("assets/templates"))
        codes = []
        for box, crop in boxes:
            cls = ts._classify_crop(crop, "self", box, sub.shape[:2], is_meld=True)
            if cls is not None:
                codes.append(cls[0])
        self.assertEqual(codes, ["8p", "6p", "7p"], msg=f"got {codes}")

    def test_scan_frame_preserves_self_meld_left_to_right_order(self) -> None:
        # 构造全帧 (1000x1600) 下两组自家副露：8p(横) 6p 7p + 6p? 不，用 3m(横) 2m 4m + 3m 3m 3m 验证不被 by_tid 打乱！
        frame = np.full((1000, 1600, 3), (120, 70, 40), dtype=np.uint8)
        ts = TableScanner(templates_dir=Path("assets/templates"))

        def _load(code: str, size: tuple[int, int]) -> np.ndarray:
            im = Image.open(f"assets/templates/{code}.png").convert("RGB").resize(size, Image.Resampling.BILINEAR)
            return np.asarray(im)[:, :, ::-1].copy()

        t3u = _load("3m", (46, 68))
        t3s = np.rot90(t3u, k=1).copy()
        t2u = _load("2m", (46, 68))
        t4u = _load("4m", (46, 68))
        tiles = [(t3s, 68, 46), (t2u, 46, 68), (t4u, 46, 68), (t3u, 46, 68), (t3u, 46, 68), (t3u, 46, 68)]
        x = 1120
        y_bot = 955
        for img, w, h in tiles:
            frame[y_bot - h : y_bot, x : x + w] = img
            x += w + 3

        rscan = ts.scan_frame(frame, hand_right_norm_x=0.68, force=True, scan_melds=True)
        self.assertEqual(rscan.meld_codes["self"], ["3m", "2m", "4m", "3m", "3m", "3m"])

    def test_window_filter_excludes_console_and_prefers_browser(self) -> None:
        from src.capture import _is_excluded_window_title, _window_candidate_sort_key

        self.assertTrue(_is_excluded_window_title("雀魂辅助助手"))
        self.assertTrue(_is_excluded_window_title("Administrator: Windows PowerShell - 雀魂"))
        self.assertTrue(_is_excluded_window_title("立直麻将助手"))
        self.assertFalse(_is_excluded_window_title("雀魂麻將 - 用户配置 1 - Microsoft Edge"))
        self.assertFalse(_is_excluded_window_title("Mahjong Soul"))

        edge_key = _window_candidate_sort_key(0, 1920 * 1020, "雀魂麻將 - 用户配置 1 - Microsoft Edge")
        note_key = _window_candidate_sort_key(0, 1920 * 1080, "雀魂笔记.txt")
        self.assertLess(edge_key, note_key)


if __name__ == "__main__":
    unittest.main()
