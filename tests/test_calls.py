"""吃/碰/杠/立直/荣和/跳过决策引擎与动作栏检测单元测试."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.call_detector import CallPromptDetector
from src.engine.riichi_shanten import evaluate_call_decision
from src.state import GameState
from src.tiles import code_to_tile


class TestCallDecisions(unittest.TestCase):
    def test_pon_no_yaku_recommends_skip(self) -> None:
        # 真实牌局：3447m556p124459s，门清 3 向听，碰 5p 不进向听且无役 -> 建议跳过
        state = GameState.from_mpsz("3447m556p124459s")
        tid_5p, _ = code_to_tile("5p")
        dec = evaluate_call_decision(state, offered_actions=["pon"], claimed_tile=tid_5p)
        self.assertFalse(dec.should_call)
        self.assertEqual(dec.action, "skip")

        # 推进向听但破门清无明显役种 -> 明确提示“破门清”并建议跳过
        state_break = GameState.from_mpsz("123m19p47s23s66s11z")
        state_break.round_wind = 28  # 南场
        state_break.seat_wind = 29   # 西家 -> 1z(东)为客风无役
        tid_1z, _ = code_to_tile("1z")
        dec_break = evaluate_call_decision(state_break, offered_actions=["pon"], claimed_tile=tid_1z)
        self.assertFalse(dec_break.should_call)
        self.assertEqual(dec_break.action, "skip")
        self.assertIn("破门清", dec_break.reason)

    def test_pon_yakuhai_recommends_pon(self) -> None:
        # 碰白板 (5z) 确定有役且 1→0 向听听 1s/4s -> 推荐碰
        state = GameState.from_mpsz("123m456p11p237s55z")
        tid_5z, _ = code_to_tile("5z")
        dec = evaluate_call_decision(state, offered_actions=["pon"], claimed_tile=tid_5z)
        self.assertTrue(dec.should_call)
        self.assertEqual(dec.action, "pon")
        self.assertIn("役牌", dec.yaku_hint)
        self.assertEqual(dec.shanten_after, 0)

    def test_chi_tanyao_recommends_chi(self) -> None:
        # 全断幺 13 张手牌吃 4p (配 23p) 1→0 向听 -> 推荐吃
        state = GameState.from_mpsz("234m23p567s23s678p")
        tid_4p, _ = code_to_tile("4p")
        dec = evaluate_call_decision(state, offered_actions=["chi"], claimed_tile=tid_4p)
        self.assertTrue(dec.should_call)
        self.assertEqual(dec.action, "chi")
        self.assertIn("断幺九", dec.yaku_hint)
        self.assertEqual(dec.shanten_after, 0)

    def test_riichi_clean_vs_furiten(self) -> None:
        # 干净听牌 -> 推荐立直
        state = GameState.from_mpsz("123m456p23789s11z")
        dec_ok = evaluate_call_decision(state, offered_actions=["riichi"])
        self.assertTrue(dec_ok.should_call)
        self.assertEqual(dec_ok.action, "riichi")

        # 振听听牌 -> 建议跳过
        state_ft = GameState.from_mpsz("123m456p23789s11z")
        state_ft.discards["self"] = [18]  # 曾经打过 1s
        dec_ft = evaluate_call_decision(state_ft, offered_actions=["riichi"])
        self.assertFalse(dec_ft.should_call)
        self.assertEqual(dec_ft.action, "skip")
        self.assertEqual(dec_ft.yaku_hint, "振听")

    def test_ron_and_tsumo_priority(self) -> None:
        state = GameState.from_mpsz("123m456p23789s11z")
        dec_ron = evaluate_call_decision(state, offered_actions=["pon", "ron"])
        self.assertEqual(dec_ron.action, "ron")
        self.assertTrue(dec_ron.should_call)

        dec_tsumo = evaluate_call_decision(state, offered_actions=["tsumo", "kan"])
        self.assertEqual(dec_tsumo.action, "tsumo")
        self.assertTrue(dec_tsumo.should_call)

    def test_kan_caution(self) -> None:
        state = GameState.from_mpsz("123m456p23789s11z")
        dec_kan = evaluate_call_decision(state, offered_actions=["kan"])
        self.assertFalse(dec_kan.should_call)
        self.assertEqual(dec_kan.action, "skip")
        self.assertIn("宝牌", dec_kan.reason)

    def test_potential_yaku_does_not_break_menzen_early(self) -> None:
        # 仅持役牌对子(中)并非确定役，2->1 向听时不应盲目碰 1m 破门清
        state = GameState.from_mpsz("11m135p236s79s1z77z")
        tid_1m, _ = code_to_tile("1m")
        dec = evaluate_call_decision(state, offered_actions=["pon"], claimed_tile=tid_1m)
        self.assertFalse(dec.should_call)
        self.assertEqual(dec.action, "skip")
        self.assertFalse(dec.yaku_confirmed)
        self.assertIn("仅役牌对子倾向", dec.reason)

    def test_chi_kuikae_forbidden_and_combo_populated(self) -> None:
        # 断幺手牌吃 4m (配 5m+6m)，禁切食替牌 4m/7m（即使手里有 7m）
        state = GameState.from_mpsz("4567m234p567s334s")
        tid_4m, _ = code_to_tile("4m")
        tid_7m, _ = code_to_tile("7m")
        dec = evaluate_call_decision(state, offered_actions=["chi"], claimed_tile=tid_4m)
        self.assertIn(tid_4m, dec.kuikae_blocked)
        self.assertIn(tid_7m, dec.kuikae_blocked)
        self.assertNotIn(dec.best_discard_after, dec.kuikae_blocked)
        self.assertEqual(len(dec.combo_tiles), 2)
        self.assertIn("跳过", dec.compare_summary)

    def test_real_button_templates_loaded(self) -> None:
        det = CallPromptDetector(buttons_dir=Path("assets/buttons"))
        self.assertIn("pon", det.templates)
        self.assertIn("chi", det.templates)
        self.assertIn("skip", det.templates)

    def test_unlocated_call_evaluates_all_candidates_for_chi_and_pon(self) -> None:
        # 真实对局 11:49:52 手牌：33366778m56p678s，碰未锁来牌时必须逐一推演 3m/6m/7m 而不是空洞提示跳过
        st_pon = GameState.from_mpsz("33366778m56p678s")
        dec_pon = evaluate_call_decision(st_pon, offered_actions=["pon"], claimed_tile=None)
        self.assertTrue(len(dec_pon.candidate_options) >= 2)
        c_codes = {c["claimed_code"] for c in dec_pon.candidate_options}
        self.assertTrue({"3m", "6m", "7m"}.issubset(c_codes))
        self.assertIn("未锁", dec_pon.reason)

        # 真实对局 11:40:14 手牌：7m456p234678s + 已碰东东东，吃未锁来牌时仍给出完整候选
        from src.state import Meld
        st_chi = GameState.from_mpsz("7m456p234678s")
        st_chi.melds = [Meld(kind="pon", tiles=[27, 27, 27])]
        dec_chi = evaluate_call_decision(st_chi, offered_actions=["chi"], claimed_tile=None)
        self.assertTrue(len(dec_chi.candidate_options) >= 1)
        self.assertTrue(all(c["action"] == "chi" for c in dec_chi.candidate_options))

    def test_chi_template_and_ribbon_distinguished_from_pon(self) -> None:
        import numpy as np
        from PIL import Image

        det = CallPromptDetector(buttons_dir=Path("assets/buttons"))
        chi_rgb = np.asarray(Image.open("assets/buttons/chi.png").convert("RGB"))
        skip_rgb = np.asarray(Image.open("assets/buttons/skip.png").convert("RGB"))
        bar = np.full((140, 620, 3), (38, 62, 118), dtype=np.uint8)
        bar[36 : 36 + chi_rgb.shape[0], 60 : 60 + chi_rgb.shape[1]] = chi_rgb
        bar[24 : 24 + skip_rgb.shape[0], 360 : 360 + skip_rgb.shape[1]] = skip_rgb
        res = det.detect_buttons_in_bar(bar[:, :, ::-1].copy(), origin_xy=(0, 0), full_size_wh=(1920, 1020))
        self.assertTrue(res.active)
        kinds = {b.kind for b in res.buttons}
        self.assertIn("chi", kinds)
        self.assertIn("skip", kinds)
        self.assertNotIn("pon", kinds)


if __name__ == "__main__":
    unittest.main()
