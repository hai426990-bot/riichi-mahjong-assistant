"""吃/碰/杠/立直/荣和/跳过决策引擎与动作栏检测单元测试."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.call_detector import CallPromptDetector
from src.engine.riichi_shanten import evaluate_call_decision
from src.state import GameState, Meld
from src.tiles import code_to_tile, parse_mpsz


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

    def test_real_log_70_pon_2p_no_yaku_skipped(self) -> None:
        # 真实日志 line 70/72: 6m2289p123456s11z, open=0, 碰 2p 听 7p 但无役 -> 必须跳过
        state = GameState.from_mpsz("6m2289p123456s11z")
        tid_2p, _ = code_to_tile("2p")
        dec = evaluate_call_decision(state, offered_actions=["pon"], claimed_tile=tid_2p)
        self.assertFalse(dec.should_call)
        self.assertEqual(dec.action, "skip")
        self.assertTrue("无役" in dec.reason or "破门清" in dec.reason, dec.reason)

    def test_dora_is_not_yaku_cannot_call_into_no_yaku_tenpai(self) -> None:
        # 门清 1 向听含 2 枚以上宝牌但无真实役种，碰 2p 进 0 向听仍必须跳过
        state = GameState.from_mpsz("6m2289p123456s11z", dora_str="1s3s")
        tid_2p, _ = code_to_tile("2p")
        dec = evaluate_call_decision(state, offered_actions=["pon"], claimed_tile=tid_2p)
        self.assertFalse(dec.should_call)
        self.assertEqual(dec.action, "skip")

    def test_real_log_79_rescue_yakuhai_pon(self) -> None:
        # 真实日志 line 79: 89p123456s11z + 已碰 222p, 碰 1z(东/役牌) 摆脱无役听牌 -> 必须推荐碰
        counts, _ = parse_mpsz("89p123456s11z")
        state = GameState(
            hand_counts=counts,
            melds=[Meld(kind="pon", tiles=[code_to_tile("2p")[0]] * 3)],
            round_wind=27,
            seat_wind=27,
        )
        tid_1z, _ = code_to_tile("1z")
        dec = evaluate_call_decision(state, offered_actions=["pon"], claimed_tile=tid_1z)
        self.assertTrue(dec.should_call)
        self.assertEqual(dec.action, "pon")

    def test_open_hand_must_not_destroy_tanyao(self) -> None:
        # 真实日志 line 143/149: 5m23488p2367s + 已碰 222m
        counts, _ = parse_mpsz("5m23488p2367s")
        tid_2m, _ = code_to_tile("2m")
        tid_1s, _ = code_to_tile("1s")
        tid_4s, _ = code_to_tile("4s")

        st_full = GameState(hand_counts=counts, melds=[Meld(kind="pon", tiles=[tid_2m] * 3)])
        dec_1s = evaluate_call_decision(st_full, offered_actions=["chi"], claimed_tile=tid_1s)
        self.assertFalse(dec_1s.should_call)
        self.assertEqual(dec_1s.action, "skip")

        dec_4s = evaluate_call_decision(st_full, offered_actions=["chi"], claimed_tile=tid_4s)
        self.assertTrue(dec_4s.should_call)
        self.assertEqual(dec_4s.action, "chi")

        # 副露牌面未识别齐（空 tiles 占位）时，吃 1s 仍必须跳过
        st_inc = GameState(hand_counts=counts, melds=[Meld(kind="pon", tiles=[])])
        dec_1s_inc = evaluate_call_decision(st_inc, offered_actions=["chi"], claimed_tile=tid_1s)
        self.assertFalse(dec_1s_inc.should_call)
        self.assertEqual(dec_1s_inc.action, "skip")

    def test_existing_terminal_meld_blocks_false_tanyao_on_second_call(self) -> None:
        # 立牌全中张但已有 123m 副露，吃 4p 绝不能误判为断幺九
        counts, _ = parse_mpsz("234m23p567s23s")
        tid_1m, _ = code_to_tile("1m")
        tid_2m, _ = code_to_tile("2m")
        tid_3m, _ = code_to_tile("3m")
        state = GameState(
            hand_counts=counts,
            melds=[Meld(kind="chi", tiles=[tid_1m, tid_2m, tid_3m])],
        )
        tid_4p, _ = code_to_tile("4p")
        dec = evaluate_call_decision(state, offered_actions=["chi"], claimed_tile=tid_4p)
        self.assertFalse(dec.should_call)
        self.assertEqual(dec.action, "skip")
        self.assertNotIn("断幺九", dec.yaku_hint)

    def test_post_call_cut_preserves_tanyao(self) -> None:
        # 22m6789p2345s + [333m] 碰 2m 后，切 9p 保断幺(听 2s/5s)，切 6p 破断幺 -> 必切 9p
        counts, _ = parse_mpsz("22m6789p2345s")
        tid_3m, _ = code_to_tile("3m")
        tid_2m, _ = code_to_tile("2m")
        tid_9p, _ = code_to_tile("9p")
        state = GameState(
            hand_counts=counts,
            melds=[Meld(kind="pon", tiles=[tid_3m] * 3)],
        )
        dec = evaluate_call_decision(state, offered_actions=["pon"], claimed_tile=tid_2m)
        self.assertTrue(dec.should_call)
        self.assertEqual(dec.action, "pon")
        self.assertEqual(dec.best_discard_after, tid_9p)

    def test_katagari_with_dead_yaku_wait_skipped(self) -> None:
        # 副露断幺吃 4s 后听 1p(4)/4p(0)（4p 全部见空），唯一有役待牌已枯 -> 必须跳过
        counts, _ = parse_mpsz("22m23p567s23s8m")
        tid_5m, _ = code_to_tile("5m")
        tid_4p, _ = code_to_tile("4p")
        tid_4s, _ = code_to_tile("4s")
        state = GameState(
            hand_counts=counts,
            melds=[Meld(kind="pon", tiles=[tid_5m] * 3)],
            discards={
                "self": [],
                "shimocha": [tid_4p, tid_4p],
                "toimen": [tid_4p, tid_4p],
                "kamicha": [],
            },
        )
        dec = evaluate_call_decision(state, offered_actions=["chi"], claimed_tile=tid_4s)
        self.assertFalse(dec.should_call)
        self.assertEqual(dec.action, "skip")

    def test_real_log_399_skip_cheap_2_to_1_tanyao_chi(self) -> None:
        # 真实日志 L399: 356m56p34567789s (0 宝牌, 2向听) 吃 4m 破门清仅断幺 -> 应跳过保门清
        state = GameState.from_mpsz("356m56p34567789s", dora_str="2p")
        tid_4m, _ = code_to_tile("4m")
        dec = evaluate_call_decision(state, offered_actions=["chi"], claimed_tile=tid_4m)
        self.assertFalse(dec.should_call)
        self.assertEqual(dec.action, "skip")
        self.assertIn("门清", dec.reason)

    def test_real_log_286_skip_1dora_2_to_1_unlocated_chi(self) -> None:
        # 真实日志 L286: 3458m445568p566s (仅 1 宝牌 5m) 未锁来牌吃 -> 应跳过保门清
        state = GameState.from_mpsz("3458m445568p566s", dora_str="4m")
        dec = evaluate_call_decision(state, offered_actions=["chi"], claimed_tile=None)
        self.assertFalse(dec.should_call)
        self.assertEqual(dec.action, "skip")

    def test_high_value_2dora_tanyao_2_to_1_still_calls(self) -> None:
        # 高打点断幺 (2 枚宝牌且断幺有效进张宽) 2→1 向听 -> 仍允许推荐吃
        state = GameState.from_mpsz("356m56p34567789s", dora_str="4m")
        tid_4m, _ = code_to_tile("4m")
        # 指示牌 4m -> 5m 为宝牌；再加一张 5p 作为宝牌 (指示 4p) 确保 2 枚宝牌
        state.dora_indicators.append(code_to_tile("4p")[0])
        dec = evaluate_call_decision(state, offered_actions=["chi"], claimed_tile=tid_4m)
        self.assertTrue(dec.should_call)
        self.assertEqual(dec.action, "chi")

    def test_real_log_260_post_call_cut_keeps_dora(self) -> None:
        # 真实日志 L260: 24668m55678p567s (dora=6m×2) 吃 7m(6m+8m) 后必切 2m 保宝牌，不切 6m
        state = GameState.from_mpsz("24668m55678p567s", dora_str="5m")
        tid_7m, _ = code_to_tile("7m")
        tid_2m, _ = code_to_tile("2m")
        dec = evaluate_call_decision(state, offered_actions=["chi"], claimed_tile=tid_7m)
        self.assertTrue(dec.should_call)
        self.assertEqual(dec.action, "chi")
        self.assertEqual(dec.best_discard_after, tid_2m)


if __name__ == "__main__":
    unittest.main()
