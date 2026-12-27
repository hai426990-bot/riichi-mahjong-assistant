"""立直麻将向听数与何切引擎单元测试."""

import unittest

from src.engine.riichi_shanten import (
    RiichiHeqieEngine,
    analyze_waiting_hand,
    calc_shanten,
    calc_shanten_chiitoitsu,
    calc_shanten_kokushi,
    calc_ukeire,
)
from src.state import GameState
from src.tiles import parse_mpsz, tile_to_code


class TestRiichiShanten(unittest.TestCase):
    def test_agari_standard(self) -> None:
        counts, _ = parse_mpsz("123m456p789s11122z")
        self.assertEqual(calc_shanten(counts), -1)

    def test_tsumo_advice_flag(self) -> None:
        state = GameState.from_mpsz("123m456p789s11122z")
        engine = RiichiHeqieEngine()
        top = engine.evaluate(state, top_k=3)[0]
        self.assertTrue(top.is_tsumo)
        self.assertEqual(top.tile_code, "TSUMO")
        self.assertEqual(top.tile_cn, "自摸和牌")
        self.assertEqual(top.shanten_after, -1)
        self.assertIn("自摸和牌", top.tags)

    def test_tenpai_ryanmen(self) -> None:
        counts, _ = parse_mpsz("123m456p23s789s11z")
        shanten, ukeire_cnt, ukeire_tiles = calc_ukeire(counts, counts)
        self.assertEqual(shanten, 0)
        # 听 1s / 4s 共 8 枚
        self.assertEqual([tile_to_code(t) for t in ukeire_tiles], ["1s", "4s"])
        self.assertEqual(ukeire_cnt, 8)

    def test_chiitoitsu_tenpai(self) -> None:
        counts, _ = parse_mpsz("11m33m55p77p22s99s1z")
        self.assertEqual(calc_shanten_chiitoitsu(counts), 0)
        self.assertEqual(calc_shanten(counts), 0)

    def test_kokushi_tenpai(self) -> None:
        counts, _ = parse_mpsz("19m19p19s1234567z")
        self.assertEqual(calc_shanten_kokushi(counts), 0)
        self.assertEqual(calc_shanten(counts), 0)

    def test_open_melds_shanten(self) -> None:
        # 1 组副露后手里 10 张听牌 (123m 456p 23s 11z)
        counts, _ = parse_mpsz("123m456p23s11z")
        self.assertEqual(calc_shanten(counts, open_melds=1), 0)

    def test_heqie_and_visible_subtraction(self) -> None:
        # 14 张手牌：123m 456p 23s 789s 11z + 孤张 9m -> 最优切 9m 听 1s/4s (8枚)
        state = GameState.from_mpsz("1239m456p23789s11z")
        engine = RiichiHeqieEngine()
        top = engine.evaluate(state, top_k=3)[0]
        self.assertEqual(top.tile_code, "9m")
        self.assertEqual(top.shanten_after, 0)
        self.assertEqual(top.ukeire_count, 8)

        # 若牌河里已经打出 3 张 1s，则进张数应从 8 枚降为 5 枚
        state_reduced = GameState.from_mpsz("1239m456p23789s11z", visible_str="111s")
        top_reduced = engine.evaluate(state_reduced, top_k=3)[0]
        self.assertEqual(top_reduced.tile_code, "9m")
        self.assertEqual(top_reduced.ukeire_count, 5)

    def test_dora_retention_preference(self) -> None:
        # 宝牌指示牌为 8m -> 9m 是宝牌；同样是孤张 9m 与 9p，应优先切非宝牌 9p
        state = GameState.from_mpsz("1239m4569p789s112z", dora_str="8m")
        engine = RiichiHeqieEngine()
        advices = engine.evaluate(state, top_k=3)
        self.assertNotEqual(advices[0].tile_code, "9m")

    def test_red_dora_retention(self) -> None:
        # 手里孤立赤五筒 0p 与普通孤张 9s -> 应优先保留赤五筒 0p 而切 9s
        state = GameState.from_mpsz("123m0p4569s789s112z")
        engine = RiichiHeqieEngine()
        advices = engine.evaluate(state, top_k=5)
        self.assertNotEqual(advices[0].tile_code, "5p")
        p5_adv = next(a for a in advices if a.tile_code == "5p")
        self.assertTrue(p5_adv.is_aka_discard)
        self.assertIn("切赤宝牌", p5_adv.tags)

        # 同时有赤五筒和普通五筒时，切 5p 会标记“留赤五”
        state_pair = GameState.from_mpsz("123m05p456s789s112z")
        advs_pair = engine.evaluate(state_pair, top_k=14)
        p5_keep = next(a for a in advs_pair if a.tile_code == "5p")
        self.assertFalse(p5_keep.is_aka_discard)
        self.assertIn("留赤五", p5_keep.tags)

    def test_isolated_tile_tie_breaking(self) -> None:
        # 123m 456p 789s 11z 加上孤张客风 3z(西) 与 孤张幺九 9m 与 孤张中张 4m
        # 在同向听同进张时应优先切客风 3z > 9m > 4m
        state = GameState.from_mpsz("12349m456p789s113z")
        engine = RiichiHeqieEngine()
        advices = engine.evaluate(state, top_k=10)
        by_code = {a.tile_code: a for a in advices}
        self.assertGreater(by_code["3z"].score, by_code["9m"].score)
        self.assertGreater(by_code["9m"].score, by_code["4m"].score)

    def test_two_step_ryanmen_over_kanchan(self) -> None:
        # 123m 11p 46p 23s 56s 789s (14张):
        # 同样是 1 向听：若拆 46p 中保留 23s+56s，期望听牌枚数高于保留嵌张 46p
        # 构造一个切 A/B 都是 1 向听、且 1 步进张相同但两步听牌枚数不同的牌型：
        # 123m 456m 13p 78s 11z + 45p(无) -> 对比 11z 雀头 + 13p(嵌张) + 56s(两面) + 79s(嵌张)
        # 123m 456m 11z 24s 56p 78s -> 拆 24s 保留两面 56p/78s vs 拆 56p
        state = GameState.from_mpsz("123m456m13p45p78s11z")
        engine = RiichiHeqieEngine()
        advices = engine.evaluate(state, top_k=6)
        by_code = {a.tile_code: a for a in advices}
        # 切 1p 留 345p? 切 1p 后 3p4p5p 成顺子直接听 6s/9s！这里直接验证 2-step good_wait_score 字段生效
        state2 = GameState.from_mpsz("123m456m11z23p57p56s")
        # Wait: 123m 456m 11z + 23p 57p 56s (14张) -> 切 7p 或切 5p 留两面 vs 切 2p/3p
        adv2 = engine.evaluate(state2, top_k=6)
        # 1向听的候选都应具备非负 good_wait_score
        s1_cands = [a for a in adv2 if a.shanten_after == 1]
        self.assertTrue(len(s1_cands) > 0)
        self.assertTrue(any(a.good_wait_score > 0 for a in s1_cands))
        # 最优应保留两面 23p + 56s，不拆 23p
        self.assertIn(adv2[0].tile_code, ("5p", "7p"))

    def test_furiten_warning_and_penalty(self) -> None:
        state = GameState.from_mpsz("1239m456p23789s11z")
        state.discards["self"] = [18]  # 曾经打过 1s，导致听 1s/4s 振听
        engine = RiichiHeqieEngine()
        adv = engine.evaluate(state, top_k=3)[0]
        self.assertEqual(adv.tile_code, "9m")
        self.assertTrue(adv.furiten)
        self.assertIn("振听", adv.tags)

        # 对比无振听时的分数更高
        state_clean = GameState.from_mpsz("1239m456p23789s11z")
        adv_clean = engine.evaluate(state_clean, top_k=3)[0]
        self.assertGreater(adv_clean.score, adv.score)

    def test_analyze_waiting_hand(self) -> None:
        tenpai_state = GameState.from_mpsz("123m456p23789s11z")
        info = analyze_waiting_hand(tenpai_state)
        self.assertTrue(info.is_tenpai)
        self.assertFalse(info.is_furiten)
        self.assertEqual(info.shanten, 0)
        self.assertEqual(info.ukeire_count, 8)
        self.assertIn("听牌", info.summary)

        # 1 向听
        s1_state = GameState.from_mpsz("123m456p2378s112z")
        info1 = analyze_waiting_hand(s1_state)
        self.assertFalse(info1.is_tenpai)
        self.assertEqual(info1.shanten, 1)
        self.assertGreater(info1.ukeire_count, 0)
        self.assertIn("1向听", info1.summary)


if __name__ == "__main__":
    unittest.main()
