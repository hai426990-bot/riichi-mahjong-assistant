"""牌型分析、算番算符、听牌形、片和检测、AI切牌对比与学习工作台接口单元测试."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from src.engine.riichi_shanten import (
    RiichiHeqieEngine,
    analyze_waiting_hand,
    compare_discard_choice,
)
from src.engine.yaku_analyzer import (
    analyze_waits_detail,
    analyze_yaku_directions,
    get_learning_reference,
    score_winning_hand,
)
from src.state import GameState, Meld
from src.tiles import code_to_tile, parse_mpsz


class TestYakuWaitAndLearning(unittest.TestCase):
    def test_real_game_tanyao_katagari_tag_fix(self) -> None:
        # 来自真实对局日志 2026-12-27 11:07:04: 223456m23678p678s
        state = GameState.from_mpsz("223456m23678p678s", dora_str="5z")
        advs = RiichiHeqieEngine().evaluate(state, top_k=14)
        top = advs[0]
        self.assertIn(top.tile_code, ("3m", "6m"))
        self.assertEqual(top.wait_shape_label, "两面听")
        # 1p 破断幺，因此绝不能再误标为纯“断幺”，应标为“片和断幺”
        self.assertIn("片和断幺", top.tags)
        self.assertNotIn("断幺", top.tags)

        # 逐张待牌核对：1p 非断幺但门清有平和，4p 断幺+平和
        by_code = {d["code"]: d for d in top.wait_detail["details"]}
        self.assertFalse(by_code["1p"]["tanyao_ok"])
        self.assertTrue(by_code["1p"]["ron_score"]["has_yaku"])
        self.assertIn("平和", by_code["1p"]["ron_score"]["yaku_names"])
        self.assertTrue(by_code["4p"]["tanyao_ok"])
        self.assertIn("断幺九", by_code["4p"]["ron_score"]["yaku_names"])

    def test_open_hand_katagari_no_yaku_warning(self) -> None:
        # 副露一组 678s 后：22456m23678p -> 听 1p(无役片和!) / 4p(断幺九 1番30符)
        counts, _ = parse_mpsz("22456m23678p")
        st = GameState(
            hand_counts=counts,
            melds=[Meld(kind="chi", tiles=[23, 24, 25])],  # 678s
        )
        info = analyze_waiting_hand(st)
        self.assertTrue(info.is_tenpai)
        wd = info.wait_detail
        self.assertTrue(wd["is_katagari"])
        self.assertIn("片和", wd["katagari_warning"])
        by_code = {d["code"]: d for d in wd["details"]}
        self.assertFalse(by_code["1p"]["ron_score"]["has_yaku"])
        self.assertTrue(by_code["1p"]["is_katagari_bad"])
        self.assertTrue(by_code["4p"]["ron_score"]["has_yaku"])
        self.assertEqual(by_code["4p"]["ron_score"]["fu"], 30)
        self.assertEqual(by_code["4p"]["ron_score"]["child_ron"], 1000)

    def test_complex_multi_wait_4466_with_23_and_river_subtraction(self) -> None:
        # 234m 555s 2344466p -> 三面听 1p(4) / 4p(1, 手里已有3张!) / 6p(2)
        state = GameState.from_mpsz("234m555s2344466p")
        info = analyze_waiting_hand(state)
        self.assertTrue(info.is_tenpai)
        wd = info.wait_detail
        self.assertEqual(wd["shape_label"], "多面听(3面)")
        by_code = {d["code"]: d for d in wd["details"]}
        self.assertEqual(set(by_code.keys()), {"1p", "4p", "6p"})
        self.assertEqual(by_code["1p"]["remaining"], 4)
        self.assertEqual(by_code["4p"]["remaining"], 1)
        self.assertEqual(by_code["6p"]["remaining"], 2)
        self.assertEqual(wd["total_remaining"], 7)
        self.assertTrue(wd["is_katagari"])
        self.assertFalse(by_code["1p"]["ron_score"]["has_yaku"])
        self.assertTrue(by_code["4p"]["ron_score"]["has_yaku"])
        self.assertTrue(by_code["6p"]["ron_score"]["has_yaku"])

        # 若他家牌河已打出 2 张 6p，则 6p 应变为 0 枚、总剩余从 7 降为 5
        state_rv = GameState.from_mpsz("234m555s2344466p", visible_str="66p")
        wd_rv = analyze_waiting_hand(state_rv).wait_detail
        by_rv = {d["code"]: d for d in wd_rv["details"]}
        self.assertEqual(by_rv["6p"]["remaining"], 0)
        self.assertEqual(by_rv["6p"]["in_river_opp"], 2)
        self.assertEqual(wd_rv["total_remaining"], 5)

    def test_scoring_rules_fu_and_points(self) -> None:
        # 1. 七对子 2番25符 子1600 亲2400
        c_chi, _ = parse_mpsz("11m33m55p77p22s99s44z")
        sc_chi = score_winning_hand(c_chi, code_to_tile("4z")[0], is_tsumo=False)
        self.assertTrue(sc_chi.has_yaku)
        self.assertEqual(sc_chi.han, 2)
        self.assertEqual(sc_chi.fu, 25)
        self.assertEqual(sc_chi.child_ron, 1600)
        self.assertEqual(sc_chi.dealer_ron, 2400)

        # 2. 平和自摸 2番20符 子400/700
        c_pf, _ = parse_mpsz("123m456p789s234p99s")
        sc_pf = score_winning_hand(c_pf, code_to_tile("4p")[0], is_tsumo=True)
        self.assertEqual(sc_pf.han, 2)
        self.assertEqual(sc_pf.fu, 20)
        self.assertEqual(sc_pf.child_tsumo, (400, 700))

        # 3. 断幺+平和+立直 3番30符 子3900 亲5800
        c_tp, _ = parse_mpsz("22m456m234678p678s")
        sc_tp = score_winning_hand(c_tp, code_to_tile("4p")[0], is_tsumo=False, is_riichi=True)
        self.assertEqual(sc_tp.han, 3)
        self.assertEqual(sc_tp.fu, 30)
        self.assertEqual(sc_tp.child_ron, 3900)
        self.assertEqual(sc_tp.dealer_ron, 5800)

        # 4. 宝牌不算役：无役手牌就算带 3 枚宝牌仍为 has_yaku=False
        c_ny, _ = parse_mpsz("123m456p789s234p11m")
        # 234p 听 1p/4p 11m 荣和是平和，改一个役牌雀头+边张听牌使之彻底无平和
        c_ny2, _ = parse_mpsz("123m456p789s123p77z")
        sc_ny = score_winning_hand(
            c_ny2,
            code_to_tile("3p")[0],
            is_tsumo=False,
            is_riichi=False,
            dora_tiles=[code_to_tile("1m")[0]] * 3,
        )
        self.assertFalse(sc_ny.has_yaku)
        self.assertEqual(sc_ny.dora_han, 3)

        # 5. 双碰荣和不算四暗刻，自摸才算四暗刻
        c_4a, _ = parse_mpsz("111m333p555s777z22m")
        sc_ron = score_winning_hand(c_4a, code_to_tile("7z")[0], is_tsumo=False)
        sc_tsu = score_winning_hand(c_4a, code_to_tile("7z")[0], is_tsumo=True)
        self.assertFalse(sc_ron.is_yakuman)
        self.assertIn("三暗刻", [n for n, _ in sc_ron.yaku])
        self.assertIn("对对和", [n for n, _ in sc_ron.yaku])
        self.assertTrue(sc_tsu.is_yakuman)
        self.assertIn("四暗刻", [n for n, _ in sc_tsu.yaku])

        # 6. 国士无双十三面
        c_k13, _ = parse_mpsz("19m19p19s12345677z")
        sc_k13 = score_winning_hand(c_k13, code_to_tile("7z")[0])
        self.assertTrue(sc_k13.is_yakuman)
        self.assertEqual(sc_k13.yakuman_value, 2)

        # 7. 连风牌 (东场东家 111z = 2番)
        c_dw, _ = parse_mpsz("123m456p789s22p111z")
        sc_dw = score_winning_hand(
            c_dw, code_to_tile("2p")[0], round_wind=27, seat_wind=27
        )
        y_names = [n for n, _ in sc_dw.yaku]
        self.assertIn("场风·东", y_names)
        self.assertIn("自风·东", y_names)

    def test_yaku_directions_roadmap(self) -> None:
        st_hon = GameState.from_mpsz("12345678m11223z")
        dirs = analyze_yaku_directions(st_hon)
        names = [d["name"] for d in dirs]
        self.assertTrue(any("混一色" in n for n in names))
        self.assertTrue(any("一气通贯" in n for n in names))

        st_tan = GameState.from_mpsz("23456m23467p456s")
        dirs_tan = analyze_yaku_directions(st_tan)
        tan_item = next(d for d in dirs_tan if d["id"] == "tanyao")
        self.assertEqual(tan_item["status"], "ready")
        self.assertEqual(tan_item["progress"], 100)

        # 关键回归：一旦自家副露了 东东东 (1z×3)，绝对不能再推荐“断幺九”！
        st_east = GameState.from_mpsz("7m406p234678s")
        st_east.melds = [Meld(kind="pon", tiles=[27, 27, 27])]
        dirs_east = analyze_yaku_directions(st_east)
        ids_east = [d["id"] for d in dirs_east]
        self.assertNotIn("tanyao", ids_east)
        east_item = next(d for d in dirs_east if d["id"] == "yakuhai_1z")
        self.assertEqual(east_item["status"], "ready")

        # 若已吃顺子，对对和也不得再出现
        st_chi_m = GameState.from_mpsz("222m333p555s1z")
        st_chi_m.melds = [Meld(kind="chi", tiles=[12, 13, 14])]
        ids_chi = [d["id"] for d in analyze_yaku_directions(st_chi_m)]
        self.assertNotIn("toitoi", ids_chi)

        # 回归：12:16:45 局面（2 副露但未扫到牌面时），断幺九必须降级为待核对且不得标 ready/near
        st_unconf = GameState.from_mpsz("112m1244s")
        st_unconf.melds = [Meld(kind="pon", tiles=[]), Meld(kind="pon", tiles=[])]
        dirs_unconf = analyze_yaku_directions(st_unconf)
        tan_u = next((d for d in dirs_unconf if d["id"] == "tanyao"), None)
        if tan_u is not None:
            self.assertEqual(tan_u["status"], "possible")
            self.assertIn("待核对", tan_u["name"])
            self.assertIn("未识别", tan_u["hint"])

        # 当两副露 678p + 中中中 已识别时，断幺九必须彻底消失，役牌·中 为 ready
        st_real = GameState.from_mpsz("112m1244s")
        st_real.melds = [
            Meld(kind="chi", tiles=[14, 15, 16]),  # 678p
            Meld(kind="pon", tiles=[33, 33, 33]),  # 中中中
        ]
        dirs_real = analyze_yaku_directions(st_real)
        self.assertNotIn("tanyao", [d["id"] for d in dirs_real])
        zhong_item = next(d for d in dirs_real if d["id"] == "yakuhai_7z")
        self.assertEqual(zhong_item["status"], "ready")

    def test_compare_discard_explanations(self) -> None:
        state = GameState.from_mpsz("123m456m23p57p56s11z")
        all_adv = RiichiHeqieEngine().evaluate(state, top_k=14)
        top = all_adv[0]

        same = compare_discard_choice(state, top.discard_tile, all_adv)
        self.assertEqual(same["verdict"], "same")

        # 拆 11z 雀头或拆 123m 顺子应触发明显失误/退向听/少进张解释
        bad = compare_discard_choice(state, code_to_tile("1z")[0], all_adv)
        self.assertIn(bad["verdict"], ("suboptimal", "mistake"))
        self.assertTrue(len(bad["summary_bullets"]) > 0)
        self.assertTrue(len(bad["mistake_tags"]) > 0)

    def test_runtime_learning_apis_and_notes_persistence(self) -> None:
        import web_monitor

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_path = tmp_path / "regions.json"
            cfg_path.write_text(json.dumps({"rois": {"hand": [0.1, 0.8, 0.7, 0.15]}}), encoding="utf-8")
            tdir = tmp_path / "templates"
            tdir.mkdir()
            rt = web_monitor.MonitorRuntime(config_path=cfg_path, templates_dir=tdir, data_dir=tmp_path / "data")

            # analyze_custom_hand
            ana = rt.analyze_custom_hand({"hand_mpsz": "223456m23678p678s", "dora": "5z"})
            self.assertTrue(ana["ok"])
            self.assertEqual(ana["mode"], "discard")
            self.assertTrue(len(ana["yaku_directions"]) > 0)
            self.assertEqual(len(ana["remaining_stats"]["tiles"]), 34)

            # compare_discard_api
            cmp_res = rt.compare_discard_api({"hand_mpsz": "223456m23678p678s", "chosen_code": "2p"})
            self.assertTrue(cmp_res["ok"])
            self.assertIn("summary_bullets", cmp_res)

            # score_simulation_api with discard_first (14 -> cut 3m -> win 4p)
            sim = rt.score_simulation_api({
                "hand_mpsz": "223456m23678p678s",
                "discard_first": "3m",
                "win_code": "4p",
                "is_riichi": True,
                "is_tsumo": False,
            })
            self.assertTrue(sim["ok"])
            self.assertEqual(sim["score"]["han"], 3)
            self.assertEqual(sim["score"]["fu"], 30)
            self.assertEqual(sim["score"]["child_ron"], 3900)

            # study notes CRUD
            saved = rt.recorder.add_study_note({
                "hand_mpsz": "223456m23678p678s",
                "ai_cut": "三万(3m)",
                "user_cut": "二筒(2p)",
                "verdict": "明显失误",
                "summary": "切2p退向听",
                "user_note": "留意片和",
            })
            self.assertEqual(len(rt.recorder.list_study_notes()), 1)
            self.assertTrue(rt.recorder.delete_study_note(saved["id"]))
            self.assertEqual(len(rt.recorder.list_study_notes()), 0)

            # history logs read
            rt.recorder.record_state_event(
                hand_mpsz="223456m23678p678s",
                dora_indicators=[31],
                open_melds=0,
                advices=[{"tile_cn": "三万", "tile_code": "3m", "reason": "0向听"}],
                waiting_info=None,
                avg_conf=0.98,
                slot_count=14,
                detected_count=14,
                auto_discards={"self": ["1z"], "kamicha": [], "toimen": ["4p"], "shimocha": []},
            )
            hist = rt.recorder.list_recent_logs(limit=10)
            self.assertEqual(len(hist), 1)
            self.assertEqual(hist[0]["auto_discards"]["toimen"], ["4p"])

            # learning reference sanity
            ref = get_learning_reference()
            self.assertGreaterEqual(len(ref["yaku_guide"]), 15)
            self.assertGreaterEqual(len(ref["score_table"]), 5)
            self.assertGreaterEqual(len(ref["common_mistakes"]), 6)

            # HTML_PAGE loaded cleanly from dashboard.html
            self.assertIn("立直麻将", web_monitor.HTML_PAGE)
            self.assertIn("牌局残牌统计表", web_monitor.HTML_PAGE)

    def test_real_log_145_open_hand_cuts_1s_over_5m(self) -> None:
        # 真实日志 line 145: 5m23488p12367s + 已碰 222m -> 1s 必须排第 1，且 5m 标副露无役
        counts, _ = parse_mpsz("5m23488p12367s")
        tid_2m, _ = code_to_tile("2m")
        st_full = GameState(hand_counts=counts, melds=[Meld(kind="pon", tiles=[tid_2m] * 3)])
        adv_full = RiichiHeqieEngine().evaluate(st_full, top_k=14)
        self.assertEqual(adv_full[0].tile_code, "1s")
        codes_full = [a.tile_code for a in adv_full]
        self.assertLess(codes_full.index("1s"), codes_full.index("5m"))
        adv_5m_full = next(a for a in adv_full if a.tile_code == "5m")
        self.assertIn("副露无役", adv_5m_full.tags)

        # 副露未识别齐（空 tiles）时 1s 也必须排第 1
        st_inc = GameState(hand_counts=counts, melds=[Meld(kind="pon", tiles=[])])
        adv_inc = RiichiHeqieEngine().evaluate(st_inc, top_k=14)
        self.assertEqual(adv_inc[0].tile_code, "1s")
        codes_inc = [a.tile_code for a in adv_inc]
        self.assertLess(codes_inc.index("1s"), codes_inc.index("5m"))
        adv_5m_inc = next(a for a in adv_inc if a.tile_code == "5m")
        self.assertIn("副露无役", adv_5m_inc.tags)

    def test_real_log_401_open_hand_cuts_9s_immediately(self) -> None:
        # 真实日志 L401: 3m56p34567789s + [456m] -> 唯一保断幺的 9s 必须排第 1
        counts, _ = parse_mpsz("3m56p34567789s")
        st = GameState(hand_counts=counts, melds=[Meld(kind="chi", tiles=[3, 4, 5])], dora_indicators=[10])
        advs = RiichiHeqieEngine().evaluate(st, top_k=5)
        self.assertEqual(advs[0].tile_code, "9s")
        self.assertIn("断幺", advs[0].tags)

    def test_real_log_413_open_hand_cuts_dora_9s_over_breaking_ryanmen(self) -> None:
        # 真实日志 L413: 56p344567789s + [456m] (9s 是宝牌) -> 必须切 9s 保断幺，不能拆 56p
        counts, _ = parse_mpsz("56p344567789s")
        st = GameState(
            hand_counts=counts,
            melds=[Meld(kind="chi", tiles=[3, 4, 5])],
            dora_indicators=[10, 25],  # 25=8s -> 26=9s 为宝牌
        )
        advs = RiichiHeqieEngine().evaluate(st, top_k=5)
        self.assertEqual(advs[0].tile_code, "9s")
        self.assertIn("切无役宝牌", advs[0].tags)

    def test_open_tanyao_prefers_45s_over_23s_excludes_terminal_draws(self) -> None:
        # 副露断幺手比较保留 45s (3s/6s 全断幺) 与保留 23s (1s 无断幺)
        counts, _ = parse_mpsz("2345s44m345p2p")
        st = GameState(hand_counts=counts, melds=[Meld(kind="chi", tiles=[12, 13, 14])])
        advs = RiichiHeqieEngine().evaluate(st, top_k=10)
        codes = [a.tile_code for a in advs]
        self.assertLess(codes.index("2s"), codes.index("5s"))

    def test_real_log_242_keeps_unique_pair_77p(self) -> None:
        # 真实日志 L242: 2468m27789p15679s -> 不得拆手里唯一雀头 77p，优先切孤张幺九 1s/9s
        state = GameState.from_mpsz("2468m27789p15679s", dora_str="5m")
        advs = RiichiHeqieEngine().evaluate(state, top_k=5)
        self.assertNotEqual(advs[0].tile_code, "7p")
        self.assertIn(advs[0].tile_code, ("1s", "9s"))
        adv_7p = next((a for a in RiichiHeqieEngine().evaluate(state, top_k=14) if a.tile_code == "7p"), None)
        self.assertIsNotNone(adv_7p)
        assert adv_7p is not None
        self.assertIn("拆唯一雀头", adv_7p.tags)

    def test_real_log_383_prefers_terminal_shanpon_and_suggests_riichi(self) -> None:
        # 真实日志 L383: 567m789p12368899s -> 切 6s (双碰 8s/9s) 优于切 8s (嵌张 7s)，且标注建议立直
        state = GameState.from_mpsz("567m789p12368899s", dora_str="4s")
        advs = RiichiHeqieEngine().evaluate(state, top_k=5)
        self.assertEqual(advs[0].tile_code, "6s")
        self.assertIn("建议立直", advs[0].tags)

    def test_real_log_276_keeps_2dora_tanyao_cuts_9m(self) -> None:
        # 真实日志 L276: 3459m445568p2066s (dora=4m + 0s) -> 切孤张 9m 保断幺+2宝牌
        state = GameState.from_mpsz("3459m445568p2066s", dora_str="4m")
        advs = RiichiHeqieEngine().evaluate(state, top_k=5)
        self.assertEqual(advs[0].tile_code, "9m")
        self.assertIn("断幺", advs[0].tags)

    def test_real_log_151_open_hand_no_yaku_blocks_false_tsumo(self) -> None:
        # 真实日志 line 151: 23488p123567s + 已碰 222m (shanten==-1 但无役!) -> 不得报自摸，应切 1s
        counts, _ = parse_mpsz("23488p123567s")
        tid_2m, _ = code_to_tile("2m")
        state = GameState(hand_counts=counts, melds=[Meld(kind="pon", tiles=[tid_2m] * 3)])
        advs = RiichiHeqieEngine().evaluate(state, top_k=14)
        self.assertFalse(advs[0].is_tsumo)
        self.assertEqual(advs[0].tile_code, "1s")

    def test_open_hand_valid_tsumo_still_returns_tsumo(self) -> None:
        counts, _ = parse_mpsz("23488p234567s")
        tid_2m, _ = code_to_tile("2m")
        state = GameState(hand_counts=counts, melds=[Meld(kind="pon", tiles=[tid_2m] * 3)])
        advs = RiichiHeqieEngine().evaluate(state, top_k=5)
        self.assertTrue(advs[0].is_tsumo)

    def test_open_hand_terminal_meld_never_tags_tanyao(self) -> None:
        counts, _ = parse_mpsz("234m2345p678s")
        tid_9m, _ = code_to_tile("9m")
        state = GameState(hand_counts=counts, melds=[Meld(kind="pon", tiles=[tid_9m] * 3)])
        advs = RiichiHeqieEngine().evaluate(state, top_k=14)
        for adv in advs:
            self.assertNotIn("断幺", adv.tags)


if __name__ == "__main__":
    unittest.main()
