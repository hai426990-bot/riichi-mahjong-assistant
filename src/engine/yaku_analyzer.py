"""日本立直麻将胡牌拆解、听牌形、片和检测、算番算符与做牌方向分析引擎（纯 Python）."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Set, Tuple

from src.state import GameState, Meld
from src.tiles import (
    OFFSET_SUITS,
    TERMINALS_AND_HONORS,
    code_to_tile,
    counts_to_mpsz,
    tile_to_cn,
    tile_to_code,
)

TERMINALS_ONLY = {0, 8, 9, 17, 18, 26}
HONORS_ONLY = {27, 28, 29, 30, 31, 32, 33}
DRAGONS = {31, 32, 33}
WINDS = {27, 28, 29, 30}
GREEN_TILES = {19, 20, 21, 23, 25, 32}  # 2s,3s,4s,6s,8s,发
_SUIT_CN = {"m": "万", "p": "筒", "s": "索"}
_WAIT_CN = {
    "ryanmen": "两面",
    "kanchan": "嵌张",
    "penchan": "边张",
    "shanpon": "双碰",
    "tanki": "单骑",
    "chiitoi": "七对单骑",
    "kokushi": "国士",
    "kokushi13": "国士十三面",
}


def _ceil100(val: int) -> int:
    return ((val + 99) // 100) * 100


def _ceil10(val: int) -> int:
    return ((val + 9) // 10) * 10


def _is_terminal_or_honor(tile_id: int) -> bool:
    return tile_id in TERMINALS_AND_HONORS


def _is_simple(tile_id: int) -> bool:
    return tile_id < 27 and (tile_id % 9) not in (0, 8)


def _format_meld_tiles(kind: str, first_tile: int) -> str:
    if kind == "chi":
        suit = OFFSET_SUITS[first_tile // 9]
        r = first_tile % 9 + 1
        return f"{r}{r+1}{r+2}{suit}"
    if kind in ("pon", "kan", "ankan"):
        c = tile_to_code(first_tile)
        return c * (4 if kind in ("kan", "ankan") else 3)
    return ""


def _meld_has_yaochu(kind: str, first_tile: int) -> bool:
    if kind == "chi":
        r = first_tile % 9
        return r == 0 or r == 6
    return _is_terminal_or_honor(first_tile)


def _meld_has_terminal(kind: str, first_tile: int) -> bool:
    if kind == "chi":
        r = first_tile % 9
        return r == 0 or r == 6
    return first_tile in TERMINALS_ONLY


@dataclass
class HandMeld:
    """拆解后的单个面子."""

    kind: str  # "chi" | "pon" | "kan" | "ankan"
    tile: int  # 顺子为起始牌，刻子/杠子为牌本身
    is_closed: bool = True
    is_winning_meld: bool = False


@dataclass
class HandScoreResult:
    """单种和牌方式的算番、算符与点数结果."""

    has_yaku: bool
    is_yakuman: bool = False
    yakuman_value: int = 0
    han: int = 0
    real_yaku_han: int = 0
    dora_han: int = 0
    fu: int = 0
    fu_items: List[str] = field(default_factory=list)
    yaku: List[Tuple[str, int]] = field(default_factory=list)
    child_ron: int = 0
    dealer_ron: int = 0
    child_tsumo: Tuple[int, int] = (0, 0)  # (子付, 亲付)
    dealer_tsumo_each: int = 0
    tier_label: str = ""
    points_label: str = ""
    warning: str = ""
    melds_partial: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_yaku": self.has_yaku,
            "is_yakuman": self.is_yakuman,
            "yakuman_value": self.yakuman_value,
            "han": self.han,
            "real_yaku_han": self.real_yaku_han,
            "dora_han": self.dora_han,
            "fu": self.fu,
            "fu_items": list(self.fu_items),
            "yaku": [{"name": n, "han": h} for n, h in self.yaku],
            "yaku_names": [n for n, _ in self.yaku],
            "child_ron": self.child_ron,
            "dealer_ron": self.dealer_ron,
            "child_tsumo": list(self.child_tsumo),
            "dealer_tsumo_each": self.dealer_tsumo_each,
            "tier_label": self.tier_label,
            "points_label": self.points_label,
            "warning": self.warning,
            "melds_partial": self.melds_partial,
        }


def _calc_points_from_han_fu(
    han: int,
    fu: int,
    is_tsumo: bool,
    is_yakuman: bool = False,
    yakuman_value: int = 1,
) -> Tuple[int, int, Tuple[int, int], int, str]:
    if is_yakuman:
        mult = max(1, yakuman_value)
        base = 8000 * mult
        tier = "双倍役满" if mult == 2 else ("三倍役满" if mult >= 3 else "役满")
    elif han >= 13:
        base = 8000
        tier = "累计役满"
    elif han >= 11:
        base = 6000
        tier = "三倍满"
    elif han >= 8:
        base = 4000
        tier = "倍满"
    elif han >= 6:
        base = 3000
        tier = "跳满"
    elif han == 5 or (han == 4 and fu >= 40) or (han == 3 and fu >= 70):
        base = 2000
        tier = "满贯"
    else:
        base = fu * (2 ** (han + 2))
        tier = f"{han}番{fu}符"

    child_ron = _ceil100(base * 4)
    dealer_ron = _ceil100(base * 6)
    c_sub = _ceil100(base)
    d_sub = _ceil100(base * 2)
    return child_ron, dealer_ron, (c_sub, d_sub), d_sub, tier


def _decompose_melds_recursive(
    counts: List[int],
    needed: int,
    start_idx: int = 0,
    max_results: int = 32,
) -> List[List[HandMeld]]:
    """回溯拆解出指定数量的面子（顺子/刻子），保留全部不重复组合以支持高点法与复合听牌识别。"""
    results: List[List[HandMeld]] = []
    seen: Set[Tuple[Tuple[str, int], ...]] = set()
    work = list(counts)
    path: List[HandMeld] = []

    def dfs(idx: int, left: int) -> None:
        if len(results) >= max_results:
            return
        if left == 0:
            if all(c == 0 for c in work):
                sig = tuple(sorted((m.kind, m.tile) for m in path))
                if sig not in seen:
                    seen.add(sig)
                    results.append([HandMeld(m.kind, m.tile, True) for m in path])
            return
        while idx < 34 and work[idx] == 0:
            idx += 1
        if idx >= 34:
            return
        # 1. 刻子
        if work[idx] >= 3:
            work[idx] -= 3
            path.append(HandMeld("pon", idx, True))
            dfs(idx, left - 1)
            path.pop()
            work[idx] += 3
        # 2. 顺子
        if (
            idx < 27
            and (idx % 9) <= 6
            and work[idx] >= 1
            and work[idx + 1] >= 1
            and work[idx + 2] >= 1
        ):
            work[idx] -= 1
            work[idx + 1] -= 1
            work[idx + 2] -= 1
            path.append(HandMeld("chi", idx, True))
            dfs(idx, left - 1)
            path.pop()
            work[idx] += 1
            work[idx + 1] += 1
            work[idx + 2] += 1

    dfs(start_idx, needed)
    return results


def _known_melds_to_hand_melds(melds: List[Meld]) -> Tuple[List[HandMeld], bool]:
    out: List[HandMeld] = []
    partial = False
    for m in melds:
        if len(m.tiles) < 3:
            partial = True
            continue
        ts = sorted(m.tiles)
        is_closed = m.kind == "ankan"
        out.append(HandMeld(kind=m.kind, tile=ts[0], is_closed=is_closed))
    return out, partial


def _wait_type_for_meld_and_pair(
    pair_tile: int,
    closed_melds: List[HandMeld],
    win_tile: int,
) -> List[Tuple[str, Optional[int]]]:
    """返回所有能由 win_tile 完成的听牌形式列表: (wait_kind, meld_index_or_None)."""
    waits: List[Tuple[str, Optional[int]]] = []
    if pair_tile == win_tile:
        waits.append(("tanki", None))
    for idx, m in enumerate(closed_melds):
        if m.kind == "pon" and m.tile == win_tile:
            waits.append(("shanpon", idx))
        elif m.kind == "chi" and m.tile <= win_tile <= m.tile + 2:
            r = m.tile % 9
            if win_tile == m.tile + 1:
                waits.append(("kanchan", idx))
            elif (r == 0 and win_tile == m.tile + 2) or (r == 6 and win_tile == m.tile):
                waits.append(("penchan", idx))
            else:
                waits.append(("ryanmen", idx))
    return waits


def _all_tiles_from_counts_and_melds(counts: List[int], melds: List[Meld]) -> List[int]:
    total = list(counts)
    for m in melds:
        for t in m.tiles:
            total[t] += 1
    return total


def _is_chuuren(closed_counts: List[int], open_meld_count: int) -> bool:
    if open_meld_count > 0:
        return False
    for suit_start in (0, 9, 18):
        sub = closed_counts[suit_start : suit_start + 9]
        if sum(sub) != 14:
            continue
        if sub[0] >= 3 and sub[8] >= 3 and all(sub[i] >= 1 for i in range(1, 8)):
            return True
    return False


def _score_standard_decomposition(
    all_counts: List[int],
    closed_melds: List[HandMeld],
    open_melds: List[HandMeld],
    pair_tile: int,
    wait_kind: str,
    win_meld_idx: Optional[int],
    is_tsumo: bool,
    is_riichi: bool,
    is_ippatsu: bool,
    round_wind: int,
    seat_wind: int,
    dora_tiles: List[int],
    aka_count: int,
    melds_partial: bool,
) -> HandScoreResult:
    is_closed = all(m.is_closed for m in open_melds) and not melds_partial
    all_melds: List[HandMeld] = []
    for idx, m in enumerate(closed_melds):
        # 荣和完成对倒刻子时，该刻子视为明刻（影响三暗刻/四暗刻/符数）
        m_closed = False if (not is_tsumo and idx == win_meld_idx and m.kind == "pon") else True
        all_melds.append(HandMeld(m.kind, m.tile, is_closed=m_closed, is_winning_meld=(idx == win_meld_idx)))
    all_melds.extend(open_melds)

    known_total = sum(all_counts)
    closed_triplets = sum(1 for m in all_melds if m.kind in ("pon", "kan", "ankan") and m.is_closed)
    all_triplets = sum(1 for m in all_melds if m.kind in ("pon", "kan", "ankan"))
    dragon_triplets = sum(1 for m in all_melds if m.kind in ("pon", "kan", "ankan") and m.tile in DRAGONS)
    wind_triplets = sum(1 for m in all_melds if m.kind in ("pon", "kan", "ankan") and m.tile in WINDS)
    has_full_hand = known_total == 14 and len(all_melds) == 4

    # 1. 役满检查（仅在完整 14 张已知时准确判定）
    yakuman_list: List[Tuple[str, int]] = []
    if has_full_hand:
        if closed_triplets == 4 and is_closed:
            yakuman_list.append(("四暗刻单骑" if wait_kind == "tanki" else "四暗刻", 1))
        if dragon_triplets == 3:
            yakuman_list.append(("大三元", 1))
        if wind_triplets == 4:
            yakuman_list.append(("大四喜", 2))
        elif wind_triplets == 3 and pair_tile in WINDS:
            yakuman_list.append(("小四喜", 1))
        if all(all_counts[t] == 0 for t in range(27)):
            yakuman_list.append(("字一色", 1))
        if all(all_counts[t] == 0 for t in range(34) if t not in GREEN_TILES):
            yakuman_list.append(("绿一色", 1))
        if all(all_counts[t] == 0 for t in range(34) if t not in TERMINALS_ONLY):
            yakuman_list.append(("清老头", 1))
        if is_closed and _is_chuuren(all_counts, 0):
            yakuman_list.append(("九莲宝灯", 1))

    if yakuman_list:
        ym_val = sum(v for _, v in yakuman_list)
        c_ron, d_ron, c_tsu, d_tsu, tier = _calc_points_from_han_fu(
            13 * ym_val, 0, is_tsumo, is_yakuman=True, yakuman_value=ym_val
        )
        pts_lbl = (
            f"子自摸 {c_tsu[0]}/{c_tsu[1]} · 亲 {d_tsu} all"
            if is_tsumo
            else f"子荣 {c_ron} · 亲荣 {d_ron}"
        )
        return HandScoreResult(
            has_yaku=True,
            is_yakuman=True,
            yakuman_value=ym_val,
            han=13 * ym_val,
            real_yaku_han=13 * ym_val,
            yaku=[(n, 13 * v) for n, v in yakuman_list],
            child_ron=c_ron,
            dealer_ron=d_ron,
            child_tsumo=c_tsu,
            dealer_tsumo_each=d_tsu,
            tier_label=tier,
            points_label=f"{tier} · {pts_lbl}",
            melds_partial=melds_partial,
        )

    # 2. 常规役种判定
    yaku: List[Tuple[str, int]] = []
    if is_closed and is_riichi:
        yaku.append(("立直", 1))
        if is_ippatsu:
            yaku.append(("一发", 1))
    if is_closed and is_tsumo:
        yaku.append(("门前清自摸和", 1))

    # 断幺九
    if all(all_counts[t] == 0 for t in TERMINALS_AND_HONORS):
        yaku.append(("断幺九", 1))

    # 役牌（白/发/中 + 场风 + 自风）
    yakuhai_names = {31: "役牌·白", 32: "役牌·发", 33: "役牌·中"}
    for m in all_melds:
        if m.kind in ("pon", "kan", "ankan"):
            if m.tile in yakuhai_names:
                yaku.append((yakuhai_names[m.tile], 1))
            if m.tile == round_wind:
                yaku.append((f"场风·{tile_to_cn(round_wind)}", 1))
            if m.tile == seat_wind:
                yaku.append((f"自风·{tile_to_cn(seat_wind)}", 1))

    # 平和（门清 + 4顺子 + 非役牌雀头 + 两面听）
    is_yakuhai_pair = pair_tile in DRAGONS or pair_tile == round_wind or pair_tile == seat_wind
    is_pinfu = (
        has_full_hand
        and is_closed
        and all(m.kind == "chi" for m in all_melds)
        and not is_yakuhai_pair
        and wait_kind == "ryanmen"
    )
    if is_pinfu:
        yaku.append(("平和", 1))

    # 一杯口 / 二杯口（门清）
    if is_closed and has_full_hand:
        chi_counts: Dict[int, int] = {}
        for m in all_melds:
            if m.kind == "chi":
                chi_counts[m.tile] = chi_counts.get(m.tile, 0) + 1
        chi_pairs = sum(c // 2 for c in chi_counts.values())
        if chi_pairs == 2:
            yaku.append(("二杯口", 3))
        elif chi_pairs == 1:
            yaku.append(("一杯口", 1))

    # 混一色 / 清一色
    suit_totals = [sum(all_counts[0:9]), sum(all_counts[9:18]), sum(all_counts[18:27])]
    honor_total = sum(all_counts[27:34])
    non_zero_suits = sum(1 for c in suit_totals if c > 0)
    if non_zero_suits == 1 and honor_total == 0:
        yaku.append(("清一色", 6 if is_closed else 5))
    elif non_zero_suits == 1 and honor_total > 0:
        yaku.append(("混一色", 3 if is_closed else 2))

    # 三色同顺 / 一气通贯 / 对对和 / 三暗刻 / 三色同刻 / 全带 / 混老头 / 小三元
    if has_full_hand:
        chi_tiles = [m.tile for m in all_melds if m.kind == "chi"]
        chi_ranks_by_suit: Dict[int, Set[int]] = {0: set(), 1: set(), 2: set()}
        for ct in chi_tiles:
            chi_ranks_by_suit[ct // 9].add(ct % 9)
        if any(r in chi_ranks_by_suit[0] and r in chi_ranks_by_suit[1] and r in chi_ranks_by_suit[2] for r in range(7)):
            yaku.append(("三色同顺", 2 if is_closed else 1))
        if any({0, 3, 6}.issubset(chi_ranks_by_suit[s]) for s in range(3)):
            yaku.append(("一气通贯", 2 if is_closed else 1))

        if all_triplets == 4:
            yaku.append(("对对和", 2))
        if closed_triplets == 3:
            yaku.append(("三暗刻", 2))

        pon_ranks_by_suit: Dict[int, Set[int]] = {0: set(), 1: set(), 2: set()}
        for m in all_melds:
            if m.kind in ("pon", "kan", "ankan") and m.tile < 27:
                pon_ranks_by_suit[m.tile // 9].add(m.tile % 9)
        if any(r in pon_ranks_by_suit[0] and r in pon_ranks_by_suit[1] and r in pon_ranks_by_suit[2] for r in range(9)):
            yaku.append(("三色同刻", 2))

        if dragon_triplets == 2 and pair_tile in DRAGONS:
            yaku.append(("小三元", 2))

        all_yaochu_only = all(all_counts[t] == 0 for t in range(34) if not _is_terminal_or_honor(t))
        if all_yaochu_only and honor_total > 0:
            yaku.append(("混老头", 2))
        elif (
            not all_yaochu_only
            and all(_meld_has_yaochu(m.kind, m.tile) for m in all_melds)
            and _is_terminal_or_honor(pair_tile)
            and any(m.kind == "chi" for m in all_melds)
        ):
            if honor_total == 0:
                yaku.append(("纯全带幺九", 3 if is_closed else 2))
            else:
                yaku.append(("混全带幺九", 2 if is_closed else 1))

    real_han = sum(h for _, h in yaku)
    dora_cnt = sum(all_counts[d] for d in dora_tiles if 0 <= d < 34)
    dora_total = dora_cnt + max(0, aka_count)

    # 3. 符数计算
    fu_items: List[str] = []
    if is_pinfu and is_tsumo:
        fu = 20
        fu_items.append("平和自摸固定 20符")
    elif is_pinfu and not is_tsumo:
        fu = 30
        fu_items.append("底符 20 + 门清荣和 10 = 30符 (平和)")
    else:
        raw_fu = 20
        fu_items.append("底符 20")
        if is_closed and not is_tsumo:
            raw_fu += 10
            fu_items.append("门清荣和 +10")
        if is_tsumo:
            raw_fu += 2
            fu_items.append("自摸 +2")
        if wait_kind in ("kanchan", "penchan", "tanki"):
            raw_fu += 2
            fu_items.append(f"{_WAIT_CN.get(wait_kind, wait_kind)}听 +2")
        pair_fu = 0
        if pair_tile in DRAGONS:
            pair_fu += 2
        if pair_tile == round_wind:
            pair_fu += 2
        if pair_tile == seat_wind:
            pair_fu += 2
        if pair_fu > 0:
            raw_fu += pair_fu
            fu_items.append(f"役牌雀头({tile_to_cn(pair_tile)}) +{pair_fu}")
        for m in all_melds:
            if m.kind == "chi":
                continue
            yaochu = _is_terminal_or_honor(m.tile)
            if m.kind == "pon":
                add = (8 if yaochu else 4) if m.is_closed else (4 if yaochu else 2)
                lbl = f"{'暗刻' if m.is_closed else '明刻'}({tile_to_cn(m.tile)}) +{add}"
            elif m.kind == "ankan":
                add = 32 if yaochu else 16
                lbl = f"暗杠({tile_to_cn(m.tile)}) +{add}"
            else:
                add = 16 if yaochu else 8
                lbl = f"明杠({tile_to_cn(m.tile)}) +{add}"
            raw_fu += add
            fu_items.append(lbl)
        if not is_closed and raw_fu == 20:
            raw_fu = 30
            fu_items.append("副露保底 30符 (喰平和形)")
        fu = _ceil10(raw_fu)
        if fu != raw_fu:
            fu_items.append(f"合计 {raw_fu} → 进位 {fu}符")

    if real_han == 0:
        warn = "无役！宝牌不算役，不能以此牌和牌"
        if melds_partial:
            warn = "已知立牌无确定役（需核对已副露牌是否构成役牌/混一色等）"
        return HandScoreResult(
            has_yaku=False,
            han=0,
            real_yaku_han=0,
            dora_han=dora_total,
            fu=fu,
            fu_items=fu_items,
            yaku=[],
            tier_label="无役",
            points_label="无役（不可和）",
            warning=warn,
            melds_partial=melds_partial,
        )

    if dora_cnt > 0:
        yaku.append(("宝牌", dora_cnt))
    if aka_count > 0:
        yaku.append(("赤宝牌", aka_count))
    total_han = real_han + dora_total

    c_ron, d_ron, c_tsu, d_tsu, tier = _calc_points_from_han_fu(total_han, fu, is_tsumo)
    pts_lbl = (
        f"子自摸 {c_tsu[0]}/{c_tsu[1]} · 亲 {d_tsu} all"
        if is_tsumo
        else f"子荣 {c_ron} · 亲荣 {d_ron}"
    )
    return HandScoreResult(
        has_yaku=True,
        han=total_han,
        real_yaku_han=real_han,
        dora_han=dora_total,
        fu=fu,
        fu_items=fu_items,
        yaku=yaku,
        child_ron=c_ron,
        dealer_ron=d_ron,
        child_tsumo=c_tsu,
        dealer_tsumo_each=d_tsu,
        tier_label=tier,
        points_label=f"{tier} · {pts_lbl}",
        melds_partial=melds_partial,
    )


def score_winning_hand(
    standing_counts: List[int],
    win_tile: int,
    melds: Optional[List[Meld]] = None,
    is_tsumo: bool = False,
    is_riichi: bool = False,
    is_ippatsu: bool = False,
    round_wind: int = 27,
    seat_wind: int = 27,
    dora_tiles: Optional[List[int]] = None,
    aka_count: int = 0,
) -> HandScoreResult:
    """
    计算完整 14 张和牌（standing_counts 已包含 win_tile）在全部合法拆解中的最高得分与符数。
    """
    meld_list = list(melds or [])
    open_melds, melds_partial = _known_melds_to_hand_melds(meld_list)
    open_count = len(meld_list)
    is_closed = open_count == 0
    all_counts = _all_tiles_from_counts_and_melds(standing_counts, meld_list)
    doras = list(dora_tiles or [])

    best: Optional[HandScoreResult] = None

    def _better(cand: HandScoreResult) -> bool:
        if best is None:
            return True
        return (
            cand.has_yaku,
            cand.is_yakuman,
            cand.yakuman_value,
            cand.child_ron,
            cand.han,
            cand.fu,
        ) > (
            best.has_yaku,
            best.is_yakuman,
            best.yakuman_value,
            best.child_ron,
            best.han,
            best.fu,
        )

    # 1. 国士无双
    if is_closed and sum(standing_counts) == 14:
        if all(standing_counts[t] >= 1 for t in TERMINALS_AND_HONORS) and sum(
            1 for t in TERMINALS_AND_HONORS if standing_counts[t] == 2
        ) == 1:
            is_13 = standing_counts[win_tile] == 2
            ym_val = 2 if is_13 else 1
            c_ron, d_ron, c_tsu, d_tsu, tier = _calc_points_from_han_fu(
                13 * ym_val, 0, is_tsumo, is_yakuman=True, yakuman_value=ym_val
            )
            best = HandScoreResult(
                has_yaku=True,
                is_yakuman=True,
                yakuman_value=ym_val,
                han=13 * ym_val,
                real_yaku_han=13 * ym_val,
                yaku=[("国士无双十三面" if is_13 else "国士无双", 13 * ym_val)],
                child_ron=c_ron,
                dealer_ron=d_ron,
                child_tsumo=c_tsu,
                dealer_tsumo_each=d_tsu,
                tier_label=tier,
                points_label=(
                    f"{tier} · 子自摸 {c_tsu[0]}/{c_tsu[1]} · 亲 {d_tsu} all"
                    if is_tsumo
                    else f"{tier} · 子荣 {c_ron} · 亲荣 {d_ron}"
                ),
            )
            return best

    # 2. 七对子
    if is_closed and sum(standing_counts) == 14 and sum(1 for c in standing_counts if c == 2) == 7:
        yaku: List[Tuple[str, int]] = []
        if is_riichi:
            yaku.append(("立直", 1))
            if is_ippatsu:
                yaku.append(("一发", 1))
        if is_tsumo:
            yaku.append(("门前清自摸和", 1))
        yaku.append(("七对子", 2))
        if all(all_counts[t] == 0 for t in TERMINALS_AND_HONORS):
            yaku.append(("断幺九", 1))
        elif all(all_counts[t] == 0 for t in range(34) if not _is_terminal_or_honor(t)):
            yaku.append(("混老头", 2))
        suit_totals = [sum(all_counts[0:9]), sum(all_counts[9:18]), sum(all_counts[18:27])]
        honor_total = sum(all_counts[27:34])
        if sum(1 for c in suit_totals if c > 0) == 1:
            yaku.append(("清一色", 6) if honor_total == 0 else ("混一色", 3))
        if honor_total == 14:
            c_ron, d_ron, c_tsu, d_tsu, tier = _calc_points_from_han_fu(
                13, 0, is_tsumo, is_yakuman=True, yakuman_value=1
            )
            cand = HandScoreResult(
                has_yaku=True,
                is_yakuman=True,
                yakuman_value=1,
                han=13,
                real_yaku_han=13,
                yaku=[("字一色", 13)],
                child_ron=c_ron,
                dealer_ron=d_ron,
                child_tsumo=c_tsu,
                dealer_tsumo_each=d_tsu,
                tier_label=tier,
                points_label=f"{tier} · 子荣 {c_ron} · 亲荣 {d_ron}",
            )
        else:
            real_han = sum(h for _, h in yaku)
            dora_cnt = sum(all_counts[d] for d in doras if 0 <= d < 34)
            if dora_cnt > 0:
                yaku.append(("宝牌", dora_cnt))
            if aka_count > 0:
                yaku.append(("赤宝牌", aka_count))
            total_han = real_han + dora_cnt + aka_count
            c_ron, d_ron, c_tsu, d_tsu, tier = _calc_points_from_han_fu(total_han, 25, is_tsumo)
            pts_lbl = (
                f"子自摸 {c_tsu[0]}/{c_tsu[1]} · 亲 {d_tsu} all"
                if is_tsumo
                else f"子荣 {c_ron} · 亲荣 {d_ron}"
            )
            cand = HandScoreResult(
                has_yaku=True,
                han=total_han,
                real_yaku_han=real_han,
                dora_han=dora_cnt + aka_count,
                fu=25,
                fu_items=["七对子固定 25符"],
                yaku=yaku,
                child_ron=c_ron,
                dealer_ron=d_ron,
                child_tsumo=c_tsu,
                dealer_tsumo_each=d_tsu,
                tier_label=tier,
                points_label=f"{tier} · {pts_lbl}",
            )
        if _better(cand):
            best = cand

    # 3. 标准一般形（枚举所有雀头 × 面子拆解 × win_tile 听牌归属）
    needed_melds = 4 - open_count
    work = list(standing_counts)
    for pair_t in range(34):
        if work[pair_t] < 2:
            continue
        work[pair_t] -= 2
        decomps = _decompose_melds_recursive(work, needed=needed_melds)
        work[pair_t] += 2
        for closed_melds in decomps:
            waits = _wait_type_for_meld_and_pair(pair_t, closed_melds, win_tile)
            for wk, midx in waits:
                cand = _score_standard_decomposition(
                    all_counts=all_counts,
                    closed_melds=closed_melds,
                    open_melds=open_melds,
                    pair_tile=pair_t,
                    wait_kind=wk,
                    win_meld_idx=midx,
                    is_tsumo=is_tsumo,
                    is_riichi=is_riichi,
                    is_ippatsu=is_ippatsu,
                    round_wind=round_wind,
                    seat_wind=seat_wind,
                    dora_tiles=doras,
                    aka_count=aka_count,
                    melds_partial=melds_partial,
                )
                if _better(cand):
                    best = cand

    if best is None:
        return HandScoreResult(
            has_yaku=False,
            tier_label="未和牌",
            points_label="非和牌形",
            warning="当前牌型不满足和牌拆解",
            melds_partial=melds_partial,
        )
    return best


def _extract_wait_types_and_split(
    standing_counts_with_win: List[int],
    win_tile: int,
    open_melds_count: int,
) -> Tuple[List[str], str]:
    """返回某张待牌的所有合法听牌形列表以及一条最直观的牌组拆解说明。"""
    wait_kinds: List[str] = []
    seen_w: Set[str] = set()
    best_split = ""

    # 国士
    if open_melds_count == 0 and all(standing_counts_with_win[t] >= 1 for t in TERMINALS_AND_HONORS):
        if sum(1 for t in TERMINALS_AND_HONORS if standing_counts_with_win[t] == 2) == 1:
            wk = "kokushi13" if standing_counts_with_win[win_tile] == 2 else "kokushi"
            return [wk], "十三幺齐备"

    # 七对
    if open_melds_count == 0 and sum(1 for c in standing_counts_with_win if c == 2) == 7:
        seen_w.add("chiitoi")
        wait_kinds.append("chiitoi")
        pairs = " ".join(tile_to_code(t) * 2 for t in range(34) if standing_counts_with_win[t] == 2)
        best_split = f"七对: {pairs}"

    needed_melds = 4 - open_melds_count
    work = list(standing_counts_with_win)
    for pair_t in range(34):
        if work[pair_t] < 2:
            continue
        work[pair_t] -= 2
        decomps = _decompose_melds_recursive(work, needed=needed_melds)
        work[pair_t] += 2
        for closed_melds in decomps:
            waits = _wait_type_for_meld_and_pair(pair_t, closed_melds, win_tile)
            for wk, midx in waits:
                if wk not in seen_w:
                    seen_w.add(wk)
                    wait_kinds.append(wk)
                if not best_split:
                    parts: List[str] = []
                    for i, m in enumerate(closed_melds):
                        txt = _format_meld_tiles(m.kind, m.tile)
                        parts.append(f"[{txt}]" if i == midx else txt)
                    p_txt = tile_to_code(pair_t) * 2
                    parts.append(f"[{p_txt}]" if midx is None else p_txt)
                    best_split = " ".join(parts)

    # 排序：两面优先展示，便于理解
    order = {"ryanmen": 0, "shanpon": 1, "kanchan": 2, "penchan": 3, "tanki": 4, "chiitoi": 5, "kokushi": 6, "kokushi13": 7}
    wait_kinds.sort(key=lambda w: order.get(w, 9))
    return wait_kinds, best_split


def analyze_waits_detail(
    state: GameState,
    winning_tiles: List[int],
) -> Dict[str, Any]:
    """
    对 3n+1 听牌状态下的每一张待牌进行深度解析：
    - 每张牌的剩余枚数与可见来源（手里 / 自河 / 他河 / 宝牌指示 / 副露）
    - 精确听牌形（两面 / 嵌张 / 边张 / 双碰 / 单骑 / 复合多面听）
    - 荣和 / 自摸 / 立直荣和 各自的番数、符数、点数与无役警告
    - 自动识别【片和】陷阱（如断幺九听 1p/4p 时，1p 无断幺！）
    """
    visible = state.visible_counts()
    self_river = state.discards.get("self", [])
    opp_river: List[int] = []
    for k in ("kamicha", "toimen", "shimocha"):
        opp_river.extend(state.discards.get(k, []))
    meld_tiles: List[int] = []
    for m in state.melds:
        meld_tiles.extend(m.tiles)
    for opp_list in state.opponent_melds.values():
        meld_tiles.extend(opp_list)
    dora_inds = state.dora_indicators
    dora_tiles = state.dora_tiles
    aka_count = len(state.aka_in_hand)
    is_closed = state.open_meld_count == 0
    self_set = set(self_river)

    details: List[Dict[str, Any]] = []
    all_wait_kinds: Set[str] = set()
    any_ron_yaku = False
    any_ron_no_yaku = False

    for wt in winning_tiles:
        sim = list(state.hand_counts)
        sim[wt] += 1
        sim_all = _all_tiles_from_counts_and_melds(sim, state.melds)
        wks, split_txt = _extract_wait_types_and_split(sim, wt, state.open_meld_count)
        all_wait_kinds.update(wks)
        wk_cn = [_WAIT_CN.get(w, w) for w in wks]
        if len(wk_cn) == 0:
            wk_label = "听牌"
        elif len(wk_cn) == 1:
            wk_label = wk_cn[0]
        else:
            wk_label = f"复合({'/'.join(wk_cn[:2])})"

        ron_sc = score_winning_hand(
            sim,
            wt,
            melds=state.melds,
            is_tsumo=False,
            is_riichi=False,
            round_wind=state.round_wind,
            seat_wind=state.seat_wind,
            dora_tiles=dora_tiles,
            aka_count=aka_count,
        )
        tsumo_sc = score_winning_hand(
            sim,
            wt,
            melds=state.melds,
            is_tsumo=True,
            is_riichi=False,
            round_wind=state.round_wind,
            seat_wind=state.seat_wind,
            dora_tiles=dora_tiles,
            aka_count=aka_count,
        )
        riichi_ron_sc = (
            score_winning_hand(
                sim,
                wt,
                melds=state.melds,
                is_tsumo=False,
                is_riichi=True,
                round_wind=state.round_wind,
                seat_wind=state.seat_wind,
                dora_tiles=dora_tiles,
                aka_count=aka_count,
            )
            if is_closed
            else None
        )

        if ron_sc.has_yaku:
            any_ron_yaku = True
        else:
            any_ron_no_yaku = True

        in_hand = state.hand_counts[wt]
        in_self = self_river.count(wt)
        in_opp = opp_river.count(wt)
        in_ind = dora_inds.count(wt)
        in_meld = meld_tiles.count(wt)
        rem = max(0, 4 - visible[wt])

        details.append(
            {
                "tile_id": wt,
                "code": tile_to_code(wt),
                "cn": tile_to_cn(wt),
                "remaining": rem,
                "in_hand": in_hand,
                "in_river_self": in_self,
                "in_river_opp": in_opp,
                "in_dora_ind": in_ind,
                "in_melds": in_meld,
                "is_furiten": wt in self_set,
                "wait_types": wks,
                "wait_type_cn": wk_cn,
                "wait_label": wk_label,
                "split_hint": split_txt,
                "ron_score": ron_sc.to_dict(),
                "tsumo_score": tsumo_sc.to_dict(),
                "riichi_ron_score": riichi_ron_sc.to_dict() if riichi_ron_sc else None,
                "is_katagari_bad": False,
                "tanyao_ok": all(sim_all[t] == 0 for t in TERMINALS_AND_HONORS),
            }
        )

    is_katagari = any_ron_yaku and any_ron_no_yaku
    for d in details:
        if is_katagari and not d["ron_score"]["has_yaku"]:
            d["is_katagari_bad"] = True

    # 归纳整体听牌形名称
    n_waits = len(details)
    if n_waits == 0:
        shape_label = "非听牌"
    elif "kokushi13" in all_wait_kinds:
        shape_label = "国士十三面"
    elif "kokushi" in all_wait_kinds:
        shape_label = "国士单骑"
    elif n_waits == 1:
        shape_label = details[0]["wait_label"]
    elif n_waits == 2:
        if all_wait_kinds == {"ryanmen"}:
            shape_label = "两面听"
        elif all_wait_kinds == {"shanpon"}:
            shape_label = "双碰(对倒)"
        else:
            shape_label = "复合两面听"
    else:
        shape_label = f"多面听({n_waits}面)"

    katagari_warning = ""
    if is_katagari:
        ok_codes = [d["cn"] for d in details if d["ron_score"]["has_yaku"]]
        bad_codes = [d["cn"] for d in details if not d["ron_score"]["has_yaku"]]
        katagari_warning = (
            f"片和注意：胡 {'/'.join(ok_codes)} 有役，但胡 {'/'.join(bad_codes)} 默听/副露无役！"
            + ("（门清可立直解决）" if is_closed else "（副露不可胡无役牌）")
        )
    elif not any_ron_yaku and details:
        katagari_warning = (
            "门清无役：默听荣和无役，建议立直或靠自摸/改良转役！"
            if is_closed
            else "⚠ 当前副露无役：需调整牌型凑断幺/役牌/混一色！"
        )

    return {
        "shape_label": shape_label,
        "is_katagari": is_katagari,
        "all_no_yaku_damaten": (len(details) > 0 and not any_ron_yaku),
        "katagari_warning": katagari_warning,
        "total_remaining": sum(d["remaining"] for d in details),
        "details": details,
    }


def _count_connected_ranks(suit_sub: List[int]) -> int:
    return sum(1 for c in suit_sub if c > 0)


def _best_three_suit_sanshoku(counts: List[int]) -> Tuple[int, int, str]:
    """返回 (最佳起始数字1..7, 最大匹配数0..9, 提示语)."""
    best_r = 0
    best_score = -1
    best_desc = ""
    for r in range(7):
        hits = 0
        suit_parts = []
        for s_idx, s_char in enumerate(("m", "p", "s")):
            off = s_idx * 9 + r
            sub = [1 if counts[off + k] > 0 else 0 for k in range(3)]
            sc = sum(sub)
            hits += sc
            if sc > 0:
                have = "".join(str(r + k + 1) for k in range(3) if sub[k])
                suit_parts.append(f"{have}{s_char}")
        if hits > best_score:
            best_score = hits
            best_r = r
            best_desc = f"{r+1}{r+2}{r+3}三色 ({'/'.join(suit_parts)})"
    return best_r + 1, best_score, best_desc


def _best_ittsuu(counts: List[int]) -> Tuple[str, int, List[str]]:
    best_s = "m"
    best_cnt = -1
    best_missing: List[str] = []
    for s_idx, s_char in enumerate(("m", "p", "s")):
        off = s_idx * 9
        present = [i + 1 for i in range(9) if counts[off + i] > 0]
        if len(present) > best_cnt:
            best_cnt = len(present)
            best_s = s_char
            best_missing = [f"{i + 1}{s_char}" for i in range(9) if counts[off + i] == 0]
    return best_s, best_cnt, best_missing


def _count_yaochu_group_tiles(counts: List[int]) -> Tuple[int, int]:
    """返回 (可参与混全带幺九的牌数, 可参与纯全带幺九的牌数)."""
    honors = sum(counts[27:34])
    j_tiles = 0
    for s_idx in range(3):
        off = s_idx * 9
        for i in (0, 1, 2, 6, 7, 8):
            j_tiles += counts[off + i]
    return j_tiles + honors, j_tiles


def _count_duplicate_proto_sequences(counts: List[int]) -> Tuple[int, List[str]]:
    """估算一杯口/二杯口倾向：找出同花色有重复的连张组。"""
    dup_sets = 0
    notes: List[str] = []
    for s_idx, s_char in enumerate(("m", "p", "s")):
        off = s_idx * 9
        for r in range(7):
            c0, c1, c2 = counts[off + r], counts[off + r + 1], counts[off + r + 2]
            if c0 >= 2 and c1 >= 2 and c2 >= 2:
                dup_sets += 1
                notes.append(f"{r+1}{r+2}{r+3}{s_char}×2")
            elif (int(c0 >= 2) + int(c1 >= 2) + int(c2 >= 2)) >= 2 and (c0 >= 1 and c1 >= 1 and c2 >= 1):
                notes.append(f"{r+1}{r+2}{r+3}{s_char}胚")
    return dup_sets, notes[:3]


def analyze_yaku_directions(state: GameState) -> List[Dict[str, Any]]:
    """
    分析当前手牌（13 或 14 张，含副露与场风/自风）可做的全部主流牌型，
    按【最接近 / 可行性最高】排序返回，明确给出：进度%、还差什么、要留什么、别留什么。
    """
    total = list(state.hand_counts)
    locked_tiles: List[int] = []
    has_open_chi = False
    for m in state.melds:
        if m.kind == "chi":
            has_open_chi = True
        for t in m.tiles:
            total[t] += 1
            locked_tiles.append(t)
    locked_has_yaochu = any(_is_terminal_or_honor(t) for t in locked_tiles)
    locked_has_honor = any(t >= 27 for t in locked_tiles)
    locked_suits = {t // 9 for t in locked_tiles if t < 27}
    locked_has_simple_only_meld = any(
        len(m.tiles) >= 3 and all(not _is_terminal_or_honor(t) for t in m.tiles)
        for m in state.melds
    )
    hand_total = max(1, sum(total))
    open_melds = state.open_meld_count
    is_closed = open_melds == 0
    confirmed_self_meld_tiles = sum(len(m.tiles) for m in state.melds)
    self_melds_incomplete = open_melds > 0 and confirmed_self_meld_tiles < 3 * open_melds
    visible = state.visible_counts()

    items: List[Dict[str, Any]] = []

    def _add(
        yid: str,
        name: str,
        han_text: str,
        progress: int,
        missing: int,
        menzen_only: bool,
        status: str,
        hint: str,
        avoid_tiles: Optional[List[str]] = None,
        keep_tiles: Optional[List[str]] = None,
        priority_boost: float = 0.0,
    ) -> None:
        # 绝不建议切掉已经锁死在副露里的牌！
        filtered_avoid = [
            c for c in (avoid_tiles or [])
            if state.hand_counts[code_to_tile(c)[0]] > 0
        ]
        items.append(
            {
                "id": yid,
                "name": name,
                "han_text": han_text,
                "progress": max(0, min(100, int(progress))),
                "missing": max(0, int(missing)),
                "menzen_only": menzen_only,
                "status": status,  # "ready" | "near" | "possible" | "far"
                "hint": hint,
                "avoid_tiles": filtered_avoid,
                "keep_tiles": keep_tiles or [],
                "_rank": min(120.0, progress + priority_boost),
            }
        )

    # 1. 断幺九（若副露已含幺九/字牌，如碰了东，则断幺九已彻底绝望，绝不再误推！）
    bad_th = [t for t in TERMINALS_AND_HONORS if total[t] > 0]
    bad_cnt = sum(total[t] for t in bad_th)
    bad_hand_codes = [tile_to_code(t) for t in TERMINALS_AND_HONORS if state.hand_counts[t] > 0]
    if not locked_has_yaochu:
        if bad_cnt == 0:
            if self_melds_incomplete:
                _add(
                    "tanyao",
                    "断幺九(待核对)",
                    "1番·可鸣",
                    55,
                    0,
                    False,
                    "possible",
                    "立牌全为 2~8，但尚有未识别的自家副露牌；若副露含 1/9/字牌则不能做断幺九！",
                    priority_boost=-18.0,
                )
            else:
                _add(
                    "tanyao",
                    "断幺九",
                    "1番·可鸣",
                    100,
                    0,
                    False,
                    "ready",
                    "全为 2~8 中张，可吃碰加快！注意听牌别被 1/9 边张破断幺（片和无役）。",
                    priority_boost=12.0,
                )
        elif bad_cnt <= 4:
            prog = int(round((hand_total - bad_cnt) * 100 / hand_total))
            if self_melds_incomplete:
                _add(
                    "tanyao",
                    "断幺九(待核对)",
                    "1番·可鸣",
                    min(prog, 55),
                    bad_cnt,
                    False,
                    "possible",
                    f"立牌需切 {bad_cnt} 张幺九/字牌 ({' '.join(bad_hand_codes[:5])})；且尚有未识别副露牌，若含 1/9/字牌则无法断幺。",
                    avoid_tiles=bad_hand_codes,
                    priority_boost=-18.0,
                )
            else:
                _add(
                    "tanyao",
                    "断幺九",
                    "1番·可鸣",
                    prog,
                    bad_cnt,
                    False,
                    "near" if bad_cnt <= 2 else "possible",
                    f"切掉 {bad_cnt} 张幺九/字牌 ({' '.join(bad_hand_codes[:5])}) 即可达成断幺。",
                    avoid_tiles=bad_hand_codes,
                    priority_boost=6.0 if bad_cnt <= 2 else 0.0,
                )

    # 2. 役牌（白/发/中、场风、自风）
    yakuhai_candidates: List[int] = []
    for tid in (31, 32, 33, state.round_wind, state.seat_wind):
        if tid not in yakuhai_candidates:
            yakuhai_candidates.append(tid)
    for tid in yakuhai_candidates:
        cnt = total[tid]
        if cnt == 0:
            continue
        rem = max(0, 4 - visible[tid])
        tag = "连风2番" if (tid == state.round_wind and tid == state.seat_wind) else "1番·可碰"
        cn = tile_to_cn(tid)
        code = tile_to_code(tid)
        if cnt >= 3:
            _add(
                f"yakuhai_{code}",
                f"役牌·{cn}",
                tag,
                100,
                0,
                False,
                "ready",
                f"已成 {cn} 刻子，已确定有役！可放心吃碰提速。",
                keep_tiles=[code],
                priority_boost=14.0,
            )
        elif cnt == 2:
            _add(
                f"yakuhai_{code}",
                f"役牌·{cn}",
                tag,
                72 if rem > 0 else 28,
                1,
                False,
                "near" if rem > 0 else "far",
                f"{cn} 已有对子，场剩 {rem} 枚" + ("，碰出即确定有役！" if rem > 0 else "（已枯，难成刻子）"),
                keep_tiles=[code],
                priority_boost=8.0 if rem > 0 else -20.0,
            )
        elif cnt == 1 and rem >= 2:
            _add(
                f"yakuhai_{code}",
                f"役牌·{cn}",
                tag,
                32,
                2,
                False,
                "possible",
                f"手里有孤张 {cn}（场剩 {rem} 枚），若不急拆可留意叠对。",
                keep_tiles=[code],
                priority_boost=-10.0,
            )

    # 3. 门清相关（平和 / 一杯口 / 七对子 / 国士）
    if is_closed:
        honors_and_terms = sum(total[t] for t in TERMINALS_AND_HONORS)
        triplets = sum(1 for c in total if c >= 3)
        if triplets == 0 and honors_and_terms <= 3:
            has_yakuhai_pair = any(
                total[t] >= 2 for t in (31, 32, 33, state.round_wind, state.seat_wind)
            )
            p_prog = 78 if (not has_yakuhai_pair and bad_cnt <= 2) else 56
            _add(
                "pinfu",
                "平和",
                "1番·门清",
                p_prog,
                1 if p_prog >= 70 else 2,
                True,
                "near" if p_prog >= 70 else "possible",
                "保持门清、全顺子、非役牌雀头，听两面即可 +1 番（常与立直/断幺叠加）。",
                avoid_tiles=[tile_to_code(t) for t in (31, 32, 33, state.round_wind, state.seat_wind) if total[t] >= 2],
                priority_boost=4.0,
            )

        pairs = sum(1 for c in total if c >= 2)
        unique_cnt = sum(1 for c in total if c >= 1)
        if pairs >= 3:
            missing_pairs = max(0, 7 - pairs) + max(0, 7 - unique_cnt)
            prog = min(100, int(round(pairs * 100 / 7)))
            _add(
                "chiitoitsu",
                "七对子",
                "2番·门清",
                prog,
                missing_pairs,
                True,
                "ready" if missing_pairs == 0 else ("near" if pairs >= 5 else "possible"),
                f"已有 {pairs} 对，还差 {missing_pairs} 张成 7 对（固定 25 符，适合高价默听或字牌单骑）。",
                keep_tiles=[tile_to_code(t) for t in range(34) if total[t] >= 2],
                priority_boost=4.0 if pairs >= 4 else 0.0,
            )

        dup_sets, dup_notes = _count_duplicate_proto_sequences(total)
        if dup_sets >= 2:
            _add(
                "ryanpeikou",
                "二杯口",
                "3番·门清",
                95,
                0,
                True,
                "ready",
                f"已成两组双顺 ({', '.join(dup_notes)})，门清 3 番！",
                priority_boost=10.0,
            )
        elif dup_sets == 1:
            _add(
                "iipeikou",
                "一杯口",
                "1番·门清",
                92,
                0,
                True,
                "ready",
                f"已成相同顺子对 ({', '.join(dup_notes)})，保持门清稳赚 1 番。",
                priority_boost=6.0,
            )
        elif dup_notes:
            _add(
                "iipeikou",
                "一杯口",
                "1番·门清",
                64,
                1,
                True,
                "possible",
                f"已出现连牌胚形 ({', '.join(dup_notes)})，补齐同花色即可凑一杯口。",
            )

        # 国士无双（仅在幺九 >= 8 种时提醒）
        ym_uniq = sum(1 for t in TERMINALS_AND_HONORS if total[t] >= 1)
        ym_pair = any(total[t] >= 2 for t in TERMINALS_AND_HONORS)
        if ym_uniq >= 7:
            miss_k = 13 - ym_uniq - (1 if ym_pair else 0)
            missing_list = [tile_to_code(t) for t in TERMINALS_AND_HONORS if total[t] == 0]
            _add(
                "kokushi",
                "国士无双",
                "役满·门清",
                int(round((ym_uniq + (1 if ym_pair else 0)) * 100 / 14)),
                miss_k,
                True,
                "near" if ym_uniq >= 10 else "possible",
                f"已有 {ym_uniq}/13 种幺九" + ("（已有雀头）" if ym_pair else "（还缺雀头）") + f"，缺: {' '.join(missing_list[:6])}",
                priority_boost=10.0 if ym_uniq >= 10 else 0.0,
            )

    # 4. 混一色 / 清一色（检查副露锁色：已副露两色则混/清一色都不可能；副露含字牌则清一色不可能）
    honor_sum = sum(total[27:34])
    best_suit_idx = max(range(3), key=lambda i: sum(total[i * 9 : i * 9 + 9]))
    s_off = best_suit_idx * 9
    s_char = OFFSET_SUITS[best_suit_idx]
    s_cn = _SUIT_CN[s_char]
    suit_sum = sum(total[s_off : s_off + 9])
    other_suits = [t for t in range(27) if (t // 9) != best_suit_idx and state.hand_counts[t] > 0]
    other_cnt = sum(state.hand_counts[t] for t in other_suits)
    hon_possible = len(locked_suits) <= 1 and (not locked_suits or best_suit_idx in locked_suits)
    if hon_possible and suit_sum + honor_sum >= max(9, hand_total - 4):
        prog_h = int(round((suit_sum + honor_sum) * 100 / hand_total))
        inc_note = "（尚有未识别副露牌，需核对花色）" if self_melds_incomplete else ""
        h_status = "possible" if self_melds_incomplete else ("ready" if other_cnt == 0 and honor_sum > 0 else ("near" if other_cnt <= 2 else "possible"))
        _add(
            "honitsu",
            f"混一色({s_cn})" + ("(待核对)" if self_melds_incomplete else ""),
            "门清3/副露2",
            min(prog_h, 55) if self_melds_incomplete else prog_h,
            other_cnt,
            False,
            h_status,
            (f"已达成{s_cn}混一色！全清余色可转清一色。" if other_cnt == 0 else f"已有 {suit_sum} 张{s_cn} + {honor_sum} 张字牌，清掉 {other_cnt} 张杂色 ({' '.join(tile_to_code(t) for t in other_suits[:4])}) 即成混一色。") + inc_note,
            avoid_tiles=[tile_to_code(t) for t in other_suits],
            priority_boost=(-10.0 if self_melds_incomplete else (6.0 if other_cnt <= 2 else 0.0)),
        )
    if hon_possible and not locked_has_honor and suit_sum >= max(9, hand_total - 4):
        non_suit = [t for t in range(34) if not (s_off <= t < s_off + 9) and state.hand_counts[t] > 0]
        ns_cnt = sum(state.hand_counts[t] for t in non_suit)
        inc_note = "（尚有未识别副露牌，需核对花色）" if self_melds_incomplete else ""
        c_status = "possible" if self_melds_incomplete else ("ready" if ns_cnt == 0 else ("near" if ns_cnt <= 2 else "possible"))
        _add(
            "chinitsu",
            f"清一色({s_cn})" + ("(待核对)" if self_melds_incomplete else ""),
            "门清6/副露5",
            min(int(round(suit_sum * 100 / hand_total)), 55) if self_melds_incomplete else int(round(suit_sum * 100 / hand_total)),
            ns_cnt,
            False,
            c_status,
            f"已有 {suit_sum} 张{s_cn}，距清一色还差清理 {ns_cnt} 张。" + inc_note,
            avoid_tiles=[tile_to_code(t) for t in non_suit],
            priority_boost=(-12.0 if self_melds_incomplete else (4.0 if ns_cnt <= 2 else -2.0)),
        )

    # 5. 三色同顺
    ss_rank, ss_hits, ss_desc = _best_three_suit_sanshoku(total)
    if ss_hits >= 6:
        _add(
            "sanshoku",
            "三色同顺",
            "门清2/副露1",
            int(round(ss_hits * 100 / 9)),
            9 - ss_hits,
            False,
            "ready" if ss_hits == 9 else ("near" if ss_hits >= 7 else "possible"),
            f"最接近 {ss_desc}，凑齐 3 花色同顺（共缺 {9 - ss_hits} 种位置）。",
        )

    # 6. 一气通贯
    it_s, it_cnt, it_miss = _best_ittsuu(total)
    if it_cnt >= 6:
        _add(
            "ittsuu",
            f"一气通贯({_SUIT_CN[it_s]})",
            "门清2/副露1",
            int(round(it_cnt * 100 / 9)),
            len(it_miss),
            False,
            "ready" if it_cnt == 9 else ("near" if it_cnt >= 7 else "possible"),
            f"{_SUIT_CN[it_s]}已有 {it_cnt}/9 种" + (f"，缺 {' '.join(it_miss)}" if it_miss else "（已齐 1~9！）"),
        )

    # 7. 对对和 / 三暗刻 / 小三元（若已副露吃顺子，对对和不可能！）
    trip_cnt = sum(1 for c in total if c >= 3)
    pair_plus = sum(1 for c in total if c >= 2)
    if (not has_open_chi) and (trip_cnt >= 2 or (pair_plus >= 4 and not is_closed)):
        prog_tt = min(100, int(round((trip_cnt * 2 + (pair_plus - trip_cnt)) * 100 / 8)))
        _add(
            "toitoi",
            "对对和",
            "2番·可碰",
            prog_tt,
            max(0, 4 - trip_cnt),
            False,
            "ready" if trip_cnt >= 4 else ("near" if trip_cnt >= 3 or (trip_cnt >= 2 and pair_plus >= 4) else "possible"),
            f"已有 {trip_cnt} 刻子 + {pair_plus - trip_cnt} 对子，适合碰牌冲对对和。",
        )
    if trip_cnt >= 2 and is_closed:
        _add(
            "sanankou",
            "三暗刻",
            "2番·可鸣*",
            min(100, int(round(trip_cnt * 100 / 3))),
            max(0, 3 - trip_cnt),
            False,
            "ready" if trip_cnt >= 3 else "possible",
            f"手牌已有 {trip_cnt} 组暗刻（注意：荣和完成第 3 组对倒时不算暗刻，需自摸！）。",
        )

    dragon_cnt = sum(total[t] for t in DRAGONS)
    if dragon_cnt >= 5:
        _add(
            "shousangen",
            "小三元/大三元",
            "2番/役满",
            min(100, int(round(dragon_cnt * 100 / 8))),
            max(0, 8 - dragon_cnt),
            False,
            "near" if dragon_cnt >= 6 else "possible",
            f"白/发/中 合计已有 {dragon_cnt} 张，留意碰齐三元牌。",
            keep_tiles=["5z", "6z", "7z"],
        )

    # 8. 混全带幺九 / 纯全带幺九 / 混老头（若副露含纯中张面子则均不可能！）
    ch_cnt, jn_cnt = _count_yaochu_group_tiles(total)
    th_cnt = sum(total[t] for t in TERMINALS_AND_HONORS)
    if (not has_open_chi) and (not locked_has_simple_only_meld) and th_cnt >= 9:
        _add(
            "honroutou",
            "混老头",
            "2番·可碰",
            int(round(th_cnt * 100 / hand_total)),
            hand_total - th_cnt,
            False,
            "near" if th_cnt >= hand_total - 2 else "possible",
            f"已有 {th_cnt} 张幺九/字牌，可结合对对和或七对子。",
        )
    elif (not locked_has_simple_only_meld) and ch_cnt >= max(10, hand_total - 2):
        _add(
            "chanta",
            "混全带幺九" if honor_sum > 0 else "纯全带幺九",
            ("门清2/副露1" if honor_sum > 0 else "门清3/副露2"),
            int(round(ch_cnt * 100 / hand_total)),
            hand_total - ch_cnt,
            False,
            "possible",
            "每组面子和雀头都带幺九/字牌（4/5/6 中张过多时慎追）。",
        )

    # 9. 宝牌提示（不是役，但影响打点！）
    dora_cnt = sum(total[d] for d in state.dora_tiles if 0 <= d < 34) + len(state.aka_in_hand)
    if dora_cnt > 0:
        _add(
            "dora_reminder",
            f"当前宝牌 ×{dora_cnt}",
            f"+{dora_cnt}番(非役)",
            min(100, dora_cnt * 30),
            0,
            False,
            "ready",
            f"手里已含宝牌/赤五共 {dora_cnt} 枚！提醒：宝牌不算役，只要凑出任意 1 番真实役（如断幺/立直/役牌）就大赚。",
            priority_boost=2.0,
        )

    items.sort(key=lambda x: (-x["_rank"], x["missing"], x["name"]))
    for it in items:
        it.pop("_rank", None)
    return items[:7]


def get_learning_reference() -> Dict[str, Any]:
    """返回内置的日麻算番、符数速记、常见役种与实战误区学习手册数据。"""
    yaku_guide = [
        {"id": "riichi", "han": "1番", "name": "立直", "open": "仅门清", "rule": "门清听牌宣布立直并放 1000 点棒", "tip": "不知该不该立直？非振听两面听牌绝大多数情况优先立直！"},
        {"id": "tsumo", "han": "1番", "name": "门前清自摸和", "open": "仅门清", "rule": "门清状态下自己摸到和牌", "tip": "吃碰过就不能靠自摸兜底做役，所以副露前务必先确认有役！"},
        {"id": "tanyao", "han": "1番", "name": "断幺九", "open": "可副露", "rule": "手牌全部为 2~8 的数牌（无 1/9/字）", "tip": "雀魂支持食断！最容易混用的速攻役，但听 1/4 等牌时别忘 1 是无役（片和）！"},
        {"id": "pinfu", "han": "1番", "name": "平和", "open": "仅门清", "rule": "门清 + 4顺子 + 非役牌雀头 + 两面听", "tip": "记忆口诀：门顺两无（门清、全顺、两面、无役牌头）。荣和固定30符，自摸固定20符！"},
        {"id": "iipeikou", "han": "1番", "name": "一杯口", "open": "仅门清", "rule": "门清且有两组完全相同的顺子（如 223344p）", "tip": "别随便把 223344p 拆成刻子或乱吃，它本身值 1 番。"},
        {"id": "yakuhai", "han": "1番", "name": "役牌（白/发/中/自风/场风）", "open": "可副露", "rule": "三元牌或自风/场风的刻子/杠子", "tip": "东场东家有一组东刻子直接算 2 番（连风牌）！客风刻子不算役。"},
        {"id": "chiitoitsu", "han": "2番", "name": "七对子", "open": "仅门清", "rule": "7 个不同的对子（4 张同牌不能算 2 对）", "tip": "固定 2 番 25 符！5 对以上时可留意字牌或绝张单骑。"},
        {"id": "sanshoku", "han": "2番/1番", "name": "三色同顺", "open": "副露降1番", "rule": "万筒索三种花色各有一组同数字顺子", "tip": "很香但别强追，拆掉两面去追三色往往会慢一手。"},
        {"id": "ittsuu", "han": "2番/1番", "name": "一气通贯", "open": "副露降1番", "rule": "同一种花色凑齐 123 + 456 + 789", "tip": "齐 7 张以上再顺势做，别为了 1/9 强留孤张。"},
        {"id": "toitoi", "han": "2番", "name": "对对和", "open": "可副露", "rule": "4 组面子全部是刻子/杠子", "tip": "对子≥4且已有役牌时可碰牌速攻，容易叠混一色或宝牌。"},
        {"id": "sanankou", "han": "2番", "name": "三暗刻", "open": "可副露*", "rule": "有 3 组暗刻（不靠荣和凑成的刻子）", "tip": "易错点：对倒荣和凑成的第 3 组算明刻，不算三暗刻！"},
        {"id": "chanta", "han": "2番/1番", "name": "混全带幺九", "open": "副露降1番", "rule": "所有面子和雀头都带 1/9 或字牌，至少含1顺子", "tip": "字牌和幺九多时顺便考虑，4/5/6多就果断放弃。"},
        {"id": "honroutou", "han": "2番", "name": "混老头", "open": "可副露", "rule": "全为 1/9/字牌（实必叠加对对和或七对子=4番）", "tip": "一旦达成至少 4 番起步，防守力也强。"},
        {"id": "shousangen", "han": "2番", "name": "小三元", "open": "可副露", "rule": "2 组三元刻子 + 1 组三元雀头（另计2番役牌=4番）", "tip": "自带 4 番起步，接近满贯！"},
        {"id": "honitsu", "han": "3番/2番", "name": "混一色", "open": "副露降1番", "rule": "一种数牌 + 字牌（可吃碰）", "tip": "同色+字牌≥10张时强烈推荐转混一色，打点高且好做。"},
        {"id": "junchan", "han": "3番/2番", "name": "纯全带幺九", "open": "副露降1番", "rule": "所有面子和雀头都带 1/9，不含字牌", "tip": "打点比混全高 1 番，副露后仍值 2 番。"},
        {"id": "ryanpeikou", "han": "3番", "name": "二杯口", "open": "仅门清", "rule": "门清且有两对相同顺子（优先于七对子计算）", "tip": "虽然看起来像七对，但它按 3 番+面子符计算，高出不少！"},
        {"id": "chinitsu", "han": "6番/5番", "name": "清一色", "open": "副露降1番", "rule": "全部是同一种花色的数牌（无字牌）", "tip": "注意多面听拆解！常出现 3~5 面复合听，提前数清剩余牌数。"},
        {"id": "kokushi", "han": "役满", "name": "国士无双", "open": "仅门清", "rule": "13 种幺九牌各 1 张 + 其中任意 1 张作对子", "tip": "配牌 9~10 种以上才考虑追，避免无谓弃胡好牌。"},
        {"id": "daisangen", "han": "役满", "name": "大三元", "open": "可副露", "rule": "白、发、中三组全部成刻/杠", "tip": "已副露两组三元时对手会死防第三组，注意早鸣或隐蔽。"},
        {"id": "suuankou", "han": "役满", "name": "四暗刻", "open": "仅门清", "rule": "4 组全部为暗刻（非单骑须自摸）", "tip": "对倒荣和只算三暗刻+对对和，单骑荣和则是四暗刻单骑！"},
    ]

    score_table = [
        {"tier": "1番", "f20": "—", "f25": "—", "f30": "子1000 / 亲1500", "f40": "子1300 / 亲2000", "f50": "子1600 / 亲2400"},
        {"tier": "2番", "f20": "自摸400-700 / 700all", "f25": "子1600 / 亲2400", "f30": "子2000 / 亲2900", "f40": "子2600 / 亲3900", "f50": "子3200 / 亲4800"},
        {"tier": "3番", "f20": "自摸700-1300 / 1300all", "f25": "子3200 / 亲4800", "f30": "子3900 / 亲5800", "f40": "子5200 / 亲7700", "f50": "子6400 / 亲9600"},
        {"tier": "4番", "f20": "自摸1300-2600 / 2600all", "f25": "子6400 / 亲9600", "f30": "子7700 / 亲11600", "f40": "满贯 8000 / 12000", "f50": "满贯 8000 / 12000"},
        {"tier": "5番 满贯", "f20": "子8000 / 亲12000", "f25": "子8000 / 亲12000", "f30": "子8000 / 亲12000", "f40": "子8000 / 亲12000", "f50": "子8000 / 亲12000"},
        {"tier": "6~7番 跳满", "f20": "子12000 / 亲18000", "f25": "—", "f30": "子12000 / 亲18000", "f40": "—", "f50": "—"},
        {"tier": "8~10番 倍满", "f20": "子16000 / 亲24000", "f25": "—", "f30": "子16000 / 亲24000", "f40": "—", "f50": "—"},
        {"tier": "11~12番 三倍满", "f20": "子24000 / 亲36000", "f25": "—", "f30": "子24000 / 亲36000", "f40": "—", "f50": "—"},
        {"tier": "13番+ 役满", "f20": "子32000 / 亲48000", "f25": "—", "f30": "子32000 / 亲48000", "f40": "—", "f50": "—"},
    ]

    common_mistakes = [
        {"title": "宝牌不算役", "desc": "手里 3 张宝牌 + 断幺没凑成，荣和直接「无役」不能胡。一定要先有真实 1 番役！"},
        {"title": "片和（部分待牌无役）", "desc": "例如 23p 搭子听 1p/4p 做断幺九，若 1p 上手就破了断幺（无立直/自摸就不能胡）。看清每一张待牌各自的役！"},
        {"title": "复合形/对倒数错剩余枚数", "desc": "手里有 4466p 对倒且同时连着 23p 时，很多牌同时被两张搭子共用或已在牌河见光。务必对照【残牌统计表】核对每张待牌实际剩几枚。"},
        {"title": "早早无役副露", "desc": "没有确定断幺/役牌/混一色前乱吃碰，会永久失去立直与门清自摸资格，速度未必更快却更容易无役卡死。"},
        {"title": "拆好形去留愚形（追求远役）", "desc": "AI 之所以常切掉看起来“有用的牌”，通常是因为留下了 4~8 枚进张更宽的两面或复合形（23456、3445 等），不要无缘无故退向听。"},
        {"title": "只看当前进张、不看两步好形", "desc": "两张切牌进张一样多时，AI 会比较进张后变成「两面听牌」的概率（期望听牌枚数），避免进到嵌张/边张。"},
        {"title": "振听规则记不清", "desc": "你听 1s/4s，只要自己牌河打过 1s，连 4s 也不能荣和（只能自摸）！切牌前先瞄一眼自己的牌河。"},
        {"title": "符数速记口诀", "desc": "记住 3 个常用数就够实战用：七对=25符；平和自摸=20符 / 平和荣和=30符；其他无暗刻常规手=30或40符。"},
    ]

    return {
        "yaku_guide": yaku_guide,
        "score_table": score_table,
        "common_mistakes": common_mistakes,
    }
