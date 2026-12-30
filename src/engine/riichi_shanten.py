"""日本立直麻将向听数 (Shanten) 与牌效何切引擎 (纯 Python 实现)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from src.engine.base import DiscardAdvice, MahjongEngine
from src.engine.yaku_analyzer import (
    analyze_waits_detail,
    analyze_yaku_directions,
    score_winning_hand,
)
from src.state import GameState, Meld
from src.tiles import TERMINALS_AND_HONORS, tile_to_cn, tile_to_code

_AKA_BY_TILE_ID = {4: "0m", 13: "0p", 22: "0s"}


def _are_self_melds_incomplete(melds: List[Meld], open_meld_count: int) -> bool:
    return open_meld_count > 0 and sum(len(m.tiles) for m in melds) < 3 * open_meld_count


def _calc_open_yaku_viability(
    hand_after: List[int],
    melds: List[Meld],
    visible: List[int],
    round_wind: int,
    seat_wind: int,
    self_melds_incomplete: bool,
) -> Tuple[bool, bool]:
    """
    评估副露手在断幺九之外是否存在“已确定役”或“仍可行的役种路线”。
    返回 (has_confirmed_non_tanyao_yaku, has_viable_non_tanyao_route)。
    """
    all_tiles = list(hand_after)
    for m in melds:
        for t in m.tiles:
            all_tiles[t] += 1
    yakuhai_ids = {31, 32, 33, round_wind, seat_wind}
    for tid in yakuhai_ids:
        if all_tiles[tid] >= 3:
            return True, True

    locked_suits = {t // 9 for m in melds for t in m.tiles if t < 27}
    if not self_melds_incomplete:
        suit_totals = [sum(all_tiles[0:9]), sum(all_tiles[9:18]), sum(all_tiles[18:27])]
        if sum(1 for c in suit_totals if c > 0) == 1:
            return True, True

    # 活役牌对子（场外尚有可碰枚数）
    for tid in yakuhai_ids:
        if hand_after[tid] == 2 and (4 - visible[tid]) > 0:
            return False, True

    # 接近混一色/清一色（副露锁色不超过 1 色，且手牌杂色数牌 <= 2 张）
    if len(locked_suits) <= 1:
        allowed_suits = list(locked_suits) if locked_suits else [0, 1, 2]
        min_off_suit = min(
            sum(hand_after[t] for t in range(27) if (t // 9) != s_idx)
            for s_idx in allowed_suits
        )
        if min_off_suit <= 2:
            return False, True

    # 接近对对和（未吃顺子且手牌对子/刻子数足够）
    if not any(m.kind == "chi" for m in melds):
        pairs_or_trips = sum(1 for c in hand_after if c >= 2)
        if pairs_or_trips >= max(2, 4 - len(melds)):
            return False, True

    return False, False


@dataclass
class WaitingHandInfo:
    """3n+1 等待摸牌状态下的向听与进张/听牌信息。"""

    shanten: int
    ukeire_count: int
    ukeire_tiles: List[int] = field(default_factory=list)
    tile_remaining: List[Tuple[int, int]] = field(default_factory=list)
    is_tenpai: bool = False
    is_furiten: bool = False
    summary: str = ""
    wait_detail: Dict[str, Any] = field(default_factory=dict)
    yaku_directions: List[Dict[str, Any]] = field(default_factory=list)


def calc_shanten_chiitoitsu(counts: List[int]) -> int:
    """七对子向听数 (仅门清有效)。"""
    pairs = 0
    unique = 0
    for c in counts:
        if c >= 1:
            unique += 1
        if c >= 2:
            pairs += 1
    shanten = 6 - pairs
    if unique < 7:
        shanten += 7 - unique
    return shanten


def calc_shanten_kokushi(counts: List[int]) -> int:
    """国士无双向听数 (仅门清有效)。"""
    unique_terminals = 0
    has_pair = False
    for t in TERMINALS_AND_HONORS:
        if counts[t] >= 1:
            unique_terminals += 1
            if counts[t] >= 2:
                has_pair = True
    return 13 - unique_terminals - (1 if has_pair else 0)


@lru_cache(maxsize=65536)
def _calc_suit_blocks(suit_counts_tuple: Tuple[int, ...]) -> Tuple[Tuple[int, int], ...]:
    """
    计算单个花色 (9张数牌) 所有帕累托最优的 (面子数, 搭子数) 组合。
    使用 LRU 缓存 + 回溯剪枝，大幅加速两步牌效前瞻与批量何切评估。
    """
    suit_counts = list(suit_counts_tuple)
    best_by_melds = [-1] * 5  # best_by_melds[m] = 该面子数下的最大搭子数

    def dfs(idx: int, melds: int, taatsu: int) -> None:
        while idx < 9 and suit_counts[idx] == 0:
            idx += 1
        if idx == 9:
            if taatsu > best_by_melds[melds]:
                best_by_melds[melds] = taatsu
            return

        # 1. 刻子
        if suit_counts[idx] >= 3:
            suit_counts[idx] -= 3
            dfs(idx, melds + 1, taatsu)
            suit_counts[idx] += 3

        # 2. 顺子
        if (
            idx <= 6
            and suit_counts[idx] >= 1
            and suit_counts[idx + 1] >= 1
            and suit_counts[idx + 2] >= 1
        ):
            suit_counts[idx] -= 1
            suit_counts[idx + 1] -= 1
            suit_counts[idx + 2] -= 1
            dfs(idx, melds + 1, taatsu)
            suit_counts[idx] += 1
            suit_counts[idx + 1] += 1
            suit_counts[idx + 2] += 1

        # 3. 对子搭子
        if suit_counts[idx] >= 2:
            suit_counts[idx] -= 2
            dfs(idx, melds, taatsu + 1)
            suit_counts[idx] += 2

        # 4. 两面/边张搭子
        if idx <= 7 and suit_counts[idx] >= 1 and suit_counts[idx + 1] >= 1:
            suit_counts[idx] -= 1
            suit_counts[idx + 1] -= 1
            dfs(idx, melds, taatsu + 1)
            suit_counts[idx] += 1
            suit_counts[idx + 1] += 1

        # 5. 嵌张搭子
        if idx <= 6 and suit_counts[idx] >= 1 and suit_counts[idx + 2] >= 1:
            suit_counts[idx] -= 1
            suit_counts[idx + 2] -= 1
            dfs(idx, melds, taatsu + 1)
            suit_counts[idx] += 1
            suit_counts[idx + 2] += 1

        # 6. 跳过当前牌 (作为孤张)
        dfs(idx + 1, melds, taatsu)

    dfs(0, 0, 0)
    return tuple((m, t) for m, t in enumerate(best_by_melds) if t >= 0)


def _combine_suit_blocks(
    m_blocks: Tuple[Tuple[int, int], ...],
    p_blocks: Tuple[Tuple[int, int], ...],
    s_blocks: Tuple[Tuple[int, int], ...],
    base_melds: int,
    honor_taatsu: int,
    head_bonus: int,
) -> int:
    best_shanten = 8
    for mm, mt in m_blocks:
        bm1 = base_melds + mm
        bt1 = honor_taatsu + mt
        for pm, pt in p_blocks:
            bm2 = bm1 + pm
            bt2 = bt1 + pt
            for sm, st in s_blocks:
                total_melds = bm2 + sm
                total_taatsu = bt2 + st
                cap = 4 - total_melds
                eff_taatsu = total_taatsu if total_taatsu < cap else cap
                shanten = 8 - 2 * total_melds - eff_taatsu - head_bonus
                if shanten < best_shanten:
                    best_shanten = shanten
    return best_shanten


def _calc_standard_no_head(counts: List[int], open_melds: int, has_head: bool) -> int:
    """在已选定(或未选定)雀头后，计算一般形最小向听数。"""
    m_blocks = _calc_suit_blocks(tuple(counts[0:9]))
    p_blocks = _calc_suit_blocks(tuple(counts[9:18]))
    s_blocks = _calc_suit_blocks(tuple(counts[18:27]))

    honor_melds = 0
    honor_taatsu = 0
    for i in range(27, 34):
        c = counts[i]
        if c >= 3:
            honor_melds += 1
        elif c == 2:
            honor_taatsu += 1

    return _combine_suit_blocks(
        m_blocks, p_blocks, s_blocks, open_melds + honor_melds, honor_taatsu, 1 if has_head else 0
    )


def calc_shanten_standard(counts: List[int], open_melds: int = 0) -> int:
    """一般形 (4面子1雀头) 向听数。-1 表示和牌，0 表示听牌。"""
    m_blocks = _calc_suit_blocks(tuple(counts[0:9]))
    p_blocks = _calc_suit_blocks(tuple(counts[9:18]))
    s_blocks = _calc_suit_blocks(tuple(counts[18:27]))

    honor_melds = 0
    honor_taatsu = 0
    for i in range(27, 34):
        c = counts[i]
        if c >= 3:
            honor_melds += 1
        elif c == 2:
            honor_taatsu += 1

    base_melds = open_melds + honor_melds
    best = _combine_suit_blocks(m_blocks, p_blocks, s_blocks, base_melds, honor_taatsu, 0)

    # 仅重算雀头所在花色（或 O(1) 更新字牌刻子/对子计数），避免重复计算未变花色
    for s_idx in range(3):
        off = s_idx * 9
        suit_list = counts[off : off + 9]
        for r in range(9):
            if suit_list[r] >= 2:
                suit_list[r] -= 2
                nb = _calc_suit_blocks(tuple(suit_list))
                suit_list[r] += 2
                if s_idx == 0:
                    sc = _combine_suit_blocks(nb, p_blocks, s_blocks, base_melds, honor_taatsu, 1)
                elif s_idx == 1:
                    sc = _combine_suit_blocks(m_blocks, nb, s_blocks, base_melds, honor_taatsu, 1)
                else:
                    sc = _combine_suit_blocks(m_blocks, p_blocks, nb, base_melds, honor_taatsu, 1)
                if sc < best:
                    best = sc

    for i in range(27, 34):
        c = counts[i]
        if c >= 2:
            # 抽去2张作雀头：原4张->2张(刻子变对子), 原3张->1张(刻子消失), 原2张->0张(对子消失)
            if c == 4:
                nm, nt = base_melds - 1, honor_taatsu + 1
            elif c == 3:
                nm, nt = base_melds - 1, honor_taatsu
            else:
                nm, nt = base_melds, honor_taatsu - 1
            sc = _combine_suit_blocks(m_blocks, p_blocks, s_blocks, nm, nt, 1)
            if sc < best:
                best = sc
    return best


def calc_shanten(counts: List[int], open_melds: int = 0) -> int:
    """立直麻将综合向听数 (一般形 / 七对子 / 国士无双 取最小值)。"""
    best = calc_shanten_standard(counts, open_melds=open_melds)
    if open_melds == 0:
        best = min(best, calc_shanten_chiitoitsu(counts), calc_shanten_kokushi(counts))
    return best


def calc_ukeire(
    counts: List[int],
    visible_counts: List[int],
    open_melds: int = 0,
) -> Tuple[int, int, List[int]]:
    """
    计算 3n+1 手牌的当前向听数与有效进张 (Ukeire)。
    返回: (shanten, total_remaining_count, list_of_improving_tile_ids)
    """
    base_shanten = calc_shanten(counts, open_melds=open_melds)
    improving: List[int] = []
    total_rem = 0

    for t in range(34):
        rem = 4 - visible_counts[t]
        if rem <= 0:
            continue
        counts[t] += 1
        new_shanten = calc_shanten(counts, open_melds=open_melds)
        counts[t] -= 1
        if new_shanten < base_shanten:
            improving.append(t)
            total_rem += rem

    return base_shanten, total_rem, improving


def calc_all_tenpai_waits(counts: List[int], open_melds: int = 0) -> List[int]:
    """返回 3n+1 听牌手牌的全部理论待牌（含已被牌河见光的 0 枚枯张待牌，排除手里已有 4 张的牌）。"""
    waits: List[int] = []
    for t in range(34):
        if counts[t] >= 4:
            continue
        counts[t] += 1
        s = calc_shanten(counts, open_melds=open_melds)
        counts[t] -= 1
        if s == -1:
            waits.append(t)
    return waits


def analyze_waiting_hand(state: GameState) -> WaitingHandInfo:
    """分析 3n+1 等待摸牌状态的手牌向听、听牌/进张与振听提示（听牌时含已见光的枯张待牌明细）。"""
    hand = list(state.hand_counts)
    visible = state.visible_counts()
    open_melds = state.open_meld_count
    shanten, ukeire_cnt, ukeire_tiles = calc_ukeire(hand, visible, open_melds=open_melds)
    is_tenpai = shanten == 0
    all_wait_tiles = calc_all_tenpai_waits(hand, open_melds=open_melds) if is_tenpai else ukeire_tiles
    tile_remaining = [(t, max(0, 4 - visible[t])) for t in all_wait_tiles]
    self_discards = set(state.discards.get("self", []))
    is_furiten = is_tenpai and any(t in self_discards for t in all_wait_tiles)

    wait_detail: Dict[str, Any] = {}
    yaku_dirs = analyze_yaku_directions(state)
    if is_tenpai:
        wait_detail = analyze_waits_detail(state, all_wait_tiles)
        shape_lbl = wait_detail.get("shape_label", "")
        waits_parts = []
        for d in wait_detail.get("details", [])[:8]:
            if d["remaining"] == 0:
                flag = "枯"
            elif d.get("is_katagari_bad"):
                flag = "!"
            else:
                flag = ""
            waits_parts.append(f"{d['cn']}({d['remaining']}{flag})")
        waits = " ".join(waits_parts)
        if len(tile_remaining) > 8:
            waits += f" 等{len(tile_remaining)}种"
        if ukeire_cnt > 0:
            prefix = "振听！" if is_furiten else "听牌"
            shape_part = f"({shape_lbl})！" if (shape_lbl and not is_furiten) else (f"({shape_lbl}) " if shape_lbl else "！")
            kata_part = " · 片和注意" if wait_detail.get("is_katagari") else ""
            summary = f"{prefix}{shape_part}听 {waits} · 共 {ukeire_cnt} 枚{kata_part}"
        else:
            shape_part = f"({shape_lbl})" if shape_lbl else ""
            summary = f"听牌{shape_part}（所听牌均已见空" + (f"：{waits}" if waits else "") + "）"
    else:
        preview = " ".join(tile_to_code(t) for t in ukeire_tiles[:8])
        if len(ukeire_tiles) > 8:
            preview += f" 等{len(ukeire_tiles)}种"
        summary = f"{shanten}向听 · 进张 {len(ukeire_tiles)}种 {ukeire_cnt}枚" + (
            f" ({preview})" if preview else ""
        )

    return WaitingHandInfo(
        shanten=shanten,
        ukeire_count=ukeire_cnt,
        ukeire_tiles=all_wait_tiles if is_tenpai else ukeire_tiles,
        tile_remaining=tile_remaining,
        is_tenpai=is_tenpai,
        is_furiten=is_furiten,
        summary=summary,
        wait_detail=wait_detail,
        yaku_directions=yaku_dirs,
    )


def _discard_preference_bonus(
    hand_before: List[int],
    tile_id: int,
    round_wind: int,
    seat_wind: int,
) -> float:
    """
    向听与进张相同时的孤张/牌形微调偏好（区间 [0.0, 8.0]，严格小于 1 枚进张权重 10.0）：
    优先切 孤张客风 > 孤张幺九 > 孤张役牌 > 边张 2/8 > 3/7 > 4/5/6。
    """
    if tile_id >= 27:
        if hand_before[tile_id] >= 2:
            return 0.0
        if tile_id in (round_wind, seat_wind, 31, 32, 33):
            return 2.5
        return 7.5

    r = tile_id % 9
    if r in (0, 8):
        base = 6.5
    elif r in (1, 7):
        base = 2.4
    elif r in (2, 6):
        base = 1.0
    else:
        base = 0.0

    adj1 = (r >= 1 and hand_before[tile_id - 1] > 0) or (
        r <= 7 and hand_before[tile_id + 1] > 0
    )
    adj2 = (r >= 2 and hand_before[tile_id - 2] > 0) or (
        r <= 6 and hand_before[tile_id + 2] > 0
    )

    if hand_before[tile_id] >= 2:
        base *= 0.2
    elif adj1:
        base *= 0.15
    elif adj2:
        base *= 0.45

    return min(8.0, max(0.0, base))


def _calc_expected_tenpai_waits(
    hand_after_discard: List[int],
    visible_base: List[int],
    ukeire_tiles: List[int],
    ukeire_cnt: int,
    open_melds: int,
    tanyao_only: bool = False,
) -> float:
    """
    对于 1 向听手牌，计算两步前瞻的期望听牌枚数（区分好形两面 1 向听 vs 愚形嵌张 1 向听）。
    当 tanyao_only=True（副露仅能走断幺路线）时，过滤掉幺九/字牌的无效进张与无役听牌。
    """
    if ukeire_cnt <= 0 or not ukeire_tiles:
        return 0.0

    weighted_waits = 0.0
    hand_sim = list(hand_after_discard)
    vis_sim = list(visible_base)
    shanten_memo: Dict[Tuple[int, ...], int] = {}

    def _shanten_cached() -> int:
        key = tuple(hand_sim)
        val = shanten_memo.get(key)
        if val is None:
            val = calc_shanten(hand_sim, open_melds=open_melds)
            shanten_memo[key] = val
        return val

    for draw_t in ukeire_tiles:
        if tanyao_only and draw_t in TERMINALS_AND_HONORS:
            continue
        rem = 4 - visible_base[draw_t]
        if rem <= 0:
            continue
        hand_sim[draw_t] += 1
        vis_sim[draw_t] += 1

        best_waits = 0
        for d in range(34):
            if d == draw_t or hand_sim[d] <= 0:
                continue
            hand_sim[d] -= 1
            s2 = _shanten_cached()
            if s2 == 0:
                u2 = 0
                for wt in range(34):
                    if tanyao_only and wt in TERMINALS_AND_HONORS:
                        continue
                    w_rem = 4 - vis_sim[wt]
                    if w_rem <= 0:
                        continue
                    hand_sim[wt] += 1
                    if _shanten_cached() == -1:
                        u2 += w_rem
                    hand_sim[wt] -= 1
                if u2 > best_waits:
                    best_waits = u2
            hand_sim[d] += 1

        weighted_waits += rem * best_waits
        hand_sim[draw_t] -= 1
        vis_sim[draw_t] -= 1

    return weighted_waits / float(ukeire_cnt)


class RiichiHeqieEngine(MahjongEngine):
    """
    立直麻将牌效 + 基础场况启发式引擎。
    综合考虑:
      1. 切牌后向听数 (越低越好，-1 为直接自摸和牌)
      2. 有效进张枚数 (已扣除手牌、各家牌河、副露与宝牌指示牌)
      3. 1 向听两步好形前瞻（期望听牌枚数）
      4. 孤张/边张优先级微调（客风 > 幺九 > 役牌 > 2/8 > 3/7 > 中张）
      5. 宝牌/赤宝牌/役牌保留与断幺/振听/立直现物提示
    """

    def evaluate(self, state: GameState, top_k: int = 5) -> List[DiscardAdvice]:
        hand = list(state.hand_counts)
        open_melds = state.open_meld_count
        visible = state.visible_counts()
        dora_tiles = state.dora_tiles
        genbutsu = state.genbutsu_against_riichi()
        self_discards = set(state.discards.get("self", []))

        # 先检查当前手牌是否已经自摸和牌（副露手必须确认有役，避免 0 役假自摸）
        self_melds_incomplete = _are_self_melds_incomplete(state.melds, open_melds)
        meld_has_yaochu = any(t in TERMINALS_AND_HONORS for m in state.melds for t in m.tiles)
        current_shanten = calc_shanten(hand, open_melds=open_melds)
        if current_shanten == -1:
            has_valid_tsumo = open_melds == 0
            if not has_valid_tsumo:
                for wt in range(34):
                    if hand[wt] <= 0:
                        continue
                    sc = score_winning_hand(
                        hand,
                        wt,
                        melds=state.melds,
                        is_tsumo=True,
                        is_riichi=False,
                        round_wind=state.round_wind,
                        seat_wind=state.seat_wind,
                        dora_tiles=dora_tiles,
                        aka_count=len(state.aka_in_hand),
                    )
                    if sc.has_yaku:
                        has_valid_tsumo = True
                        break
            if has_valid_tsumo:
                return [
                    DiscardAdvice(
                        discard_tile=-1,
                        shanten_after=-1,
                        ukeire_count=0,
                        score=9999.0,
                        is_tsumo=True,
                        tags=["自摸和牌"],
                        reason="当前手牌已满足和牌形（确认有役即可和牌）",
                    )
                ]

        pair_count_before = sum(1 for c in hand if c >= 2)
        hand_dora_total = sum(hand[d] for d in dora_tiles if 0 <= d < 34) + len(state.aka_in_hand)
        tanyao_reachable = (
            open_melds > 0
            and (not meld_has_yaochu)
            and any(
                all((hand[t] - (1 if t == d else 0)) == 0 for t in TERMINALS_AND_HONORS)
                for d in range(34)
                if hand[d] > 0
            )
        )

        candidates: List[DiscardAdvice] = []
        for tile_id in range(34):
            if hand[tile_id] <= 0:
                continue

            hand[tile_id] -= 1
            shanten_after, ukeire_cnt, ukeire_tiles = calc_ukeire(
                hand, visible, open_melds=open_melds
            )
            std_after = calc_shanten_standard(hand, open_melds=open_melds) if shanten_after == 0 else shanten_after
            chi_after = calc_shanten_chiitoitsu(hand) if (shanten_after == 0 and open_melds == 0) else 9
            kok_after = calc_shanten_kokushi(hand) if (shanten_after == 0 and open_melds == 0) else 9
            yaochu_left = sum(hand[t] for t in TERMINALS_AND_HONORS)
            hand_has_yaochu_after = yaochu_left > 0
            is_tanyao = (
                (not meld_has_yaochu)
                and (not self_melds_incomplete)
                and (not hand_has_yaochu_after)
            )
            has_conf_other = False
            has_viable_other = False
            is_tanyao_only_open = False
            eff_ukeire_tiles = ukeire_tiles
            eff_ukeire_cnt = ukeire_cnt
            if open_melds > 0:
                has_conf_other, has_viable_other = _calc_open_yaku_viability(
                    hand,
                    state.melds,
                    visible,
                    state.round_wind,
                    state.seat_wind,
                    self_melds_incomplete,
                )
                is_tanyao_only_open = (
                    (not meld_has_yaochu)
                    and (not hand_has_yaochu_after)
                    and (not has_conf_other)
                    and ((not self_melds_incomplete) or (tanyao_reachable and not has_viable_other))
                )
                if is_tanyao_only_open and shanten_after >= 1:
                    eff_ukeire_tiles = [t for t in ukeire_tiles if t not in TERMINALS_AND_HONORS]
                    eff_ukeire_cnt = sum(max(0, 4 - visible[t]) for t in eff_ukeire_tiles)

            good_wait_score = 0.0
            avg_tenpai_waits = 0.0
            if shanten_after == 1 and eff_ukeire_cnt > 0:
                avg_tenpai_waits = _calc_expected_tenpai_waits(
                    hand,
                    visible,
                    eff_ukeire_tiles,
                    eff_ukeire_cnt,
                    open_melds,
                    tanyao_only=is_tanyao_only_open,
                )
                good_wait_score = avg_tenpai_waits * 1.6

            # 若切牌后直接听牌，预先分析每张待牌的听牌形、片和与无役情况
            wait_detail: Dict[str, Any] = {}
            wait_shape_label = ""
            is_katagari = False
            all_no_yaku_damaten = False
            all_waits_tanyao = False
            if shanten_after == 0:
                after_state = GameState(
                    hand_counts=list(hand),
                    aka_in_hand=list(state.aka_in_hand),
                    melds=list(state.melds),
                    opponent_melds=state.opponent_melds,
                    dora_indicators=list(state.dora_indicators),
                    discards=state.discards,
                    riichi_players=set(state.riichi_players),
                    round_wind=state.round_wind,
                    seat_wind=state.seat_wind,
                )
                # 如果刚好把唯一赤五切掉了，校正模拟副手牌里的赤五计数
                aka_c_tmp = _AKA_BY_TILE_ID.get(tile_id)
                if aka_c_tmp and aka_c_tmp in after_state.aka_in_hand and hand[tile_id] < after_state.aka_in_hand.count(aka_c_tmp):
                    after_state.aka_in_hand.remove(aka_c_tmp)
                all_wait_ts = calc_all_tenpai_waits(list(hand), open_melds=open_melds)
                wait_detail = analyze_waits_detail(after_state, all_wait_ts)
                wait_shape_label = str(wait_detail.get("shape_label", ""))
                is_katagari = bool(wait_detail.get("is_katagari"))
                all_no_yaku_damaten = bool(wait_detail.get("all_no_yaku_damaten"))
                if wait_detail.get("details"):
                    all_waits_tanyao = all(bool(wd.get("tanyao_ok")) for wd in wait_detail["details"])
                # 若含已被见空的 0 枚待牌也需纳入振听判定
                if all_wait_ts:
                    ukeire_tiles_for_furiten = all_wait_ts
                else:
                    ukeire_tiles_for_furiten = ukeire_tiles
            else:
                ukeire_tiles_for_furiten = ukeire_tiles

            hand[tile_id] += 1

            # 启发式综合评分：向听数权重最高，其次有效进张数、两步好形、微调偏好与场况
            score = -shanten_after * 1000.0 + ukeire_cnt * 10.0 + good_wait_score
            if is_tanyao_only_open and shanten_after >= 1:
                score -= (ukeire_cnt - eff_ukeire_cnt) * 10.0
            score += _discard_preference_bonus(
                hand, tile_id, state.round_wind, state.seat_wind
            )
            tags: List[str] = []
            is_aka_discard = False
            is_furiten = False

            # 副露手无其他役种路线时，严惩留下幺九/字牌导致“伪进张无役”
            if open_melds > 0 and shanten_after >= 1 and hand_has_yaochu_after and (not has_viable_other):
                if tanyao_reachable:
                    score -= 600.0 * yaochu_left
                    if "恐无役" not in tags:
                        tags.append("恐无役")
                elif not meld_has_yaochu:
                    score -= 90.0 * yaochu_left

            # 唯一雀头保护（防止为保留孤张幺九而拆掉手里唯一对子）
            if shanten_after >= 1 and hand[tile_id] == 2 and pair_count_before == 1:
                score -= 16.0
                tags.append("拆唯一雀头")

            # 赤宝牌保留/切出检测
            aka_code = _AKA_BY_TILE_ID.get(tile_id)
            if aka_code and aka_code in state.aka_in_hand:
                aka_cnt = state.aka_in_hand.count(aka_code)
                if hand[tile_id] <= aka_cnt:
                    score -= 18.0
                    is_aka_discard = True
                    tags.append("切赤宝牌")
                else:
                    tags.append("留赤五")

            # 宝牌保留惩罚（支持多枚宝牌指示牌叠加；副露断幺必切幺九宝牌时不惩罚）
            dora_mult = dora_tiles.count(tile_id)
            if dora_mult > 0:
                must_cut_for_open_tanyao = (
                    open_melds > 0
                    and (tile_id in TERMINALS_AND_HONORS)
                    and (not meld_has_yaochu)
                    and (not has_viable_other)
                )
                if must_cut_for_open_tanyao:
                    tags.append("切无役宝牌")
                else:
                    score -= 18.0 * dora_mult
                    tags.append("切宝牌")

            # 役牌保护（副露时对活役牌对子权重更高，避免丢掉唯一役种）
            if tile_id in (state.round_wind, state.seat_wind, 31, 32, 33) and hand[tile_id] >= 2:
                if open_melds > 0 and hand[tile_id] == 2 and (4 - visible[tile_id]) > 0 and (not is_tanyao):
                    score -= 45.0
                else:
                    score -= 16.0 if open_melds > 0 else 6.0
                tags.append("拆役牌")

            # 断幺九加分提示（听牌时严格核对每张待牌是否都保持断幺，避免把片和错标成纯断幺！）
            if shanten_after == 0 and wait_detail.get("details"):
                live_details = [d for d in wait_detail["details"] if d["remaining"] > 0]
                yaku_live_waits = sum(
                    d["remaining"] for d in live_details
                    if d["ron_score"]["has_yaku"] or d["tsumo_score"]["has_yaku"]
                )
                if all_waits_tanyao:
                    score += 3.0
                    tags.append("断幺")
                elif is_tanyao:
                    tags.append("片和断幺")
                if all_no_yaku_damaten or (open_melds > 0 and yaku_live_waits == 0):
                    if open_melds > 0:
                        if "副露无役" not in tags:
                            tags.append("副露无役")
                        if not self_melds_incomplete:
                            score -= 1200.0
                        elif tanyao_reachable and hand_has_yaochu_after:
                            score -= 1100.0
                        else:
                            score -= 40.0
                    else:
                        tags.append("默听无役")
                elif is_katagari:
                    tags.append("片和注意")
                    if open_melds > 0:
                        score -= (ukeire_cnt - yaku_live_waits) * 9.0 + 15.0

                # 听牌质量、期望打点番数与门清立直建议
                if live_details:
                    if any("ryanmen" in d.get("wait_types", []) for d in live_details) or len(live_details) >= 3:
                        score += 6.0
                    elif len(live_details) == 2 and all(
                        "shanpon" in d.get("wait_types", []) for d in live_details
                    ):
                        score += 3.5
                    if any(
                        (d["tile_id"] in TERMINALS_AND_HONORS)
                        and any(wt in ("shanpon", "tanki") for wt in d.get("wait_types", []))
                        for d in live_details
                    ):
                        score += 4.5

                    han_w_sum = 0.0
                    han_rem_sum = 0
                    for d in live_details:
                        sc_ref = d["riichi_ron_score"] if (open_melds == 0 and d.get("riichi_ron_score")) else d["ron_score"]
                        if sc_ref and sc_ref.get("has_yaku"):
                            han_w_sum += d["remaining"] * float(sc_ref.get("han", 0))
                            han_rem_sum += d["remaining"]
                    if han_rem_sum > 0:
                        avg_han = han_w_sum / float(han_rem_sum)
                        if avg_han > 1.0:
                            score += min(36.0, (avg_han - 1.0) * 10.0)
            elif is_tanyao:
                if open_melds > 0:
                    score += 30.0
                elif shanten_after <= 2:
                    score += 40.0 if hand_dora_total >= 1 else 22.0
                else:
                    score += 10.0
                tags.append("断幺")

            # 立直现物安全标注
            if tile_id in genbutsu:
                tags.append("立直现物")
                if shanten_after >= 2:
                    score += 8.0

            # 听牌状态特殊标签、振听检查、立直建议与全局枯张惩罚
            if shanten_after == 0:
                if ukeire_cnt == 0:
                    score -= 40.0
                    tags.insert(0, "枯张听牌")
                is_furiten = any(w in self_discards for w in ukeire_tiles_for_furiten)
                if is_furiten:
                    score -= 25.0
                    tags.insert(0, "振听")
                elif open_melds == 0 and ukeire_cnt > 0 and wait_detail.get("details"):
                    live_details = [d for d in wait_detail["details"] if d["remaining"] > 0]
                    if live_details:
                        min_damaten_han = min(
                            (d["ron_score"]["han"] if d["ron_score"]["has_yaku"] else 0)
                            for d in live_details
                        )
                        if all_no_yaku_damaten or is_katagari or min_damaten_han < 4:
                            tags.append("建议立直")
                        else:
                            tags.append("可默听/立直")
                if kok_after == 0:
                    tags.insert(0, "国士听牌")
                elif chi_after == 0 and std_after > 0:
                    tags.insert(0, "七对听牌")
                else:
                    tags.insert(0, "听牌")

            preview = " ".join(tile_to_code(t) for t in ukeire_tiles[:8])
            if len(ukeire_tiles) > 8:
                preview += f" 等{len(ukeire_tiles)}种"

            reason = (
                f"{shanten_after}向听 | 进张 {len(ukeire_tiles)}种 {ukeire_cnt}枚"
                + (f" ({preview})" if preview else "")
            )
            if shanten_after == 0 and wait_shape_label:
                reason = f"听牌({wait_shape_label}) | 进张 {len(ukeire_tiles)}种 {ukeire_cnt}枚" + (
                    f" ({preview})" if preview else ""
                )
            elif shanten_after == 1 and avg_tenpai_waits > 0:
                reason += f" | 期望听 {avg_tenpai_waits:.1f}枚"

            why_short = _build_short_discard_why(
                hand, tile_id, shanten_after, ukeire_cnt, avg_tenpai_waits,
                wait_shape_label, is_katagari, all_no_yaku_damaten, tags,
                state.round_wind, state.seat_wind, open_melds,
            )

            candidates.append(
                DiscardAdvice(
                    discard_tile=tile_id,
                    shanten_after=shanten_after,
                    ukeire_count=ukeire_cnt,
                    ukeire_tiles=ukeire_tiles,
                    score=score,
                    tags=tags,
                    reason=reason,
                    good_wait_score=good_wait_score,
                    is_tsumo=False,
                    is_aka_discard=is_aka_discard,
                    furiten=is_furiten,
                    avg_tenpai_waits=round(avg_tenpai_waits, 2),
                    wait_shape_label=wait_shape_label,
                    is_katagari=is_katagari,
                    all_no_yaku_damaten=all_no_yaku_damaten,
                    why_short=why_short,
                    wait_detail=wait_detail,
                )
            )

        candidates.sort(
            key=lambda x: (-x.score, x.shanten_after, -x.ukeire_count, -x.good_wait_score)
        )
        return candidates[:top_k]


def _describe_local_shape(hand_counts: List[int], tile_id: int, round_wind: int, seat_wind: int) -> Tuple[str, bool]:
    """描述某张牌在当前手牌中的局部结构，返回 (描述文案, 是否孤张/低联系)."""
    cnt = hand_counts[tile_id]
    cn = tile_to_cn(tile_id)
    if tile_id >= 27:
        is_yaku = tile_id in (31, 32, 33, round_wind, seat_wind)
        kind = "役牌" if is_yaku else "客风"
        if cnt >= 3:
            return f"{kind}刻子({cn}×{cnt})", False
        if cnt == 2:
            return f"{kind}对子({cn}×2)", False
        return f"孤张{kind}({cn})", True

    suit_start = (tile_id // 9) * 9
    r = tile_id - suit_start
    # 找同花色连续窗口说明复合形
    lo = r
    while lo > 0 and hand_counts[suit_start + lo - 1] > 0:
        lo -= 1
    hi = r
    while hi < 8 and hand_counts[suit_start + hi + 1] > 0:
        hi += 1
    suit_char = ("m", "p", "s")[tile_id // 9]
    run_str = "".join(str(k + 1) * hand_counts[suit_start + k] for k in range(lo, hi + 1)) + suit_char
    run_len = hi - lo + 1
    run_tiles = sum(hand_counts[suit_start + k] for k in range(lo, hi + 1))

    has_left1 = r >= 1 and hand_counts[tile_id - 1] > 0
    has_right1 = r <= 7 and hand_counts[tile_id + 1] > 0
    has_left2 = r >= 2 and hand_counts[tile_id - 2] > 0
    has_right2 = r <= 6 and hand_counts[tile_id + 2] > 0

    if run_len >= 4 or (run_len >= 3 and run_tiles >= 4):
        return f"复合连张 {run_str}", False
    if cnt >= 3:
        return f"暗刻/重张 {run_str}", False
    if cnt == 2 and not (has_left1 or has_right1):
        return f"对子({cn}×2)", False
    if has_left1 and has_right1:
        return f"顺子 {run_str}", False
    if has_left1 or has_right1:
        if (r == 0 and has_right1) or (r == 1 and has_left1) or (r == 8 and has_left1) or (r == 7 and has_right1):
            return f"边张搭子 {run_str}", False
        return f"两面搭子 {run_str}", False
    if has_left2 or has_right2:
        # 展示嵌张组合
        k_lo = max(0, r - 2 if has_left2 else r)
        k_hi = min(8, r + 2 if has_right2 else r)
        k_str = "".join(str(k + 1) * hand_counts[suit_start + k] for k in range(k_lo, k_hi + 1) if hand_counts[suit_start + k] > 0) + suit_char
        return f"嵌张/隔张 {k_str}", False
    if r in (0, 8):
        return f"孤张幺九({cn})", True
    if r in (1, 7):
        return f"孤张偏张({cn})", True
    return f"孤张中张({cn})", True


def _build_short_discard_why(
    hand_before: List[int],
    tile_id: int,
    shanten_after: int,
    ukeire_cnt: int,
    avg_tenpai_waits: float,
    wait_shape_label: str,
    is_katagari: bool,
    all_no_yaku_damaten: bool,
    tags: List[str],
    round_wind: int,
    seat_wind: int,
    open_melds: int,
) -> str:
    shape_desc, is_iso = _describe_local_shape(hand_before, tile_id, round_wind, seat_wind)
    if shanten_after == 0:
        if "振听" in tags:
            return f"虽听牌({wait_shape_label})，但已振听，注意只能自摸"
        if "枯张听牌" in tags:
            return f"听牌({wait_shape_label})但待牌已全部见光，尽量改听"
        if is_katagari:
            return f"进入{wait_shape_label}，但存在片和（部分待牌无断幺/无役），留意立直或换听"
        if all_no_yaku_damaten and open_melds > 0:
            return f"副露听牌({wait_shape_label})但当前无役，需转役才能和牌"
        if all_no_yaku_damaten:
            return f"门清听牌({wait_shape_label})，建议立直或靠自摸成役"
        return f"直接进入{wait_shape_label}，共 {ukeire_cnt} 枚活听"
    if is_iso:
        return f"先处理{shape_desc}，不伤主骨架且进张最宽"
    if shanten_after == 1 and avg_tenpai_waits >= 6.0:
        return f"切{shape_desc}保留好形，进张后平均可听 {avg_tenpai_waits:.1f} 枚"
    if "断幺" in tags:
        return f"切{shape_desc}同时保留断幺九路线"
    return f"切{shape_desc}，保持 {shanten_after} 向听 {ukeire_cnt} 枚有效进张"


def compare_discard_choice(
    state: GameState,
    chosen_tile: int,
    all_advices: List[DiscardAdvice],
) -> Dict[str, Any]:
    """
    对比「玩家想切的牌」与「AI 最优推荐」，生成直观的差异分析、进张增减、牌型影响与纠偏提示。
    """
    if not all_advices or all_advices[0].is_tsumo:
        return {"ok": False, "error": "当前无需切牌对比"}
    top = all_advices[0]
    mine = next((a for a in all_advices if a.discard_tile == chosen_tile), None)
    if mine is None:
        return {"ok": False, "error": "手牌中不含该张牌"}

    visible = state.visible_counts()
    top_set = set(top.ukeire_tiles)
    mine_set = set(mine.ukeire_tiles)
    lost_ids = sorted(top_set - mine_set)
    gained_ids = sorted(mine_set - top_set)

    lost_tiles = [{"code": tile_to_code(t), "cn": tile_to_cn(t), "rem": max(0, 4 - visible[t])} for t in lost_ids]
    gained_tiles = [{"code": tile_to_code(t), "cn": tile_to_cn(t), "rem": max(0, 4 - visible[t])} for t in gained_ids]

    delta_shanten = mine.shanten_after - top.shanten_after
    delta_ukeire = mine.ukeire_count - top.ukeire_count
    delta_waits = round(mine.avg_tenpai_waits - top.avg_tenpai_waits, 2)
    delta_score = round(mine.score - top.score, 2)

    top_shape, top_iso = _describe_local_shape(state.hand_counts, top.discard_tile, state.round_wind, state.seat_wind)
    mine_shape, mine_iso = _describe_local_shape(state.hand_counts, mine.discard_tile, state.round_wind, state.seat_wind)

    if mine.discard_tile == top.discard_tile:
        verdict = "same"
        verdict_label = "与 AI 完全一致！"
    elif delta_shanten == 0 and abs(delta_score) <= 6.0:
        verdict = "close"
        verdict_label = "差距极小 · 好切 / 风格选择"
    elif delta_shanten == 0 and delta_ukeire >= -4 and abs(delta_score) <= 22.0:
        verdict = "suboptimal"
        verdict_label = "略有损失 · 可对比取舍"
    else:
        verdict = "mistake"
        verdict_label = "常见失误 · 推荐重新思考"

    mistake_tags: List[str] = []
    bullets: List[str] = []

    if verdict == "same":
        bullets.append(f"你也选了切 {mine.tile_cn}（{mine_shape}），这正是当前牌效最优解。")
    else:
        if delta_shanten > 0:
            mistake_tags.append("退向听")
            bullets.append(
                f"切 {mine.tile_cn} 会从 {top.shanten_after} 向听退回 {mine.shanten_after} 向听（慢整整一手）；"
                f"除非为了明确大牌（如混一色/三色/役满）或防守立直，否则通常不值。"
            )
        elif delta_ukeire < 0:
            mistake_tags.append(f"少进张{-delta_ukeire}枚")
            lost_preview = " ".join(f"{x['cn']}({x['rem']})" for x in lost_tiles[:5])
            bullets.append(
                f"同为 {mine.shanten_after} 向听，切 {mine.tile_cn}({mine_shape}) 比 AI 切 {top.tile_cn}({top_shape}) "
                f"少了 {-delta_ukeire} 枚进张" + (f"（丢掉了 {lost_preview}）" if lost_preview else "") + "。"
            )
        elif delta_ukeire > 0:
            bullets.append(
                f"你切 {mine.tile_cn} 进张反而多 {delta_ukeire} 枚！AI 偏好切 {top.tile_cn} 是因为考虑了宝牌/役牌/断幺/振听/立直现物或两步好形。"
            )

        if delta_shanten == 0 and top.shanten_after == 1 and delta_waits <= -0.8:
            mistake_tags.append("两步好形变差")
            bullets.append(
                f"两步前瞻差距：AI 进张后平均听 {top.avg_tenpai_waits:.1f} 枚（更容易变两面好形），你的切法平均只听 {mine.avg_tenpai_waits:.1f} 枚。"
            )

        if (not mine_iso) and top_iso:
            mistake_tags.append("拆搭子留孤张")
            bullets.append(
                f"你先拆掉了 {mine_shape}，却保留了 {top_shape}。通常应先切孤张，留住连张与搭子来增加改良面。"
            )

        if "断幺" in top.tags and "断幺" not in mine.tags:
            mistake_tags.append("破断幺九")
            bullets.append(f"AI 切 {top.tile_cn} 可以保持断幺九路线；切 {mine.tile_cn} 会留下幺九/字牌破坏断幺。")
        elif "断幺" in mine.tags and "断幺" not in top.tags:
            mistake_tags.append("做牌取舍")
            bullets.append(f"亮点：你切 {mine.tile_cn} 反而保留了断幺九（如果准备吃碰速攻，可以考虑牺牲一点纯牌效！）。")

        if "切宝牌" in mine.tags or "切赤宝牌" in mine.tags:
            mistake_tags.append("误切宝牌")
            bullets.append(f"你切的是宝牌/赤五！1 枚宝牌等于 +1 番打点，除非已确定无需打点或防守弃胡，尽量保留。")
        if "拆役牌" in mine.tags and "拆役牌" not in top.tags:
            mistake_tags.append("拆役牌对子")
            bullets.append("拆掉了役牌对子，副露时可能失去最容易的确定役种。")
        if mine.furiten and not top.furiten:
            mistake_tags.append("进入振听")
            bullets.append("⚠ 你切这张后进入振听听牌（不能荣和），AI 避开了振听陷阱！")
        if mine.is_katagari and not top.is_katagari:
            mistake_tags.append("片和风险")
            bullets.append("⚠ 你切的听牌存在片和（部分待牌无断幺/无役），副露或默听容易胡不到！")
        if "枯张听牌" in mine.tags and "枯张听牌" not in top.tags:
            mistake_tags.append("听牌枯张")
            bullets.append("⚠ 所听牌在场上已全部见光，切这张等于白听。")

        if not bullets:
            bullets.append(
                f"AI 切 {top.tile_cn}({top_shape}) 与你切 {mine.tile_cn}({mine_shape}) 向听和进张相同，AI 只是按孤张/偏张留牌优先级（中张 > 3/7 > 2/8 > 1/9 > 客风）微调。"
            )

    def _pack(a: DiscardAdvice, sh: str) -> Dict[str, Any]:
        return {
            "tile_code": a.tile_code,
            "tile_cn": a.tile_cn,
            "shanten": a.shanten_after,
            "ukeire": a.ukeire_count,
            "avg_waits": a.avg_tenpai_waits,
            "wait_shape_label": a.wait_shape_label,
            "score": round(a.score, 2),
            "tags": list(a.tags),
            "shape_desc": sh,
            "reason": a.reason,
            "why_short": a.why_short,
        }

    return {
        "ok": True,
        "verdict": verdict,
        "verdict_label": verdict_label,
        "delta_shanten": delta_shanten,
        "delta_ukeire": delta_ukeire,
        "delta_waits": delta_waits,
        "delta_score": delta_score,
        "mistake_tags": mistake_tags,
        "summary_bullets": bullets,
        "lost_tiles": lost_tiles[:8],
        "gained_tiles": gained_tiles[:8],
        "ai_choice": _pack(top, top_shape),
        "user_choice": _pack(mine, mine_shape),
    }


@dataclass
class CallDecision:
    """吃/碰/杠/立直/和牌/跳过的只读建议结果。"""

    action: str  # "pon" | "chi" | "kan" | "riichi" | "ron" | "tsumo" | "skip"
    label_cn: str  # "碰" | "吃" | "杠" | "立直" | "荣和" | "自摸" | "跳过"
    should_call: bool
    claimed_tile: Optional[int] = None
    shanten_before: int = 8
    shanten_after: int = 8
    ukeire_before: int = 0
    ukeire_after: int = 0
    best_discard_after: Optional[int] = None
    yaku_hint: str = ""
    reason: str = ""
    combo_tiles: Tuple[int, ...] = ()
    compare_summary: str = ""
    yaku_confirmed: bool = False
    kuikae_blocked: Tuple[int, ...] = ()
    candidate_options: List[Dict[str, Any]] = field(default_factory=list)


def _estimate_open_yaku_detail(
    standing_counts: List[int],
    open_melds_after: int,
    round_wind: int,
    seat_wind: int,
    meld_tiles_list: Optional[List[int]] = None,
    melds_incomplete: bool = False,
    has_open_chi: bool = False,
) -> Tuple[bool, bool, str]:
    """
    区分“确定副露役”与“潜在役倾向”：
    返回 (has_confirmed_yaku, has_potential_yaku, yaku_hint)。
    """
    all_tiles = list(standing_counts)
    for t in meld_tiles_list or []:
        all_tiles[t] += 1

    # 1. 确定役：役牌（白/发/中、场风、自风 刻子）
    yakuhai_ids = {31, 32, 33, round_wind, seat_wind}
    for tid in yakuhai_ids:
        if all_tiles[tid] >= 3:
            return True, True, f"役牌({tile_to_cn(tid)})"

    # 2. 确定役：断幺九（全部可见手牌与本次鸣牌均为 2..8 数牌）
    if all(all_tiles[t] == 0 for t in TERMINALS_AND_HONORS):
        if not melds_incomplete:
            return True, True, "断幺九"
        return False, True, "断幺九(待核对副露)"

    # 3. 确定役：清一色 / 混一色；潜在倾向：混一色倾向
    suit_totals = [
        sum(all_tiles[0:9]),
        sum(all_tiles[9:18]),
        sum(all_tiles[18:27]),
    ]
    honor_total = sum(all_tiles[27:34])
    non_zero_suits = sum(1 for c in suit_totals if c > 0)
    if non_zero_suits == 1 and honor_total == 0:
        if not melds_incomplete:
            return True, True, "清一色"
        return False, True, "清一色(待核对副露)"
    if non_zero_suits == 1 and honor_total > 0:
        if not melds_incomplete:
            return True, True, "混一色"
        return False, True, "混一色(待核对副露)"
    if max(suit_totals) + honor_total >= sum(all_tiles) - 1 and sum(all_tiles) >= 9:
        return False, True, "混一色倾向"

    # 4. 潜在役倾向：对对和（已吃顺子时绝不可能）
    pairs_or_trips = sum(1 for c in standing_counts if c >= 2)
    if (not has_open_chi) and open_melds_after >= 2 and pairs_or_trips >= max(2, 4 - open_melds_after):
        return False, True, "对对和倾向"

    # 5. 潜在役倾向：役牌对子（仍差 1 张碰出，不可当作已确定役！）
    for tid in yakuhai_ids:
        if standing_counts[tid] == 2:
            return False, True, f"役牌对子倾向({tile_to_cn(tid)})"

    return False, False, "无明显役种"


def _estimate_open_yaku(
    standing_counts: List[int],
    open_melds_after: int,
    round_wind: int,
    seat_wind: int,
    meld_tiles_list: Optional[List[int]] = None,
) -> Tuple[bool, str]:
    """兼容接口：返回 (是否存在确定或倾向役, 役种描述)。"""
    confirmed, potential, hint = _estimate_open_yaku_detail(
        standing_counts, open_melds_after, round_wind, seat_wind, meld_tiles_list
    )
    return (confirmed or potential), hint


def _evaluate_open_tenpai_yaku(
    state: GameState,
    standing_counts: List[int],
    melds: List[Meld],
    claimed_tile: Optional[int] = None,
) -> Dict[str, Any]:
    """
    评估副露听牌后全部理论待牌的有役活张数、片和状态与可用役名。
    注意：新增鸣牌的来牌应已包含在 melds 中（与 standing_counts 互补），
    确保 post_state.visible_counts() 与模拟后的可见牌总数完全一致、不重复计数。
    """
    post_state = GameState(
        hand_counts=list(standing_counts),
        aka_in_hand=list(state.aka_in_hand),
        melds=list(melds),
        opponent_melds=state.opponent_melds,
        dora_indicators=list(state.dora_indicators),
        discards=state.discards,
        riichi_players=set(state.riichi_players),
        round_wind=state.round_wind,
        seat_wind=state.seat_wind,
        tiles_left=state.tiles_left,
    )
    all_waits = calc_all_tenpai_waits(list(standing_counts), open_melds=len(melds))
    wd = analyze_waits_detail(post_state, all_waits)
    details = wd.get("details", [])
    yaku_live_waits = sum(
        d["remaining"] for d in details
        if d["ron_score"]["has_yaku"] or d["tsumo_score"]["has_yaku"]
    )
    ron_yaku_live_waits = sum(
        d["remaining"] for d in details
        if d["ron_score"]["has_yaku"]
    )
    has_any_yaku = any(
        d["ron_score"]["has_yaku"] or d["tsumo_score"]["has_yaku"]
        for d in details
    )
    is_katagari = bool(wd.get("is_katagari"))
    all_no_yaku = (not has_any_yaku) or (yaku_live_waits == 0)
    yaku_names: List[str] = []
    seen_y: set = set()
    for d in details:
        for sc in (d["ron_score"], d["tsumo_score"]):
            if not sc["has_yaku"]:
                continue
            for yn in sc.get("yaku_names", []):
                if yn in ("宝牌", "赤宝牌") or yn in seen_y:
                    continue
                seen_y.add(yn)
                yaku_names.append(yn)
    ok_waits_cn = [d["cn"] for d in details if d["ron_score"]["has_yaku"]]
    bad_waits_cn = [d["cn"] for d in details if not d["ron_score"]["has_yaku"]]
    melds_partial = _are_self_melds_incomplete(melds, len(melds))
    standing_tanyao_ok = (
        all(standing_counts[t] == 0 for t in TERMINALS_AND_HONORS)
        and all(t not in TERMINALS_AND_HONORS for m in melds for t in m.tiles)
        and any(d["remaining"] > 0 and d["tile_id"] not in TERMINALS_AND_HONORS for d in details)
    )
    return {
        "yaku_live_waits": yaku_live_waits,
        "ron_yaku_live_waits": ron_yaku_live_waits,
        "has_any_yaku": has_any_yaku,
        "is_katagari": is_katagari,
        "all_no_yaku": all_no_yaku,
        "yaku_names": yaku_names,
        "ok_waits_cn": ok_waits_cn,
        "bad_waits_cn": bad_waits_cn,
        "melds_partial": melds_partial,
        "standing_tanyao_ok": standing_tanyao_ok,
    }


def _best_post_call_cut(
    standing_after: List[int],
    visible_after: List[int],
    open_melds_after: int,
    forbidden_discards: Optional[set] = None,
    dora_tiles: Optional[set] = None,
    state: Optional[GameState] = None,
    new_meld: Optional[Meld] = None,
    claimed_tile: Optional[int] = None,
) -> Tuple[int, int, Optional[int]]:
    """
    模拟吃/碰后执行合法最优切牌（严格排除食替禁切牌 kuikae，并优先保留有役/非片和切法与宝牌）。
    返回 (shanten_after_cut, ukeire_after_cut, best_discard_tile)。
    """
    blocked = forbidden_discards or set()
    doras = dora_tiles or set()
    use_yaku = state is not None and new_meld is not None
    post_melds: List[Meld] = []
    all_meld_tiles: List[int] = []
    melds_inc = False
    has_chi = False
    if use_yaku:
        assert state is not None and new_meld is not None
        post_melds = list(state.melds) + [new_meld]
        all_meld_tiles = [t for m in post_melds for t in m.tiles]
        melds_inc = _are_self_melds_incomplete(post_melds, len(post_melds))
        has_chi = any(m.kind == "chi" for m in post_melds)

    best_key: Optional[Tuple[int, ...]] = None
    best_cut: Optional[int] = None
    best_actual: Tuple[int, int] = (8, 0)
    for d in range(34):
        if standing_after[d] <= 0 or d in blocked:
            continue
        standing_after[d] -= 1
        s, u, u_tiles = calc_ukeire(standing_after, visible_after, open_melds=open_melds_after)
        is_dora = 1 if d in doras else 0
        if use_yaku:
            assert state is not None
            y_conf, y_pot, y_hint = _estimate_open_yaku_detail(
                standing_after,
                open_melds_after,
                state.round_wind,
                state.seat_wind,
                meld_tiles_list=all_meld_tiles,
                melds_incomplete=melds_inc,
                has_open_chi=has_chi,
            )
            has_conf_other, _ = _calc_open_yaku_viability(
                standing_after,
                post_melds,
                visible_after,
                state.round_wind,
                state.seat_wind,
                melds_inc,
            )
            dora_lost = state.dora_tiles.count(d)
            aka_c = _AKA_BY_TILE_ID.get(d)
            if aka_c and aka_c in state.aka_in_hand and (standing_after[d] + 1) <= state.aka_in_hand.count(aka_c):
                dora_lost += 1
            if d in TERMINALS_AND_HONORS and (not has_conf_other) and all(
                standing_after[t] == 0 for t in TERMINALS_AND_HONORS
            ) and all(t not in TERMINALS_AND_HONORS for t in all_meld_tiles):
                dora_lost = 0

            if s == 0:
                tenpai_eval = _evaluate_open_tenpai_yaku(
                    state, standing_after, post_melds, claimed_tile=claimed_tile
                )
                if tenpai_eval["yaku_live_waits"] > 0:
                    cut_score = (
                        tenpai_eval["yaku_live_waits"] * 10
                        - dora_lost * 22
                        - (12 if tenpai_eval["is_katagari"] else 0)
                    )
                    key = (
                        0,
                        0 if not tenpai_eval["is_katagari"] else 1,
                        -cut_score,
                        -u,
                        d,
                    )
                elif not melds_inc:
                    key = (1, 2, 0, -u, is_dora, d)
                else:
                    key = (
                        0,
                        2,
                        0 if tenpai_eval["standing_tanyao_ok"] else 1,
                        -u,
                        is_dora,
                        d,
                    )
            else:
                eff_u = u
                if y_conf and y_hint == "断幺九" and (not has_conf_other):
                    eff_u = sum(
                        max(0, 4 - visible_after[t])
                        for t in u_tiles
                        if t not in TERMINALS_AND_HONORS
                    )
                cut_score = eff_u * 10 - dora_lost * 20
                key = (s, 0 if y_conf else (1 if y_pot else 2), -cut_score, -u, d)
        else:
            # 越小越优：(向听升序, -进张降序, 是否切宝牌升序, 牌id升序)
            key = (s, -u, is_dora, d)
        standing_after[d] += 1
        if best_key is None or key < best_key:
            best_key = key
            best_cut = d
            best_actual = (s, u)
    if best_key is None:
        return 8, 0, None
    return best_actual[0], max(0, best_actual[1]), best_cut


def evaluate_call_decision(
    state: GameState,
    offered_actions: List[str],
    claimed_tile: Optional[int] = None,
) -> CallDecision:
    """
    评估当前吃/碰/杠/立直/荣和/自摸弹窗下的最优只读建议。
    原则：
      - 荣和 / 自摸：立即提示和牌
      - 立直：听牌且非振听时推荐立直；振听提示跳过
      - 吃 / 碰：模拟副露前后的向听与进张变化，并结合役牌/断幺/混一色判断，避免破门清无役
      - 杠：提示宝牌翻开风险，听牌或高置信领先时可考虑，否则谨慎跳过
    """
    kinds = set(offered_actions)
    hand = list(state.hand_counts)
    visible = state.visible_counts()
    open_melds = state.open_meld_count

    # 1. 和牌优先
    if "ron" in kinds:
        return CallDecision(
            action="ron",
            label_cn="荣和",
            should_call=True,
            claimed_tile=claimed_tile,
            shanten_before=0,
            shanten_after=-1,
            reason="满足荣和条件！确认有役后立即点击「荣和」",
        )
    if "tsumo" in kinds:
        return CallDecision(
            action="tsumo",
            label_cn="自摸",
            should_call=True,
            claimed_tile=claimed_tile,
            shanten_before=0,
            shanten_after=-1,
            reason="满足自摸条件！确认有役后立即点击「自摸」",
        )

    # 2. 立直判断
    if "riichi" in kinds:
        wait = analyze_waiting_hand(state)
        if wait.is_tenpai:
            if wait.is_furiten:
                return CallDecision(
                    action="skip",
                    label_cn="跳过",
                    should_call=False,
                    shanten_before=0,
                    shanten_after=0,
                    ukeire_before=wait.ukeire_count,
                    ukeire_after=wait.ukeire_count,
                    yaku_hint="振听",
                    reason=f"振听听牌（{wait.ukeire_count}枚），建议跳过/默听调整牌形",
                )
            return CallDecision(
                action="riichi",
                label_cn="立直",
                should_call=True,
                shanten_before=0,
                shanten_after=0,
                ukeire_before=wait.ukeire_count,
                ukeire_after=wait.ukeire_count,
                yaku_hint="门清立直",
                reason=f"已听牌（{wait.summary}），建议立直！",
            )
        # 14 张立直按钮亮起：评估最佳切牌后是否听牌
        advices = RiichiHeqieEngine().evaluate(state, top_k=1)
        if advices and advices[0].shanten_after == 0 and not advices[0].furiten:
            top = advices[0]
            return CallDecision(
                action="riichi",
                label_cn="立直",
                should_call=True,
                best_discard_after=top.discard_tile,
                shanten_before=0,
                shanten_after=0,
                ukeire_after=top.ukeire_count,
                yaku_hint="门清立直",
                reason=f"立直后切 {top.tile_cn}({top.tile_code}) 听 {top.ukeire_count} 枚，建议立直！",
            )
        return CallDecision(
            action="riichi",
            label_cn="立直",
            should_call=True,
            reason="检测到立直按钮，请确认听牌形与是否振听后决定",
        )

    # 基准：不鸣牌（跳过）
    s_skip, u_skip, _ = calc_ukeire(list(hand), visible, open_melds=open_melds)
    dora_set = set(state.dora_tiles)
    existing_melds = list(state.melds)
    existing_meld_tiles = [t for m in existing_melds for t in m.tiles]
    skip_melds_inc = _are_self_melds_incomplete(existing_melds, open_melds)
    skip_tenpai_eval = (
        _evaluate_open_tenpai_yaku(state, hand, existing_melds)
        if (s_skip == 0 and open_melds > 0)
        else None
    )
    skip_yaku_live_waits = skip_tenpai_eval["yaku_live_waits"] if skip_tenpai_eval else 0
    pre_all_known = list(hand)
    for t in existing_meld_tiles:
        pre_all_known[t] += 1
    pre_tanyao_clean = all(pre_all_known[t] == 0 for t in TERMINALS_AND_HONORS)
    pre_suit_totals = [
        sum(pre_all_known[0:9]),
        sum(pre_all_known[9:18]),
        sum(pre_all_known[18:27]),
    ]
    pre_single_suit = sum(1 for c in pre_suit_totals if c > 0) == 1

    def _should_recommend_call(
        eval_hand: List[int],
        new_meld: Meld,
        s_after: int,
        ct_tile: Optional[int] = None,
        cut_tile: Optional[int] = None,
        vis_after: Optional[List[int]] = None,
    ) -> Tuple[bool, bool, str, str, str]:
        post_melds = existing_melds + [new_meld]
        all_meld_tiles = existing_meld_tiles + list(new_meld.tiles)
        melds_inc = _are_self_melds_incomplete(post_melds, len(post_melds))
        has_chi = any(m.kind == "chi" for m in post_melds)
        y_conf, y_pot, yaku_hint = _estimate_open_yaku_detail(
            eval_hand,
            len(post_melds),
            state.round_wind,
            state.seat_wind,
            meld_tiles_list=all_meld_tiles,
            melds_incomplete=melds_inc,
            has_open_chi=has_chi,
        )
        effective_y_conf = y_conf
        tenpai_eval: Optional[Dict[str, Any]] = None
        standing_tanyao_ok = False
        if s_after == 0:
            tenpai_eval = _evaluate_open_tenpai_yaku(
                state, eval_hand, post_melds, claimed_tile=ct_tile
            )
            standing_tanyao_ok = bool(tenpai_eval["standing_tanyao_ok"])
            if tenpai_eval["yaku_live_waits"] > 0:
                effective_y_conf = True
                if tenpai_eval["yaku_names"]:
                    yaku_hint = "/".join(tenpai_eval["yaku_names"])
                if tenpai_eval["is_katagari"] and tenpai_eval["ok_waits_cn"]:
                    yaku_hint += f"(片和: 仅胡{'/'.join(tenpai_eval['ok_waits_cn'])}有役)"
            else:
                if (not melds_inc) or open_melds == 0:
                    why = "破门清且听牌无役" if open_melds == 0 else "听牌但无役(或有役待牌已枯)"
                    return False, False, yaku_hint, why, ""
                if not standing_tanyao_ok:
                    return False, False, yaku_hint, "已知牌无确定役，副露极易无役", ""

        post_all_known = list(eval_hand)
        for t in all_meld_tiles:
            post_all_known[t] += 1
        post_suit_totals = [
            sum(post_all_known[0:9]),
            sum(post_all_known[9:18]),
            sum(post_all_known[18:27]),
        ]
        post_suits_cnt = sum(1 for c in post_suit_totals if c > 0)
        breaks_existing_yaku = (
            open_melds >= 1
            and (not effective_y_conf)
            and (
                (pre_tanyao_clean and any(t in TERMINALS_AND_HONORS for t in new_meld.tiles))
                or (pre_tanyao_clean and any(eval_hand[t] > 0 for t in TERMINALS_AND_HONORS))
                or (pre_single_suit and post_suits_cnt >= 2)
            )
        )

        if open_melds == 0:
            advances = (
                s_after < s_skip
                or (
                    s_after == 0
                    and s_skip == 0
                    and tenpai_eval is not None
                    and tenpai_eval["yaku_live_waits"] > u_skip + 2
                )
            )
            if effective_y_conf and advances:
                # 门清保值策略：仅断幺九时，避免 2+ 向听或低宝牌/窄进张盲目破门清
                is_tanyao_only_call = (
                    yaku_hint == "断幺九"
                    and not any(k in yaku_hint for k in ("役牌", "混一色", "清一色"))
                )
                if is_tanyao_only_call:
                    post_dora_count = sum(post_all_known[d] for d in state.dora_tiles if 0 <= d < 34)
                    post_aka_count = len(state.aka_in_hand)
                    cut_is_dora = False
                    if cut_tile is not None:
                        if cut_tile in dora_set and cut_tile not in TERMINALS_AND_HONORS:
                            cut_is_dora = True
                        aka_cut_c = _AKA_BY_TILE_ID.get(cut_tile)
                        if aka_cut_c and aka_cut_c in state.aka_in_hand and (eval_hand[cut_tile] + 1) <= state.aka_in_hand.count(aka_cut_c):
                            post_aka_count = max(0, post_aka_count - 1)
                            cut_is_dora = True
                    post_dora_count += post_aka_count

                    if s_after >= 2:
                        return False, effective_y_conf, yaku_hint, "向听过远仅断幺，宜保持门清追求立直平和", ""
                    if s_after == 1:
                        eff_vis = vis_after if vis_after is not None else visible
                        _, _, u_t_tiles = calc_ukeire(list(eval_hand), eff_vis, open_melds=len(post_melds))
                        eff_u_tanyao = sum(
                            max(0, 4 - eff_vis[t])
                            for t in u_t_tiles
                            if t not in TERMINALS_AND_HONORS
                        )
                        if not (post_dora_count >= 2 and eff_u_tanyao >= 12 and not cut_is_dora):
                            return False, effective_y_conf, yaku_hint, "仅断幺(宝牌不足或进张偏窄)，宜保持门清追求立直平和", ""
                    elif s_after == 0 and tenpai_eval is not None:
                        if tenpai_eval["yaku_live_waits"] <= 2 and post_dora_count == 0 and u_skip >= 16:
                            return False, effective_y_conf, yaku_hint, "门清1向听进张宽，不值得破门清听极窄无宝牌断幺", ""
                return True, effective_y_conf, yaku_hint, "", ""
            if s_after < s_skip and not effective_y_conf:
                why = f"破门清且仅{yaku_hint}" if y_pot else f"破门清且{yaku_hint}"
            elif not effective_y_conf:
                why = f"破门清且未推进向听(仅{yaku_hint})" if y_pot else f"破门清且未推进向听({yaku_hint})"
            else:
                why = "未推进向听"
            return False, effective_y_conf, yaku_hint, why, ""

        # open_melds >= 1：优先检测摆脱死 0 役副露听牌的救援鸣牌
        if (
            s_skip == 0
            and skip_yaku_live_waits == 0
            and (not skip_melds_inc)
            and (
                (s_after == 0 and tenpai_eval is not None and tenpai_eval["yaku_live_waits"] > 0)
                or (s_after == 1 and effective_y_conf)
            )
        ):
            return True, effective_y_conf, yaku_hint, "", "摆脱无役听牌，转为有役"

        # 不破坏现有副露役种
        if breaks_existing_yaku:
            return False, effective_y_conf, yaku_hint, "会破坏现有役种（如断幺九）导致无役", ""

        # 常规副露手推进判定
        if s_after == 0:
            ok_yaku = tenpai_eval is not None and (
                tenpai_eval["yaku_live_waits"] > 0
                or (melds_inc and standing_tanyao_ok)
            )
            advances = (
                s_after < s_skip
                or (
                    s_skip == 0
                    and tenpai_eval is not None
                    and tenpai_eval["yaku_live_waits"] > skip_yaku_live_waits + 2
                )
            )
            if ok_yaku and advances:
                return True, effective_y_conf, yaku_hint, "", ""
            return False, effective_y_conf, yaku_hint, ("未推进向听" if ok_yaku else "听牌但无役(或有役待牌已枯)"), ""

        if s_after < s_skip and (effective_y_conf or y_pot):
            return True, effective_y_conf, yaku_hint, "", ""
        why = "无明显役种" if (s_after < s_skip and not effective_y_conf and not y_pot) else "未推进向听"
        return False, effective_y_conf, yaku_hint, why, ""

    best_option: Optional[CallDecision] = None

    def _opt_rank(dec: CallDecision) -> Tuple[int, int, int, int]:
        return (
            1 if dec.should_call else 0,
            -dec.shanten_after,
            1 if dec.yaku_confirmed else 0,
            dec.ukeire_after,
        )

    def _consider(dec: CallDecision) -> None:
        nonlocal best_option
        if best_option is None or _opt_rank(dec) > _opt_rank(best_option):
            best_option = dec

    # 3. 碰判断（含食替禁切约束与确定役/倾向役区分）
    if ("pon" in kinds or "unknown_call" in kinds) and claimed_tile is not None and hand[claimed_tile] >= 2:
        sim_hand = list(hand)
        sim_hand[claimed_tile] -= 2
        sim_vis = list(visible)
        sim_vis[claimed_tile] += 1  # 他家打出的来牌变成可见牌
        kuikae_pon = {claimed_tile}
        new_meld_pon = Meld(kind="pon", tiles=[claimed_tile, claimed_tile, claimed_tile])
        s_pon, u_pon, cut_pon = _best_post_call_cut(
            sim_hand,
            sim_vis,
            open_melds + 1,
            forbidden_discards=kuikae_pon,
            dora_tiles=dora_set,
            state=state,
            new_meld=new_meld_pon,
            claimed_tile=claimed_tile,
        )
        eval_hand = list(sim_hand)
        if cut_pon is not None:
            eval_hand[cut_pon] -= 1
        should_pon, y_conf, yaku_hint, skip_why, rescue_note = _should_recommend_call(
            eval_hand, new_meld_pon, s_pon, ct_tile=claimed_tile, cut_tile=cut_pon, vis_after=sim_vis
        )
        t_cn = tile_to_cn(claimed_tile)
        t_code = tile_to_code(claimed_tile)
        cut_str = f"，后切 {tile_to_cn(cut_pon)}({tile_to_code(cut_pon)})" if cut_pon is not None else ""
        dora_tag = " · 含宝牌" if claimed_tile in dora_set else ""
        rescue_tag = f" · {rescue_note}" if rescue_note else ""
        cmp_str = f"跳过 {s_skip}向/{u_skip}枚 → 碰 {s_pon}向/{u_pon}枚"
        if should_pon:
            reason = f"碰 {t_cn}({t_code}): {s_skip}→{s_pon}向听 · {yaku_hint}{rescue_tag}{dora_tag}{cut_str}"
            _consider(
                CallDecision(
                    action="pon",
                    label_cn="碰",
                    should_call=True,
                    claimed_tile=claimed_tile,
                    shanten_before=s_skip,
                    shanten_after=s_pon,
                    ukeire_before=u_skip,
                    ukeire_after=u_pon,
                    best_discard_after=cut_pon,
                    yaku_hint=yaku_hint,
                    reason=reason,
                    combo_tiles=(claimed_tile, claimed_tile),
                    compare_summary=cmp_str,
                    yaku_confirmed=y_conf,
                    kuikae_blocked=tuple(sorted(kuikae_pon)),
                )
            )
        else:
            reason = f"碰 {t_cn}({t_code}): {s_skip}→{s_pon}向听，{skip_why}，建议跳过"
            _consider(
                CallDecision(
                    action="skip",
                    label_cn="跳过",
                    should_call=False,
                    claimed_tile=claimed_tile,
                    shanten_before=s_skip,
                    shanten_after=s_pon,
                    ukeire_before=u_skip,
                    ukeire_after=u_pon,
                    best_discard_after=cut_pon,
                    yaku_hint=yaku_hint,
                    reason=reason,
                    combo_tiles=(claimed_tile, claimed_tile),
                    compare_summary=cmp_str,
                    yaku_confirmed=y_conf,
                    kuikae_blocked=tuple(sorted(kuikae_pon)),
                )
            )

    # 4. 吃判断（含完整筋食替禁切规则 kuikae 与多组合择优）
    if ("chi" in kinds or "unknown_call" in kinds) and claimed_tile is not None and claimed_tile < 27:
        suit_start = (claimed_tile // 9) * 9
        r = claimed_tile - suit_start
        combos = []
        if r >= 2:
            combos.append((claimed_tile - 2, claimed_tile - 1))
        if 1 <= r <= 7:
            combos.append((claimed_tile - 1, claimed_tile + 1))
        if r <= 6:
            combos.append((claimed_tile + 1, claimed_tile + 2))
        for a, b in combos:
            if hand[a] < 1 or hand[b] < 1:
                continue
            sim_hand = list(hand)
            sim_hand[a] -= 1
            sim_hand[b] -= 1
            sim_vis = list(visible)
            sim_vis[claimed_tile] += 1
            kuikae_chi = {claimed_tile}
            if a == claimed_tile + 1 and b == claimed_tile + 2 and r <= 5:
                kuikae_chi.add(claimed_tile + 3)
            elif a == claimed_tile - 2 and b == claimed_tile - 1 and r >= 3:
                kuikae_chi.add(claimed_tile - 3)
            new_meld_chi = Meld(kind="chi", tiles=[a, b, claimed_tile])
            s_chi, u_chi, cut_chi = _best_post_call_cut(
                sim_hand,
                sim_vis,
                open_melds + 1,
                forbidden_discards=kuikae_chi,
                dora_tiles=dora_set,
                state=state,
                new_meld=new_meld_chi,
                claimed_tile=claimed_tile,
            )
            eval_hand = list(sim_hand)
            if cut_chi is not None:
                eval_hand[cut_chi] -= 1
            should_chi, y_conf, yaku_hint, skip_why, rescue_note = _should_recommend_call(
                eval_hand, new_meld_chi, s_chi, ct_tile=claimed_tile, cut_tile=cut_chi, vis_after=sim_vis
            )
            t_cn = tile_to_cn(claimed_tile)
            combo_str = f"{tile_to_code(a)}+{tile_to_code(b)}"
            cut_str = f"，后切 {tile_to_cn(cut_chi)}({tile_to_code(cut_chi)})" if cut_chi is not None else ""
            dora_tag = " · 含宝牌" if claimed_tile in dora_set else ""
            rescue_tag = f" · {rescue_note}" if rescue_note else ""
            cmp_str = f"跳过 {s_skip}向/{u_skip}枚 → 吃({combo_str}) {s_chi}向/{u_chi}枚"
            if should_chi:
                _consider(
                    CallDecision(
                        action="chi",
                        label_cn="吃",
                        should_call=True,
                        claimed_tile=claimed_tile,
                        shanten_before=s_skip,
                        shanten_after=s_chi,
                        ukeire_before=u_skip,
                        ukeire_after=u_chi,
                        best_discard_after=cut_chi,
                        yaku_hint=yaku_hint,
                        reason=f"吃 {t_cn}({combo_str}): {s_skip}→{s_chi}向听 · {yaku_hint}{rescue_tag}{dora_tag}{cut_str}",
                        combo_tiles=(a, b),
                        compare_summary=cmp_str,
                        yaku_confirmed=y_conf,
                        kuikae_blocked=tuple(sorted(kuikae_chi)),
                    )
                )
            else:
                _consider(
                    CallDecision(
                        action="skip",
                        label_cn="跳过",
                        should_call=False,
                        claimed_tile=claimed_tile,
                        shanten_before=s_skip,
                        shanten_after=s_chi,
                        ukeire_before=u_skip,
                        ukeire_after=u_chi,
                        best_discard_after=cut_chi,
                        yaku_hint=yaku_hint,
                        reason=f"吃 {t_cn}({combo_str}): {s_skip}→{s_chi}向听，{skip_why}，建议跳过",
                        combo_tiles=(a, b),
                        compare_summary=cmp_str,
                        yaku_confirmed=y_conf,
                        kuikae_blocked=tuple(sorted(kuikae_chi)),
                    )
                )

    if best_option is not None:
        return best_option

    # 5. 杠判断（区分疑似暗杠与大明杠，均提醒翻宝牌风险）
    if "kan" in kinds:
        quads = [t for t in range(34) if hand[t] >= 4]
        if quads:
            qt = quads[0]
            q_cn = tile_to_cn(qt)
            q_code = tile_to_code(qt)
            return CallDecision(
                action="skip",
                label_cn="跳过",
                should_call=False,
                claimed_tile=qt,
                shanten_before=s_skip,
                shanten_after=s_skip,
                ukeire_before=u_skip,
                ukeire_after=u_skip,
                combo_tiles=(qt, qt, qt, qt),
                compare_summary=f"当前 {s_skip}向/{u_skip}枚 · 暗杠候选 {q_code}",
                reason=(
                    f"检测到疑似暗杠 {q_cn}({q_code})：开杠会翻新宝牌并暴露信息，"
                    + ("当前已听牌，确认不改变听牌/役种后再考虑，默认偏保守提示跳过" if s_skip == 0 else "未听牌建议跳过")
                ),
            )
        return CallDecision(
            action="skip",
            label_cn="跳过",
            should_call=False,
            claimed_tile=claimed_tile,
            shanten_before=s_skip,
            shanten_after=s_skip,
            ukeire_before=u_skip,
            ukeire_after=u_skip,
            compare_summary=f"当前 {s_skip}向/{u_skip}枚",
            reason="开杠会增加宝牌风险，除非已听牌且确定领先，否则建议跳过",
        )

    y_conf_now, y_pot_now, yaku_hint_now = _estimate_open_yaku_detail(
        hand,
        open_melds,
        state.round_wind,
        state.seat_wind,
        meld_tiles_list=existing_meld_tiles,
        melds_incomplete=skip_melds_inc,
        has_open_chi=any(m.kind == "chi" for m in existing_melds),
    )

    # 未定位到高亮来牌时：不要只返回空洞的“跳过”，而是枚举手牌所有合法 吃/碰/杠 候选逐一推演！
    cand_options: List[Dict[str, Any]] = []
    if claimed_tile is None and any(a in kinds for a in ("pon", "chi", "kan", "unknown_call")):
        if "pon" in kinds or "unknown_call" in kinds:
            for tid in range(34):
                if hand[tid] < 2:
                    continue
                sim_h = list(hand)
                sim_h[tid] -= 2
                sim_v = list(visible)
                sim_v[tid] += 1
                new_meld_p = Meld(kind="pon", tiles=[tid, tid, tid])
                s_p, u_p, cut_p = _best_post_call_cut(
                    sim_h,
                    sim_v,
                    open_melds + 1,
                    forbidden_discards={tid},
                    dora_tiles=dora_set,
                    state=state,
                    new_meld=new_meld_p,
                    claimed_tile=tid,
                )
                eval_h = list(sim_h)
                if cut_p is not None:
                    eval_h[cut_p] -= 1
                rec_p, yc, yh, _, _ = _should_recommend_call(
                    eval_h, new_meld_p, s_p, ct_tile=tid, cut_tile=cut_p, vis_after=sim_v
                )
                cand_options.append(
                    {
                        "action": "pon",
                        "label_cn": "碰",
                        "claimed_code": tile_to_code(tid),
                        "claimed_cn": tile_to_cn(tid),
                        "combo_str": f"{tile_to_code(tid)}×2",
                        "shanten_after": s_p,
                        "ukeire_after": u_p,
                        "best_discard_cn": tile_to_cn(cut_p) if cut_p is not None else "",
                        "best_discard_code": tile_to_code(cut_p) if cut_p is not None else "",
                        "yaku_hint": yh,
                        "yaku_confirmed": yc,
                        "should_call": rec_p,
                    }
                )
        if "chi" in kinds or "unknown_call" in kinds:
            seen_chi = set()
            for tid in range(27):
                if 4 - visible[tid] <= 0:
                    continue
                suit_s = (tid // 9) * 9
                rr = tid - suit_s
                combos = []
                if rr >= 2:
                    combos.append((tid - 2, tid - 1))
                if 1 <= rr <= 7:
                    combos.append((tid - 1, tid + 1))
                if rr <= 6:
                    combos.append((tid + 1, tid + 2))
                for a, b in combos:
                    if hand[a] < 1 or hand[b] < 1 or (tid, a, b) in seen_chi:
                        continue
                    seen_chi.add((tid, a, b))
                    sim_h = list(hand)
                    sim_h[a] -= 1
                    sim_h[b] -= 1
                    sim_v = list(visible)
                    sim_v[tid] += 1
                    kuikae_c = {tid}
                    if a == tid + 1 and b == tid + 2 and rr <= 5:
                        kuikae_c.add(tid + 3)
                    elif a == tid - 2 and b == tid - 1 and rr >= 3:
                        kuikae_c.add(tid - 3)
                    new_meld_c = Meld(kind="chi", tiles=[a, b, tid])
                    s_c, u_c, cut_c = _best_post_call_cut(
                        sim_h,
                        sim_v,
                        open_melds + 1,
                        forbidden_discards=kuikae_c,
                        dora_tiles=dora_set,
                        state=state,
                        new_meld=new_meld_c,
                        claimed_tile=tid,
                    )
                    eval_h = list(sim_h)
                    if cut_c is not None:
                        eval_h[cut_c] -= 1
                    rec_c, yc, yh, _, _ = _should_recommend_call(
                        eval_h, new_meld_c, s_c, ct_tile=tid, cut_tile=cut_c, vis_after=sim_v
                    )
                    cand_options.append(
                        {
                            "action": "chi",
                            "label_cn": "吃",
                            "claimed_code": tile_to_code(tid),
                            "claimed_cn": tile_to_cn(tid),
                            "combo_str": f"{tile_to_code(a)}+{tile_to_code(b)}",
                            "shanten_after": s_c,
                            "ukeire_after": u_c,
                            "best_discard_cn": tile_to_cn(cut_c) if cut_c is not None else "",
                            "best_discard_code": tile_to_code(cut_c) if cut_c is not None else "",
                            "yaku_hint": yh,
                            "yaku_confirmed": yc,
                            "should_call": rec_c,
                        }
                    )
        # 优先排序：推荐鸣牌 > 向听更低 > 确定役 > 进张更多
        cand_options.sort(
            key=lambda x: (
                0 if x["should_call"] else 1,
                x["shanten_after"],
                0 if x["yaku_confirmed"] else 1,
                -x["ukeire_after"],
            )
        )
        # 保留最有价值的最多 8 项避免干扰视线
        cand_options = cand_options[:8]

    fallback_action = next(
        (a for a in ("pon", "chi", "kan", "unknown_call") if a in kinds),
        "skip",
    )
    label_map = {"pon": "碰", "chi": "吃", "kan": "杠", "unknown_call": "鸣牌", "skip": "跳过"}
    act_lbl = label_map.get(fallback_action, "鸣牌")
    rec_cands = [c for c in cand_options if c["should_call"]]
    if rec_cands:
        top_c = rec_cands[0]
        cut_s = f"，后切{top_c['best_discard_cn']}" if top_c["best_discard_cn"] else ""
        preview = " / ".join(
            f"{c['label_cn']}{c['claimed_cn']}({c['combo_str']})→{c['shanten_after']}向"
            for c in rec_cands[:3]
        )
        return CallDecision(
            action=top_c["action"],
            label_cn=top_c["label_cn"],
            should_call=True,
            claimed_tile=None,
            shanten_before=s_skip,
            shanten_after=top_c["shanten_after"],
            ukeire_before=u_skip,
            ukeire_after=top_c["ukeire_after"],
            yaku_hint=top_c["yaku_hint"],
            compare_summary=f"跳过 {s_skip}向/{u_skip}枚 · 建议{len(rec_cands)}种来牌鸣牌",
            reason=f"未锁高亮来牌 · 若来 {preview}{cut_s}",
            yaku_confirmed=bool(top_c["yaku_confirmed"]),
            candidate_options=cand_options,
        )
    if cand_options:
        return CallDecision(
            action="skip",
            label_cn="跳过",
            should_call=False,
            claimed_tile=None,
            shanten_before=s_skip,
            shanten_after=s_skip,
            ukeire_before=u_skip,
            ukeire_after=u_skip,
            yaku_hint=yaku_hint_now,
            compare_summary=f"跳过 {s_skip}向/{u_skip}枚 · 候选均不建议鸣牌",
            reason=f"检测到「{act_lbl}」（未锁来牌）：已逐一推演 {len(cand_options)} 种可能，均未推进向听或无确定役，建议跳过",
            candidate_options=cand_options,
        )
    if open_melds == 0 and not y_conf_now:
        return CallDecision(
            action="skip",
            label_cn="跳过",
            should_call=False,
            claimed_tile=claimed_tile,
            shanten_before=s_skip,
            shanten_after=s_skip,
            ukeire_before=u_skip,
            ukeire_after=u_skip,
            yaku_hint=yaku_hint_now,
            compare_summary=f"门清 {s_skip}向/{u_skip}枚",
            reason=f"当前门清{s_skip}向听且{yaku_hint_now}，建议跳过保留立直机会",
            candidate_options=cand_options,
        )
    return CallDecision(
        action="skip",
        label_cn="跳过",
        should_call=False,
        claimed_tile=claimed_tile,
        shanten_before=s_skip,
        shanten_after=s_skip,
        ukeire_before=u_skip,
        ukeire_after=u_skip,
        yaku_hint=yaku_hint_now,
        reason=f"检测到「{act_lbl}」但未定位来牌，请结合「{yaku_hint_now}」判断是否跳过",
        candidate_options=cand_options,
    )

