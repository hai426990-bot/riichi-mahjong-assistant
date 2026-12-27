"""立直麻将局势状态模型 (GameState)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from src.tiles import (
    code_to_tile,
    counts_to_mpsz,
    dora_from_indicator,
    parse_mpsz,
    tile_to_code,
)


@dataclass
class Meld:
    """副露信息 (吃/碰/明杠/暗杠)."""

    kind: str  # "chi" | "pon" | "kan" | "ankan"
    tiles: List[int]


@dataclass
class GameState:
    """单帧识别并聚合后的立直麻将完整局势."""

    hand_counts: List[int] = field(default_factory=lambda: [0] * 34)
    aka_in_hand: List[str] = field(default_factory=list)  # 如 ["0m", "0p"]
    melds: List[Meld] = field(default_factory=list)
    opponent_melds: Dict[str, List[int]] = field(
        default_factory=lambda: {
            "shimocha": [],
            "toimen": [],
            "kamicha": [],
        }
    )

    # 场况信息 (Phase 2/3 视觉识别可逐步填充)
    dora_indicators: List[int] = field(default_factory=list)
    discards: Dict[str, List[int]] = field(
        default_factory=lambda: {
            "self": [],
            "shimocha": [],
            "toimen": [],
            "kamicha": [],
        }
    )
    riichi_players: Set[str] = field(default_factory=set)
    round_wind: int = 27  # 27=东, 28=南
    seat_wind: int = 27   # 27=东, 28=南, 29=西, 30=北
    tiles_left: Optional[int] = None

    @classmethod
    def from_mpsz(
        cls,
        hand_str: str,
        dora_str: str = "",
        visible_str: str = "",
        open_melds: int = 0,
    ) -> "GameState":
        """便捷构造：从 MPSZ 字符串创建局势（用于 CLI 测试与回放）。"""
        hand_counts, akas = parse_mpsz(hand_str)
        dora_indicators: List[int] = []
        if dora_str:
            dora_cnts, _ = parse_mpsz(dora_str)
            for tid, c in enumerate(dora_cnts):
                dora_indicators.extend([tid] * c)

        discards = {"self": [], "shimocha": [], "toimen": [], "kamicha": []}
        if visible_str:
            vis_cnts, _ = parse_mpsz(visible_str)
            for tid, c in enumerate(vis_cnts):
                discards["toimen"].extend([tid] * c)

        # 如果只指定了副露组数，用占位副露记录组数供向听计算使用
        melds = [Meld(kind="pon", tiles=[]) for _ in range(open_melds)]
        return cls(
            hand_counts=hand_counts,
            aka_in_hand=akas,
            melds=melds,
            dora_indicators=dora_indicators,
            discards=discards,
        )

    @property
    def hand_size(self) -> int:
        return sum(self.hand_counts)

    @property
    def open_meld_count(self) -> int:
        return len(self.melds)

    @property
    def dora_tiles(self) -> List[int]:
        return [dora_from_indicator(ind) for ind in self.dora_indicators]

    def visible_counts(self) -> List[int]:
        """统计全局所有可见牌的数量（手牌 + 副露 + 各家牌河 + 宝牌指示牌）。"""
        vis = list(self.hand_counts)
        for m in self.melds:
            for t in m.tiles:
                vis[t] += 1
        for opp_tiles in self.opponent_melds.values():
            for t in opp_tiles:
                if 0 <= t < 34:
                    vis[t] += 1
        for river in self.discards.values():
            for t in river:
                vis[t] += 1
        for ind in self.dora_indicators:
            vis[ind] += 1
        return vis

    def remaining_tile_count(self, tile_id: int) -> int:
        """某张牌在牌山/他家手中最多还剩几张。"""
        vis = self.visible_counts()[tile_id]
        return max(0, 4 - vis)

    def genbutsu_against_riichi(self) -> Set[int]:
        """返回对所有已立直家均为现物（绝对安全牌）的牌集合。"""
        if not self.riichi_players:
            return set()
        safe: Optional[Set[int]] = None
        for seat in self.riichi_players:
            river_set = set(self.discards.get(seat, []))
            safe = river_set if safe is None else (safe & river_set)
        return safe or set()

    def validate(self) -> Tuple[bool, str]:
        """基础合法性校验，过滤截图动画期间的误识别帧。"""
        expected_discard_size = 14 - 3 * self.open_meld_count
        expected_wait_size = 13 - 3 * self.open_meld_count
        if self.hand_size not in (expected_discard_size, expected_wait_size):
            return (
                False,
                f"手牌张数({self.hand_size})与副露数({self.open_meld_count})不匹配",
            )
        vis = self.visible_counts()
        for tid, cnt in enumerate(vis):
            if cnt > 4:
                return False, f"牌 {tile_to_code(tid)} 可见数超过 4 张 ({cnt})"
        return True, "ok"

    def signature(self) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        """用于防抖比对的轻量状态签名。"""
        return (tuple(self.hand_counts), tuple(self.dora_indicators))

    def __str__(self) -> str:
        return f"Hand({counts_to_mpsz(self.hand_counts)}, melds={self.open_meld_count})"
