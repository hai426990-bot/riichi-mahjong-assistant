"""统一决策引擎接口定义（便于后续平滑接入 Mortal / Akochan 等外部 AI）."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List

from src.state import GameState
from src.tiles import tile_to_cn, tile_to_code


@dataclass
class DiscardAdvice:
    """单条出牌建议。"""

    discard_tile: int
    shanten_after: int
    ukeire_count: int
    ukeire_tiles: List[int] = field(default_factory=list)
    score: float = 0.0
    tags: List[str] = field(default_factory=list)
    reason: str = ""
    good_wait_score: float = 0.0
    is_tsumo: bool = False
    is_aka_discard: bool = False
    furiten: bool = False
    avg_tenpai_waits: float = 0.0
    wait_shape_label: str = ""
    is_katagari: bool = False
    all_no_yaku_damaten: bool = False
    why_short: str = ""
    wait_detail: Dict[str, Any] = field(default_factory=dict)

    @property
    def tile_code(self) -> str:
        if self.is_tsumo or self.discard_tile < 0:
            return "TSUMO"
        return tile_to_code(self.discard_tile)

    @property
    def tile_cn(self) -> str:
        if self.is_tsumo or self.discard_tile < 0:
            return "自摸和牌"
        return tile_to_cn(self.discard_tile)


class MahjongEngine(ABC):
    """决策引擎抽象基类。"""

    @abstractmethod
    def evaluate(self, state: GameState, top_k: int = 5) -> List[DiscardAdvice]:
        """根据当前局势返回按推荐度排序的 Top-K 出牌建议。"""
        raise NotImplementedError
