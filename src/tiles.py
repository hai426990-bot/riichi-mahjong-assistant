"""日本立直麻将牌面编码与解析工具 (34种标准牌 + 赤宝牌)."""

from __future__ import annotations

from typing import Iterable, List, Tuple

# 34 种标准牌索引约定:
# 0..8   -> 1m..9m (万子)
# 9..17  -> 1p..9p (筒子)
# 18..26 -> 1s..9s (索子)
# 27..33 -> 1z..7z (東南西北白發中)

SUIT_OFFSETS = {"m": 0, "p": 9, "s": 18, "z": 27}
OFFSET_SUITS = ("m", "p", "s", "z")

HONOR_CN = ("东", "南", "西", "北", "白", "发", "中")
NUM_CN = ("一", "二", "三", "四", "五", "六", "七", "八", "九")
SUIT_CN = {"m": "万", "p": "筒", "s": "索"}

# 十三幺 (国士无双) 所需的 13 种幺九牌索引
TERMINALS_AND_HONORS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


def tile_to_code(tile_id: int) -> str:
    """将 0..33 索引转换为标准 MPSZ 代码 (如 0 -> '1m', 33 -> '7z')."""
    if not 0 <= tile_id < 34:
        raise ValueError(f"无效牌索引: {tile_id}")
    suit_idx, rank = divmod(tile_id, 9)
    return f"{rank + 1}{OFFSET_SUITS[suit_idx]}"


def tile_to_cn(tile_id: int) -> str:
    """将 0..33 索引转换为中文牌名 (如 0 -> '一万', 33 -> '中')."""
    if not 0 <= tile_id < 34:
        raise ValueError(f"无效牌索引: {tile_id}")
    if tile_id >= 27:
        return HONOR_CN[tile_id - 27]
    suit_idx, rank = divmod(tile_id, 9)
    return f"{NUM_CN[rank]}{SUIT_CN[OFFSET_SUITS[suit_idx]]}"


def code_to_tile(code: str) -> Tuple[int, bool]:
    """
    将单张牌代码转换为 (tile_id, is_aka)。
    支持 '0m'/'0p'/'0s' 或 '5mr'/'5pr'/'5sr' 表示赤宝牌。
    """
    s = code.strip().lower()
    is_aka = False
    if s.endswith("r") and len(s) == 3:
        is_aka = True
        s = s[:-1]
    if len(s) != 2 or s[1] not in SUIT_OFFSETS or not s[0].isdigit():
        raise ValueError(f"无法解析牌代码: {code!r}")

    num = int(s[0])
    suit = s[1]
    if num == 0:
        if suit == "z":
            raise ValueError("字牌没有赤宝牌 0z")
        is_aka = True
        num = 5
    max_num = 7 if suit == "z" else 9
    if not 1 <= num <= max_num:
        raise ValueError(f"牌面数字越界: {code!r}")

    return SUIT_OFFSETS[suit] + (num - 1), is_aka


def parse_mpsz(expr: str) -> Tuple[List[int], List[str]]:
    """
    解析 MPSZ 紧凑字符串 (例如 '123m406p789s11223z')。
    返回:
        counts: 长度为 34 的计数数组
        akas: 赤宝牌代码列表 (如 ['0p'])
    """
    counts = [0] * 34
    akas: List[str] = []
    buf: List[int] = []

    cleaned = expr.replace(" ", "").replace(",", "").lower()
    for ch in cleaned:
        if ch.isdigit():
            buf.append(int(ch))
        elif ch in SUIT_OFFSETS:
            if not buf:
                raise ValueError(f"花色 '{ch}' 前缺少数字: {expr!r}")
            max_num = 7 if ch == "z" else 9
            for n in buf:
                if n == 0:
                    if ch == "z":
                        raise ValueError("字牌不支持 0z")
                    counts[SUIT_OFFSETS[ch] + 4] += 1
                    akas.append(f"0{ch}")
                elif 1 <= n <= max_num:
                    counts[SUIT_OFFSETS[ch] + (n - 1)] += 1
                else:
                    raise ValueError(f"牌面 '{n}{ch}' 越界")
            buf.clear()
        else:
            raise ValueError(f"无法识别字符 {ch!r} in {expr!r}")

    if buf:
        raise ValueError(f"末尾数字缺少花色后缀: {expr!r}")

    return counts, akas


def counts_to_mpsz(counts: Iterable[int]) -> str:
    """将 34 长度计数数组格式化为 MPSZ 字符串。"""
    arr = list(counts)
    parts: List[str] = []
    for suit, offset in SUIT_OFFSETS.items():
        limit = 7 if suit == "z" else 9
        digits = "".join(str(i + 1) * arr[offset + i] for i in range(limit))
        if digits:
            parts.append(f"{digits}{suit}")
    return "".join(parts)


def dora_from_indicator(indicator_id: int) -> int:
    """根据宝牌指示牌计算实际宝牌索引 (立直麻将规则)."""
    if indicator_id < 27:
        suit_start = (indicator_id // 9) * 9
        return suit_start + ((indicator_id - suit_start + 1) % 9)
    if indicator_id < 31:  # 東南西北循环
        return 27 + ((indicator_id - 27 + 1) % 4)
    # 白發中循环
    return 31 + ((indicator_id - 31 + 1) % 3)
