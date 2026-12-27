"""Windows 画面采集、窗口定位、归一化 ROI 裁剪与状态防抖模块."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_DPI_INITIALIZED = False


def _enable_dpi_awareness() -> None:
    """启用 Windows DPI 感知，避免 125%/150% 缩放下 Edge 窗口坐标与 mss 物理像素不一致。"""
    global _DPI_INITIALIZED
    if _DPI_INITIALIZED:
        return
    try:
        # Per-Monitor DPI Aware v2 (Windows 10 1703+)
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        _DPI_INITIALIZED = True
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
            _DPI_INITIALIZED = True
        except Exception:
            pass


def _parse_keywords(title_keyword: str) -> List[str]:
    return [kw.strip().lower() for kw in title_keyword.split(",") if kw.strip()]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


DEFAULT_EXCLUDE_KEYWORDS: Tuple[str, ...] = (
    "立直麻将",
    "MajsoulOverlay",
    "雀魂辅助助手",
    "辅助助手",
    "powershell",
    "cmd.exe",
    "windows terminal",
    "antigravity",
    "visual studio code",
)

_BROWSER_TITLE_HINTS: Tuple[str, ...] = (
    "microsoft edge",
    "google chrome",
    "chrome",
    "firefox",
    "brave",
    "opera",
    "chromium",
)


def _is_excluded_window_title(
    title: str,
    exclude_keywords: Tuple[str, ...] = DEFAULT_EXCLUDE_KEYWORDS,
) -> bool:
    title_lower = title.lower()
    return any(ek.lower() in title_lower for ek in exclude_keywords if ek)


def _window_candidate_sort_key(
    priority_idx: int,
    area: int,
    title: str,
) -> Tuple[int, int, int]:
    """排序优先级：关键字顺序 -> 浏览器窗口优先于普通终端/笔记 -> 窗口面积降序。"""
    title_lower = title.lower()
    browser_rank = 0 if any(h in title_lower for h in _BROWSER_TITLE_HINTS) else 1
    return (priority_idx, browser_rank, -area)


def find_window_info(
    title_keyword: str,
    exclude_keywords: Tuple[str, ...] = DEFAULT_EXCLUDE_KEYWORDS,
    client_area: bool = True,
) -> Tuple[Optional[Dict[str, int]], str, int]:
    """
    通过 Win32 API 按逗号分隔的优先级关键字查找可见、未最小化的目标窗口。
    返回: (rect_or_none, matched_title, hwnd_or_0)
    """
    keywords = _parse_keywords(title_keyword)
    if not keywords:
        return None, "", 0

    _enable_dpi_awareness()
    user32 = ctypes.windll.user32

    # 收集候选: (priority_idx, browser_rank, -area, rect, title, hwnd)
    candidates: List[Tuple[int, int, int, Dict[str, int], str, int]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _enum_proc(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        try:
            if user32.IsIconic(hwnd):
                return True
        except Exception:
            pass

        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        title_lower = title.lower()

        if _is_excluded_window_title(title, exclude_keywords):
            return True

        priority_idx: Optional[int] = None
        for idx, kw in enumerate(keywords):
            if kw in title_lower:
                priority_idx = idx
                break
        if priority_idx is None:
            return True

        rect_dict: Optional[Dict[str, int]] = None
        if client_area:
            try:
                crect = wintypes.RECT()
                if user32.GetClientRect(hwnd, ctypes.byref(crect)):
                    pt = wintypes.POINT(crect.left, crect.top)
                    if user32.ClientToScreen(hwnd, ctypes.byref(pt)):
                        cw = int(crect.right - crect.left)
                        ch = int(crect.bottom - crect.top)
                        if cw > 100 and ch > 100:
                            rect_dict = {
                                "left": int(pt.x),
                                "top": int(pt.y),
                                "width": cw,
                                "height": ch,
                            }
            except Exception:
                rect_dict = None

        if rect_dict is None:
            wrect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(wrect))
            ww = int(wrect.right - wrect.left)
            wh = int(wrect.bottom - wrect.top)
            if ww > 100 and wh > 100:
                rect_dict = {
                    "left": int(wrect.left),
                    "top": int(wrect.top),
                    "width": ww,
                    "height": wh,
                }

        if rect_dict is not None:
            area = rect_dict["width"] * rect_dict["height"]
            p_idx, b_rank, neg_area = _window_candidate_sort_key(priority_idx, area, title)
            candidates.append((p_idx, b_rank, neg_area, rect_dict, title, int(hwnd)))
        return True

    user32.EnumWindows(_enum_proc, 0)
    if not candidates:
        return None, "", 0
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    _, _, _, best_rect, best_title, best_hwnd = candidates[0]
    return best_rect, best_title, best_hwnd


def find_window_rect_with_title(
    title_keyword: str,
    exclude_keywords: Tuple[str, ...] = DEFAULT_EXCLUDE_KEYWORDS,
    client_area: bool = True,
) -> Tuple[Optional[Dict[str, int]], str]:
    """返回: (rect_or_none, matched_title)"""
    rect, title, _ = find_window_info(
        title_keyword=title_keyword,
        exclude_keywords=exclude_keywords,
        client_area=client_area,
    )
    return rect, title


def grab_window_bgr(hwnd: int, client_area: bool = True) -> Optional[np.ndarray]:
    """
    通过 Win32 PrintWindow (PW_RENDERFULLCONTENT=2) 抓取指定窗口图像，
    即使窗口被其他程序/助手弹窗遮挡也能无损获取真实画面；失败或全黑返回 None。
    """
    if not hwnd:
        return None
    _enable_dpi_awareness()
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32

    try:
        if not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return None
        wrect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(wrect)):
            return None
        ww = int(wrect.right - wrect.left)
        wh = int(wrect.bottom - wrect.top)
        if ww <= 100 or wh <= 100:
            return None

        ox = oy = 0
        cw, ch = ww, wh
        if client_area:
            crect = wintypes.RECT()
            if user32.GetClientRect(hwnd, ctypes.byref(crect)):
                pt = wintypes.POINT(crect.left, crect.top)
                if user32.ClientToScreen(hwnd, ctypes.byref(pt)):
                    cw_tmp = int(crect.right - crect.left)
                    ch_tmp = int(crect.bottom - crect.top)
                    ox_tmp = int(pt.x - wrect.left)
                    oy_tmp = int(pt.y - wrect.top)
                    if (
                        cw_tmp > 100
                        and ch_tmp > 100
                        and 0 <= ox_tmp
                        and 0 <= oy_tmp
                        and ox_tmp + cw_tmp <= ww
                        and oy_tmp + ch_tmp <= wh
                    ):
                        ox, oy, cw, ch = ox_tmp, oy_tmp, cw_tmp, ch_tmp

        hdc_win = user32.GetWindowDC(hwnd)
        if not hdc_win:
            return None
        hdc_mem = None
        hbmp = None
        old_obj = None
        try:
            hdc_mem = gdi32.CreateCompatibleDC(hdc_win)
            if not hdc_mem:
                return None
            hbmp = gdi32.CreateCompatibleBitmap(hdc_win, ww, wh)
            if not hbmp:
                return None
            old_obj = gdi32.SelectObject(hdc_mem, hbmp)
            ok = user32.PrintWindow(hwnd, hdc_mem, 2)  # PW_RENDERFULLCONTENT
            if not ok:
                return None
            bmi = _BITMAPINFOHEADER(
                ctypes.sizeof(_BITMAPINFOHEADER), ww, -wh, 1, 32, 0, 0, 0, 0, 0, 0
            )
            buf = (ctypes.c_ubyte * (ww * wh * 4))()
            copied = gdi32.GetDIBits(hdc_mem, hbmp, 0, wh, buf, ctypes.byref(bmi), 0)
            if copied == 0:
                return None
            full = np.frombuffer(buf, dtype=np.uint8).reshape((wh, ww, 4))[:, :, :3]
            crop = full[oy : oy + ch, ox : ox + cw].copy()
            # 全黑/空帧或 WebGL 画布休眠黑屏检测（交由 mss 回退）
            ch_y1, ch_y2 = int(ch * 0.25), int(ch * 0.75)
            cx_x1, cx_x2 = int(cw * 0.25), int(cw * 0.75)
            if (
                float(crop[::16, ::16].std()) < 1.5
                or float(crop[ch_y1:ch_y2:12, cx_x1:cx_x2:12].std()) < 2.0
            ):
                return None
            return crop
        finally:
            if hdc_mem and old_obj:
                gdi32.SelectObject(hdc_mem, old_obj)
            if hbmp:
                gdi32.DeleteObject(hbmp)
            if hdc_mem:
                gdi32.DeleteDC(hdc_mem)
            user32.ReleaseDC(hwnd, hdc_win)
    except Exception:
        return None


def is_region_unoccluded(hwnd: int, rect: Dict[str, int]) -> bool:
    """
    采样检查目标矩形区域在屏幕上是否完全未被其他窗口遮挡（归属 hwnd 顶层窗口）。
    未遮挡时可直接使用超低开销的 mss 区域截屏，避免频繁调用 PrintWindow 影响 WebGL。
    """
    if not hwnd:
        return False
    _enable_dpi_awareness()
    user32 = ctypes.windll.user32
    GA_ROOT = 2
    try:
        left = int(rect["left"])
        top = int(rect["top"])
        width = max(1, int(rect["width"]))
        height = max(1, int(rect["height"]))
        sample_y = top + int(round(height * 0.55))
        for frac in (0.20, 0.50, 0.80):
            pt = wintypes.POINT(left + int(round(width * frac)), sample_y)
            hit = user32.WindowFromPoint(pt)
            if not hit:
                return False
            root = user32.GetAncestor(hit, GA_ROOT)
            if int(root or hit) != int(hwnd):
                return False
        return True
    except Exception:
        return False


def find_window_rect(
    title_keyword: str,
    exclude_keywords: Tuple[str, ...] = DEFAULT_EXCLUDE_KEYWORDS,
    client_area: bool = True,
) -> Optional[Dict[str, int]]:
    """
    通过 Win32 API 按标题关键字查找可见游戏窗口的屏幕坐标。
    返回 {'left': x, 'top': y, 'width': w, 'height': h}，未找到返回 None。
    """
    rect, _ = find_window_rect_with_title(
        title_keyword=title_keyword,
        exclude_keywords=exclude_keywords,
        client_area=client_area,
    )
    return rect


def crop_normalized_roi(
    frame_bgr: np.ndarray, roi_ratio: Tuple[float, float, float, float]
) -> np.ndarray:
    """按归一化比例 [x, y, w, h] 裁剪图像，兼容窗口缩放与不同分辨率。"""
    h, w = frame_bgr.shape[:2]
    rx, ry, rw, rh = roi_ratio
    x1 = max(0, min(w - 1, int(round(rx * w))))
    y1 = max(0, min(h - 1, int(round(ry * h))))
    x2 = max(x1 + 1, min(w, int(round((rx + rw) * w))))
    y2 = max(y1 + 1, min(h, int(round((ry + rh) * h))))
    return frame_bgr[y1:y2, x1:x2]


class ScreenCapturer:
    """基于 mss 的低开销屏幕/窗口截屏器。"""

    def __init__(self, window_title_keyword: str = "", monitor_index: int = 1) -> None:
        self.window_title_keyword = window_title_keyword
        self.monitor_index = monitor_index
        try:
            import mss
        except ImportError as exc:
            raise RuntimeError(
                "缺少 mss 库，请先运行: pip install -r requirements.txt"
            ) from exc
        self._sct = mss.mss()

    def grab_bgr(self) -> np.ndarray:
        """抓取一帧 BGR 图像 (OpenCV 格式)。"""
        region = find_window_rect(self.window_title_keyword)
        if region is None:
            monitors = self._sct.monitors
            idx = min(max(1, self.monitor_index), len(monitors) - 1)
            region = monitors[idx]
        raw = self._sct.grab(region)
        # mss 返回 BGRA，去掉 Alpha 通道
        return np.asarray(raw)[:, :, :3].copy()

    def close(self) -> None:
        """显式释放 mss 截图上下文与底层 GDI 资源。"""
        if getattr(self, "_sct", None) is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None

    def __enter__(self) -> "ScreenCapturer":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()


class StateDebouncer:
    """
    状态防抖器：要求连续 N 帧识别出的牌面签名完全一致才放行，
    避免摸牌/切牌动画或特效闪烁导致的误判。
    """

    def __init__(self, required_stable_frames: int = 2) -> None:
        self.required_stable_frames = max(1, required_stable_frames)
        self._last_sig = None
        self._streak = 0
        self._emitted_sig = None

    def update(self, signature) -> bool:
        """如果当前签名刚达到稳定且与上次已触发的签名不同，返回 True。"""
        if signature == self._last_sig:
            self._streak += 1
        else:
            self._last_sig = signature
            self._streak = 1

        if self._streak >= self.required_stable_frames and signature != self._emitted_sig:
            self._emitted_sig = signature
            return True
        return False


class HandStabilizer:
    """
    手牌建议时序稳定器：
    - 完整合法手牌需连续稳定 required_stable_frames 帧才确认切换（无历史建议且置信度足够高时可即时确认）
    - 在动画/悬停/短暂遮挡导致不完整或抖动帧时，短暂保持上次确认结果（最多 hold_seconds 秒）
    """

    def __init__(
        self,
        required_stable_frames: int = 2,
        hold_seconds: float = 2.5,
        high_conf_instant: float = 0.88,
    ) -> None:
        self.required_stable_frames = max(1, required_stable_frames)
        self.hold_seconds = max(0.0, float(hold_seconds))
        self.high_conf_instant = float(high_conf_instant)
        self._last_sig: Any = None
        self._streak: int = 0
        self._confirmed_sig: Any = None
        self._confirmed_payload: Any = None
        self._confirmed_at: float = 0.0

    def reset(self) -> None:
        self._last_sig = None
        self._streak = 0
        self._confirmed_sig = None
        self._confirmed_payload = None
        self._confirmed_at = 0.0

    def update(
        self,
        signature: Any,
        payload: Any,
        is_valid_complete: bool,
        mean_conf: float = 0.0,
        now: Optional[float] = None,
    ) -> Tuple[Any, bool]:
        """
        返回: (effective_payload_or_none, is_held)
        is_held=True 表示当前返回的是因瞬态波动而短暂保持的历史确认结果。
        """
        ts = time.monotonic() if now is None else float(now)

        if is_valid_complete and signature is not None:
            if signature == self._last_sig:
                self._streak += 1
            else:
                self._last_sig = signature
                self._streak = 1

            instant_ok = self._confirmed_payload is None and mean_conf >= self.high_conf_instant
            if (
                signature == self._confirmed_sig
                or self._streak >= self.required_stable_frames
                or instant_ok
            ):
                self._confirmed_sig = signature
                self._confirmed_payload = payload
                self._confirmed_at = ts
                return payload, False

            # 新手牌尚未达到连续稳定帧数，暂时保持旧结果
            if (
                self._confirmed_payload is not None
                and (ts - self._confirmed_at) <= self.hold_seconds
            ):
                return self._confirmed_payload, True
            return None, False

        # 非完整/异常帧：清空待确认计数，并在保持窗口内维持上次有效结果
        self._last_sig = None
        self._streak = 0
        if (
            self._confirmed_payload is not None
            and (ts - self._confirmed_at) <= self.hold_seconds
        ):
            return self._confirmed_payload, True

        self._confirmed_sig = None
        self._confirmed_payload = None
        return None, False
