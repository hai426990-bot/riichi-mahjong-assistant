"""贴合 Edge 雀魂浏览器窗口的透明鼠标穿透叠加层（DPI 感知 + 防截屏自污染 + 前台自动显隐）."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import tkinter as tk
from typing import Any, Callable, Dict, List, Optional

from src.capture import _enable_dpi_awareness, find_window_info

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011
GA_ROOT = 2

HWND_TOPMOST = -1
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040
TRANSPARENT_KEY = "#010203"


def _get_top_hwnd(root: tk.Tk) -> int:
    user32 = ctypes.windll.user32
    inner = int(root.winfo_id())
    top = int(user32.GetAncestor(inner, GA_ROOT) or inner)
    return top


def _configure_overlay_window(root: tk.Tk) -> int:
    """
    对 Tkinter 顶层 HWND（必须用 GA_ROOT，而非 inner winfo_id）设置：
      1. 鼠标完全穿透 + 不抢焦点 + 不出现在 Alt-Tab
      2. WDA_EXCLUDEFROMCAPTURE：对 mss/PrintWindow 截屏不可见，避免识别器自污染
    """
    user32 = ctypes.windll.user32
    top_hwnd = _get_top_hwnd(root)
    try:
        style = user32.GetWindowLongW(top_hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(
            top_hwnd,
            GWL_EXSTYLE,
            style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
        )
    except Exception:
        pass
    try:
        user32.SetWindowDisplayAffinity(top_hwnd, WDA_EXCLUDEFROMCAPTURE)
    except Exception:
        pass
    return top_hwnd


class BrowserBoxOverlay:
    """
    必须在主线程运行（Windows Tkinter 要求）。
    直接贴合 Edge「雀魂」客户区物理像素，零独立弹窗、鼠标完全穿透、
    截屏不可见（不污染识别），切走标签页或切换到其他软件时自动隐藏。
    """

    def __init__(
        self,
        get_state_fn: Callable[[], Dict[str, Any]],
        window_keyword: str = "雀魂,Mahjong Soul,Majsoul",
        always_show_when_matched: bool = False,
        refresh_ms: int = 220,
    ) -> None:
        self.get_state_fn = get_state_fn
        self.window_keyword = window_keyword
        self.always_show_when_matched = always_show_when_matched
        self.refresh_ms = max(100, int(refresh_ms))
        self._stop = False
        self._root: Optional[tk.Tk] = None
        self.overlay_hwnd: int = 0

    def stop(self) -> None:
        self._stop = True

    def run_forever(self) -> None:
        # 必须在 tk.Tk() 创建前启用 DPI 感知，确保 125%/150% 缩放下与 Win32 客户区物理像素 1:1 对齐
        _enable_dpi_awareness()
        user32 = ctypes.windll.user32

        root = tk.Tk()
        self._root = root
        root.title("MajsoulOverlay")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-transparentcolor", TRANSPARENT_KEY)
        root.configure(bg=TRANSPARENT_KEY)

        canvas = tk.Canvas(
            root,
            bg=TRANSPARENT_KEY,
            highlightthickness=0,
            bd=0,
        )
        canvas.pack(fill=tk.BOTH, expand=True)

        # 显式声明 64 位 SetWindowPos 签名，避免 HWND_TOPMOST=-1 被截断为 32 位导致定位失败
        user32.SetWindowPos.argtypes = [
            ctypes.wintypes.HWND,
            ctypes.wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
        ]
        user32.SetWindowPos.restype = ctypes.wintypes.BOOL
        hwnd_topmost = ctypes.wintypes.HWND(HWND_TOPMOST)

        root.geometry("400x200+0+0")
        root.withdraw()
        root.update_idletasks()
        top_hwnd = _configure_overlay_window(root)
        self.overlay_hwnd = top_hwnd
        last_geom = (0, 0, 0, 0)
        last_render_sig: Optional[str] = None
        is_visible = False

        def _hide() -> None:
            nonlocal is_visible, last_render_sig
            if is_visible:
                user32.ShowWindow(ctypes.wintypes.HWND(top_hwnd), 0)  # SW_HIDE
                is_visible = False
                last_render_sig = None

        def _place_physical(left: int, top: int, width: int, height: int) -> None:
            nonlocal last_geom, is_visible
            geom = (left, top, width, height)
            if (not is_visible) or (geom != last_geom):
                if not is_visible:
                    user32.ShowWindow(ctypes.wintypes.HWND(top_hwnd), 4)  # SW_SHOWNOACTIVATE
                    is_visible = True
                root.geometry(f"{width}x{height}+{left}+{top}")
                root.update_idletasks()
                ok = bool(
                    user32.SetWindowPos(
                        ctypes.wintypes.HWND(top_hwnd),
                        hwnd_topmost,
                        int(left),
                        int(top),
                        int(width),
                        int(height),
                        SWP_NOACTIVATE | SWP_SHOWWINDOW,
                    )
                )
                if ok:
                    last_geom = geom
                # 显示/调整尺寸后确保穿透与防截屏标记依然生效
                _configure_overlay_window(root)

        def refresh() -> None:
            nonlocal last_render_sig
            if self._stop:
                root.destroy()
                return

            rect, _title, target_hwnd = find_window_info(
                self.window_keyword,
                client_area=True,
            )
            if rect is None or not target_hwnd:
                _hide()
                root.after(self.refresh_ms, refresh)
                return

            if not self.always_show_when_matched:
                fg_hwnd = int(user32.GetForegroundWindow() or 0)
                if fg_hwnd not in (int(target_hwnd), int(top_hwnd)):
                    _hide()
                    root.after(self.refresh_ms, refresh)
                    return

            left = int(rect["left"])
            top = int(rect["top"])
            width = max(200, int(rect["width"]))
            height = max(150, int(rect["height"]))
            was_visible = is_visible
            _place_physical(left, top, width, height)

            data = self.get_state_fn()
            sig_obj = (
                left,
                top,
                width,
                height,
                data.get("hand_roi"),
                data.get("hand_mpsz"),
                data.get("is_held"),
                data.get("detected_count"),
                data.get("template_count"),
                data.get("message"),
                data.get("global_visible_count"),
                data.get("auto_discards"),
                data.get("advices"),
                data.get("waiting_info"),
                data.get("yaku_directions"),
                data.get("call_prompt"),
                data.get("call_advice"),
                data.get("slots"),
                data.get("recorder_summary"),
            )
            try:
                cur_sig = json.dumps(sig_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            except Exception:
                cur_sig = None
            if was_visible and cur_sig is not None and cur_sig == last_render_sig:
                root.after(self.refresh_ms, refresh)
                return
            last_render_sig = cur_sig

            canvas.delete("all")
            hand_roi = data.get("hand_roi", [0.1604, 0.8315, 0.6308, 0.1685])
            rx, ry, rw, rh = hand_roi
            roi_x1 = int(round(rx * width))
            roi_y1 = int(round(ry * height))
            roi_w = max(1, int(round(rw * width)))
            roi_h = max(1, int(round(rh * height)))

            advices: List[Dict[str, Any]] = data.get("advices", [])
            wait_info: Optional[Dict[str, Any]] = data.get("waiting_info")
            call_prompt: Optional[Dict[str, Any]] = data.get("call_prompt")
            call_advice: Optional[Dict[str, Any]] = data.get("call_advice")
            slots: List[Dict[str, Any]] = data.get("slots", [])

            best_adv = advices[0] if advices else None
            is_tsumo = bool(best_adv and best_adv.get("is_tsumo"))
            best_code = best_adv.get("tile_code") if (best_adv and not is_tsumo) else None
            is_aka_discard = bool(best_adv.get("is_aka_discard")) if best_adv else False

            # 吃/碰/杠/立直/荣和/跳过动作栏叠加提示（纯视觉指引，点击完全穿透）
            if call_prompt and call_prompt.get("active"):
                rec_action = call_advice.get("action") if call_advice else None
                rec_label = call_advice.get("label_cn", "") if call_advice else ""
                claimed_nb = call_prompt.get("claimed_tile_norm_box")
                claimed_code = call_prompt.get("claimed_tile_code")
                if claimed_nb:
                    cx1 = int(round(claimed_nb[0] * width))
                    cy1 = int(round(claimed_nb[1] * height))
                    cx2 = int(round(claimed_nb[2] * width))
                    cy2 = int(round(claimed_nb[3] * height))
                    canvas.create_rectangle(
                        cx1 - 2, cy1 - 2, cx2 + 2, cy2 + 2,
                        outline="#fbbf24", width=3,
                    )
                    if claimed_code:
                        canvas.create_rectangle(
                            cx1, max(2, cy1 - 20), cx1 + 52, max(20, cy1 - 1),
                            fill="#78350f", outline="#fbbf24", width=1,
                        )
                        canvas.create_text(
                            cx1 + 26, max(11, cy1 - 10),
                            text=f"来 {claimed_code}",
                            fill="#fef08a",
                            font=("Microsoft YaHei", 9, "bold"),
                        )

                btns = call_prompt.get("buttons", [])
                for b in btns:
                    nb = b.get("norm_box")
                    if not nb:
                        continue
                    bx1 = int(round(nb[0] * width))
                    by1 = int(round(nb[1] * height))
                    bx2 = int(round(nb[2] * width))
                    by2 = int(round(nb[3] * height))
                    bcx = (bx1 + bx2) // 2
                    bkind = b.get("kind", "")
                    is_recommended = bool(
                        rec_action
                        and (
                            bkind == rec_action
                            or (rec_action in ("pon", "chi", "kan") and bkind == "unknown_call")
                        )
                    )
                    if is_recommended:
                        combo_codes_btn = list((call_advice or {}).get("combo_codes") or [])
                        pill_txt = f"推荐: {rec_label}"
                        if rec_action == "chi" and combo_codes_btn:
                            pill_txt = f"推荐: 吃({'+'.join(combo_codes_btn[:2])})"
                        half_w = max(54, int(len(pill_txt) * 8.5 + 14))
                        canvas.create_rectangle(
                            bx1 - 4, by1 - 4, bx2 + 4, by2 + 4,
                            outline="#10b981", width=5,
                        )
                        canvas.create_rectangle(
                            bcx - half_w, max(2, by1 - 34), bcx + half_w, max(28, by1 - 6),
                            fill="#065f46", outline="#34d399", width=2,
                        )
                        canvas.create_text(
                            bcx, max(15, by1 - 20),
                            text=pill_txt,
                            fill="#ffffff",
                            font=("Microsoft YaHei", 11, "bold"),
                        )
                    else:
                        canvas.create_rectangle(
                            bx1, by1, bx2, by2,
                            outline="#64748b", width=2, dash=(6, 4),
                        )

            # 无切分结果时才绘出淡青色 ROI 参考虚线框
            if not slots:
                canvas.create_rectangle(
                    roi_x1,
                    roi_y1,
                    roi_x1 + roi_w,
                    roi_y1 + roi_h,
                    outline="#38bdf8",
                    width=2,
                    dash=(8, 6),
                )

            call_active = bool(call_prompt and call_prompt.get("active"))
            call_combo_idxs: set = set()
            post_call_cut_idx: Optional[int] = None
            if call_active and call_advice and call_advice.get("should_call"):
                rem_codes = list(call_advice.get("combo_codes") or [])
                for i, s in enumerate(slots):
                    sc = s.get("code") or ""
                    if sc in rem_codes:
                        call_combo_idxs.add(i)
                        rem_codes.remove(sc)
                pc_code = call_advice.get("best_discard_code") or ""
                if pc_code:
                    # 优先选非赤五且未用于吃/碰组合的槽位
                    for i, s in enumerate(slots):
                        if i not in call_combo_idxs and s.get("code") == pc_code and not s.get("is_aka"):
                            post_call_cut_idx = i
                            break
                    if post_call_cut_idx is None:
                        for i, s in enumerate(slots):
                            if i not in call_combo_idxs and s.get("code") == pc_code:
                                post_call_cut_idx = i
                                break

            highlighted_idx: Optional[int] = None
            if not call_active and best_code:
                if best_code in ("5m", "5p", "5s") and not is_aka_discard:
                    for i, s in enumerate(slots):
                        if s.get("code") == best_code and not s.get("is_aka"):
                            highlighted_idx = i
                            break
                if highlighted_idx is None:
                    for i, s in enumerate(slots):
                        if s.get("code") == best_code:
                            highlighted_idx = i
                            break

            # 在每张牌上方绘制极简标记；推荐切出的牌加亮绿粗框 + 醒目「切 XX」标签；
            # 鸣牌推荐时高亮组合用牌（「用」）与吃/碰后建议切牌（「后切 XX」）。
            for i, slot in enumerate(slots):
                nb = slot.get("norm_box")
                if not nb:
                    continue
                sx1 = roi_x1 + int(round(nb[0] * roi_w))
                sy1 = roi_y1 + int(round(nb[1] * roi_h))
                sx2 = roi_x1 + int(round(nb[2] * roi_w))
                sy2 = roi_y1 + int(round(nb[3] * roi_h))
                cx = (sx1 + sx2) // 2
                code = slot.get("code") or ""

                if i == post_call_cut_idx and call_advice:
                    canvas.create_rectangle(
                        sx1 - 3, sy1 - 4, sx2 + 3, sy2 + 3,
                        outline="#f59e0b", width=4, dash=(8, 4),
                    )
                    lbl_y2 = max(32, sy1 - 6)
                    lbl_y1 = lbl_y2 - 26
                    pill_x1 = min(cx - 44, sx1 - 6)
                    pill_x2 = max(cx + 44, sx2 + 6)
                    canvas.create_rectangle(
                        pill_x1, lbl_y1, pill_x2, lbl_y2,
                        fill="#78350f", outline="#fbbf24", width=2,
                    )
                    canvas.create_text(
                        cx, (lbl_y1 + lbl_y2) // 2,
                        text=f"后切 {call_advice.get('best_discard_cn') or call_advice.get('best_discard_code', '')}",
                        fill="#fef08a",
                        font=("Microsoft YaHei", 10, "bold"),
                    )
                elif i in call_combo_idxs:
                    canvas.create_rectangle(
                        sx1 - 2, sy1 - 2, sx2 + 2, sy2 + 2,
                        outline="#22d3ee", width=3,
                    )
                    by2 = max(20, sy1 - 2)
                    by1 = by2 - 19
                    canvas.create_rectangle(
                        cx - 22, by1, cx + 22, by2,
                        fill="#155e75", outline="#67e8f9", width=1,
                    )
                    canvas.create_text(
                        cx, (by1 + by2) // 2,
                        text=f"用{code}",
                        fill="#ecfeff",
                        font=("Microsoft YaHei", 9, "bold"),
                    )
                elif i == highlighted_idx and best_adv:
                    # 推荐切出的牌：外扩亮绿粗框 + 顶部悬浮大标签
                    canvas.create_rectangle(
                        sx1 - 3,
                        sy1 - 4,
                        sx2 + 3,
                        sy2 + 3,
                        outline="#10b981",
                        width=5,
                    )
                    lbl_y2 = max(32, sy1 - 6)
                    lbl_y1 = lbl_y2 - 28
                    pill_x1 = min(cx - 42, sx1 - 6)
                    pill_x2 = max(cx + 42, sx2 + 6)
                    canvas.create_rectangle(
                        pill_x1,
                        lbl_y1,
                        pill_x2,
                        lbl_y2,
                        fill="#065f46",
                        outline="#34d399",
                        width=2,
                    )
                    canvas.create_text(
                        cx,
                        (lbl_y1 + lbl_y2) // 2,
                        text=f"切 {best_adv['tile_cn']}",
                        fill="#ffffff",
                        font=("Microsoft YaHei", 12, "bold"),
                    )
                elif code:
                    # 已识别的非切牌：仅在牌上方放小型半深色角标，不遮挡牌面
                    by2 = max(18, sy1 - 2)
                    by1 = by2 - 17
                    canvas.create_rectangle(
                        cx - 18,
                        by1,
                        cx + 18,
                        by2,
                        fill="#0f172a",
                        outline="#38bdf8",
                        width=1,
                    )
                    canvas.create_text(
                        cx,
                        (by1 + by2) // 2,
                        text=code,
                        fill="#e2e8f0",
                        font=("Consolas", 9, "bold"),
                    )
                else:
                    # 未识别的新牌：橙色顶部提示「?」，后台已自动存档
                    canvas.create_rectangle(
                        sx1,
                        sy1,
                        sx2,
                        sy2,
                        outline="#f59e0b",
                        width=2,
                    )
                    by2 = max(20, sy1 - 2)
                    by1 = by2 - 19
                    canvas.create_rectangle(
                        cx - 22,
                        by1,
                        cx + 22,
                        by2,
                        fill="#78350f",
                        outline="#fbbf24",
                        width=1,
                    )
                    canvas.create_text(
                        cx,
                        (by1 + by2) // 2,
                        text="新牌?",
                        fill="#fef08a",
                        font=("Microsoft YaHei", 9, "bold"),
                    )

            # 右下角空桌布区嵌入紧凑 HUD（不遮挡手牌、宝牌与牌河）
            hud_w = min(440, max(310, int(width * 0.235)))
            hud_h = 176
            hud_x2 = width - 18
            hud_x1 = max(12, hud_x2 - hud_w)
            if width >= 1200 and hud_x1 > (roi_x1 + roi_w + 8):
                hud_y2 = height - 16
                hud_y1 = hud_y2 - hud_h
            else:
                hud_y1 = 96
                hud_y2 = hud_y1 + hud_h

            wd_top = (best_adv.get("wait_detail") if best_adv else None) or (wait_info.get("wait_detail") if wait_info else None) or {}
            has_kata_warn = bool(wd_top.get("is_katagari")) or bool(wd_top.get("all_no_yaku_damaten"))
            border_col = "#10b981" if (best_adv or (wait_info and wait_info.get("is_tenpai"))) else "#38bdf8"
            if has_kata_warn:
                border_col = "#f59e0b"
            if (best_adv and best_adv.get("furiten")) or (wait_info and wait_info.get("is_furiten")):
                border_col = "#ef4444"

            canvas.create_rectangle(
                hud_x1,
                hud_y1,
                hud_x2,
                hud_y2,
                fill="#0b1224",
                outline=border_col,
                width=2,
            )

            tmpl_cnt = int(data.get("template_count", 0))
            rec_sum = data.get("recorder_summary") or {}
            unlab_cnt = int(rec_sum.get("unlabeled_count", 0))
            log_cnt = int(rec_sum.get("log_count", 0))
            held_tag = " [保持]" if data.get("is_held") else ""
            yaku_dirs: List[Dict[str, Any]] = list(data.get("yaku_directions") or [])
            line4 = ""
            if yaku_dirs:
                y_parts = []
                for yd in yaku_dirs[:3]:
                    if yd.get("id") == "dora_reminder":
                        y_parts.append(yd["name"])
                    elif yd.get("status") == "ready":
                        y_parts.append(f"{yd['name']}(已达)")
                    else:
                        y_parts.append(f"{yd['name']}(差{yd.get('missing', '?')})")
                line4 = ("做牌: " + " · ".join(y_parts))[:38]

            if call_advice and call_prompt and call_prompt.get("active"):
                ca_act = call_advice.get("action", "skip")
                ca_lbl = call_advice.get("label_cn", "跳过")
                src_tag = " [推算]" if call_advice.get("claimed_tile_source") == "deduced" else (
                    " [枚举]" if call_advice.get("candidate_options") and not call_prompt.get("claimed_tile_code") else ""
                )
                title_txt = f"动作提示 · 建议【{ca_lbl}】" + src_tag + held_tag
                title_col = "#34d399" if ca_act != "skip" else "#fbbf24"
                cmp_txt = str(call_advice.get("compare_summary") or "")
                line2 = (cmp_txt or str(call_advice.get("reason", "")))[:38]
                if call_advice.get("should_call") and call_advice.get("best_discard_cn"):
                    yh = str(call_advice.get("yaku_hint") or "")
                    line3 = f"{yh + ' · ' if yh else ''}后切 {call_advice['best_discard_cn']}({call_advice.get('best_discard_code','')})"[:38]
                else:
                    line3 = str(call_advice.get("reason", ""))[:38]
            elif is_tsumo:
                title_txt = "🎉 自摸和牌！" + held_tag
                title_col = "#34d399"
                line2 = best_adv.get("reason", "确认有役后即可和牌")[:32] if best_adv else ""
                line3 = ""
            elif best_adv:
                tags = "/".join((best_adv.get("tags") or [])[:3])
                tag_str = f" [{tags}]" if tags else ""
                title_txt = f"切 {best_adv['tile_cn']} ({best_adv['tile_code']}){tag_str}{held_tag}"
                title_col = "#f87171" if best_adv.get("furiten") else ("#fbbf24" if best_adv.get("is_katagari") else "#34d399")
                line2 = (best_adv.get("why_short") or best_adv.get("reason", ""))[:38]
                alts = advices[1:3]
                if wd_top.get("details"):
                    ws_txt = " ".join(
                        f"{d['code']}({d['remaining']}{'!' if d.get('is_katagari_bad') else ''})"
                        for d in wd_top["details"][:5]
                    )
                    line3 = f"听[{wd_top.get('shape_label','')}] {ws_txt}"[:38]
                else:
                    line3 = "  |  ".join(
                        f"#{idx} {a['tile_cn']}({a['tile_code']})"
                        for idx, a in enumerate(alts, start=2)
                    )
            elif wait_info:
                is_tp = bool(wait_info.get("is_tenpai"))
                shape_lbl = wd_top.get("shape_label", "")
                if is_tp:
                    title_txt = (
                        f"振听({shape_lbl})!" if wait_info.get("is_furiten") else f"听牌({shape_lbl}) · {wait_info.get('ukeire_count', 0)}枚"
                    )
                else:
                    title_txt = f"{wait_info.get('shanten', 0)}向听 · 进张 {wait_info.get('ukeire_count', 0)} 枚"
                title_col = "#f87171" if wait_info.get("is_furiten") else ("#fbbf24" if has_kata_warn else ("#34d399" if is_tp else "#38bdf8"))
                if is_tp and wd_top.get("details"):
                    ws_txt = " ".join(
                        f"{d['cn']}({d['remaining']}{'!' if d.get('is_katagari_bad') else ''})"
                        for d in wd_top["details"][:5]
                    )
                    line2 = f"剩: {ws_txt}"[:38]
                    line3 = (wd_top.get("katagari_warning") or "等待摸牌...")[:38]
                else:
                    line2 = str(wait_info.get("summary", ""))[:38]
                    line3 = "等待摸牌..."
            else:
                slot_cnt = len(slots)
                rec_cnt = int(data.get("detected_count", 0))
                title_txt = f"识别 {rec_cnt}/{slot_cnt} 张 · 自动存档中"
                title_col = "#fbbf24" if slot_cnt > rec_cnt else "#38bdf8"
                line2 = str(data.get("message", "实时监控中..."))[:34]
                line3 = f"手牌: {data.get('hand_mpsz', '—')}"

            canvas.create_text(
                hud_x1 + 12,
                hud_y1 + 22,
                anchor="w",
                text=title_txt,
                fill=title_col,
                font=("Microsoft YaHei", 13, "bold"),
            )
            if line2:
                canvas.create_text(
                    hud_x1 + 12,
                    hud_y1 + 52,
                    anchor="w",
                    text=line2,
                    fill="#e2e8f0",
                    font=("Microsoft YaHei", 10),
                )
            if line3:
                canvas.create_text(
                    hud_x1 + 12,
                    hud_y1 + 78,
                    anchor="w",
                    text=line3,
                    fill="#fbbf24" if (has_kata_warn and not best_adv) else "#94a3b8",
                    font=("Microsoft YaHei", 9),
                )
            if line4:
                canvas.create_text(
                    hud_x1 + 12,
                    hud_y1 + 104,
                    anchor="w",
                    text=line4,
                    fill="#38bdf8",
                    font=("Microsoft YaHei", 9, "bold"),
                )

            # 底部持久化与全局场见状态行
            auto_disc = data.get("auto_discards") or {}
            self_rv_n = len(auto_disc.get("self") or [])
            opp_rv_n = sum(len(auto_disc.get(k) or []) for k in ("kamicha", "toimen", "shimocha"))
            g_vis_n = int(data.get("global_visible_count", 0))
            if g_vis_n > 0:
                footer = f"模板 {tmpl_cnt}/37 · 场见 {g_vis_n} · 自河{self_rv_n}/他河{opp_rv_n} · 存档 {log_cnt}"
            else:
                footer = f"模板 {tmpl_cnt}/37 · 新牌存档 {unlab_cnt} · 记录 {log_cnt}"
            canvas.create_line(
                hud_x1 + 10,
                hud_y2 - 36,
                hud_x2 - 10,
                hud_y2 - 36,
                fill="#1e2a4a",
            )
            canvas.create_text(
                hud_x1 + 12,
                hud_y2 - 19,
                anchor="w",
                text=footer,
                fill="#64748b",
                font=("Microsoft YaHei", 9),
            )
            canvas.create_text(
                hud_x2 - 12,
                hud_y2 - 19,
                anchor="e",
                text="127.0.0.1:8765",
                fill="#38bdf8",
                font=("Consolas", 9),
            )

            root.after(self.refresh_ms, refresh)

        root.after(150, refresh)
        root.mainloop()
