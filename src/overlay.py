"""PySide6 置顶半透明鼠标穿透悬浮窗，用于实时显示立直麻将出牌建议."""

from __future__ import annotations

from typing import List

from src.engine.base import DiscardAdvice


def create_overlay_app():
    """延迟导入 PySide6，保证纯命令行模式不强依赖 Qt。"""
    try:
        from PySide6 import QtCore, QtGui, QtWidgets
    except ImportError as exc:
        raise RuntimeError(
            "缺少 PySide6，请先运行: pip install -r requirements.txt"
        ) from exc

    class AdviceOverlay(QtWidgets.QWidget):
        """始终置顶、半透明、不拦截游戏点击的轻量悬浮提示窗。"""

        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("立直麻将辅助")
            self.setWindowFlags(
                QtCore.Qt.WindowStaysOnTopHint
                | QtCore.Qt.FramelessWindowHint
                | QtCore.Qt.Tool
                | QtCore.Qt.WindowTransparentForInput
            )
            self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
            self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)

            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(12, 10, 12, 10)

            self.panel = QtWidgets.QLabel("等待识别手牌...")
            self.panel.setWordWrap(True)
            self.panel.setStyleSheet(
                """
                QLabel {
                    background-color: rgba(18, 22, 30, 215);
                    color: #F3F6FA;
                    border: 1px solid rgba(100, 180, 255, 160);
                    border-radius: 8px;
                    padding: 10px 14px;
                    font-family: "Microsoft YaHei", "Segoe UI";
                    font-size: 13px;
                }
                """
            )
            layout.addWidget(self.panel)
            self.resize(360, 180)
            self.move(30, 30)

        def update_status(self, text: str) -> None:
            self.panel.setText(text)
            self.adjustSize()

        def update_advice(self, hand_text: str, advices: List[DiscardAdvice]) -> None:
            lines = [f"<b>当前手牌</b>: {hand_text}", "<hr>"]
            for idx, adv in enumerate(advices[:3], start=1):
                tag_str = f" [{'/'.join(adv.tags)}]" if adv.tags else ""
                color = "#6EE7B7" if idx == 1 else "#E5E7EB"
                lines.append(
                    f"<span style='color:{color};'><b>#{idx} 切 {adv.tile_cn} ({adv.tile_code})</b>{tag_str}</span><br>"
                    f"<span style='color:#9CA3AF;font-size:12px;'>{adv.reason}</span>"
                )
            self.panel.setText("<br>".join(lines))
            self.adjustSize()

    return QtWidgets, QtCore, AdviceOverlay
