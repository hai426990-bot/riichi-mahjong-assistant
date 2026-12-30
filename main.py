"""日本立直麻将实时辅助入口：支持 CLI 何切测试、离线单图调试、实时悬浮窗三种模式."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image

from src.capture import ScreenCapturer, StateDebouncer, crop_normalized_roi
from src.engine.riichi_shanten import RiichiHeqieEngine, analyze_waiting_hand
from src.recognizer import TemplateTileRecognizer
from src.state import GameState
from src.tile_segmenter import FastSlotRecognizer, auto_locate_hand_roi
from src.tiles import counts_to_mpsz, tile_to_cn, tile_to_code


def print_advice(state: GameState, engine: RiichiHeqieEngine, top_k: int = 5) -> None:
    valid, msg = state.validate()
    print(f"当前手牌: {counts_to_mpsz(state.hand_counts)} (张数: {state.hand_size}, 副露: {state.open_meld_count})")
    if state.dora_indicators:
        dora_str = ", ".join(
            f"{tile_to_cn(ind)}({tile_to_code(ind)})->宝牌{tile_to_cn(d)}({tile_to_code(d)})"
            for ind, d in zip(state.dora_indicators, state.dora_tiles)
        )
        print(f"宝牌信息: {dora_str}")
    if not valid:
        print(f"[提示] 状态校验未通过: {msg}")
        return

    expected_discard_size = 14 - 3 * state.open_meld_count
    if state.hand_size != expected_discard_size:
        wait_info = analyze_waiting_hand(state)
        print(f"当前为等待摸牌状态 (3n+1 张): {wait_info.summary}")
        return

    advices = engine.evaluate(state, top_k=top_k)
    if advices and advices[0].is_tsumo:
        print(f"\n🎉 {advices[0].tile_cn}: {advices[0].reason}")
        return

    print("\n推荐出牌 (Top-5):")
    for idx, adv in enumerate(advices, start=1):
        tags = f" [{'/'.join(adv.tags)}]" if adv.tags else ""
        print(f"  {idx}. 切 {adv.tile_cn} ({adv.tile_code}){tags}  ->  {adv.reason}")


def run_image_mode(
    image_path: Path, cfg: Dict, engine: RiichiHeqieEngine, auto_roi: bool = False
) -> None:
    if not image_path.exists():
        raise FileNotFoundError(f"无法读取截图: {image_path}")

    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    frame = rgb[:, :, ::-1].copy()

    rois = dict(cfg.get("rois", {}))
    if auto_roi:
        located = auto_locate_hand_roi(frame)
        if located is not None:
            rois["hand"] = located
            print(f"[自动定位] 手牌 ROI: {located}")
        else:
            print("[自动定位] 未能自动找到手牌区，继续使用配置 ROI。")

    threshold = float(cfg.get("match_threshold", 0.72))
    slot_rec = FastSlotRecognizer(templates_dir=Path("assets/templates"), threshold=threshold)
    if not slot_rec.templates:
        print("[提示] assets/templates/ 下尚无牌面模板，请先启动 start_monitor.bat 采集模板。")
        return

    hand_roi_cfg = tuple(rois.get("hand", [0.115, 0.835, 0.745, 0.155]))
    hand_bgr = crop_normalized_roi(frame, hand_roi_cfg)
    slots = slot_rec.recognize_slots(hand_bgr)

    print(f"手牌区共切分 {len(slots)} 张牌:")
    for s in slots:
        if s.code is not None:
            print(f"  [{s.index:02d}] {s.code} ({s.score:.2f})")
        else:
            guess_str = f" 猜测:{s.best_guess}({s.best_score:.2f})" if s.best_guess else ""
            print(f"  [{s.index:02d}] ?{guess_str}")

    recognizer = TemplateTileRecognizer(
        templates_dir=Path("assets/templates"),
        match_threshold=threshold,
        nms_iou_threshold=float(cfg.get("nms_iou_threshold", 0.35)),
    )
    state, dets = recognizer.parse_frame(frame, rois)
    print(f"手牌区共识别到 {len(dets)}/{len(slots)} 张牌: {[d.code for d in dets]}")
    print_advice(state, engine)


def run_live_mode(cfg: Dict, engine: RiichiHeqieEngine) -> None:
    from src.overlay import create_overlay_app

    QtWidgets, QtCore, AdviceOverlay = create_overlay_app()
    capturer = ScreenCapturer(
        window_title_keyword=cfg.get("window_title_keyword", ""),
        monitor_index=cfg.get("monitor_index", 1),
    )
    recognizer = TemplateTileRecognizer(
        templates_dir=Path("assets/templates"),
        match_threshold=float(cfg.get("match_threshold", 0.72)),
        nms_iou_threshold=float(cfg.get("nms_iou_threshold", 0.35)),
    )
    debouncer = StateDebouncer(required_stable_frames=int(cfg.get("debounce_frames", 2)))

    app = QtWidgets.QApplication([])
    overlay = AdviceOverlay()
    overlay.show()

    if not recognizer.templates:
        overlay.update_status("未找到牌面模板\n请先运行 start_monitor.bat 采集模板")

    rois = cfg.get("rois", {})
    interval_ms = max(100, int(1000 / max(1, cfg.get("fps", 3))))

    def tick() -> None:
        frame = capturer.grab_bgr()
        state, _ = recognizer.parse_frame(frame, rois)
        valid, _ = state.validate()
        expected_discard_size = 14 - 3 * state.open_meld_count
        if not valid or state.hand_size != expected_discard_size:
            return
        if debouncer.update(state.signature()):
            advices = engine.evaluate(state, top_k=3)
            overlay.update_advice(counts_to_mpsz(state.hand_counts), advices)

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(interval_ms)
    app.exec()


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    parser = argparse.ArgumentParser(description="日本立直麻将实时截屏辅助")
    parser.add_argument("--hand", help="命令行何切测试，例如: 123m456p789s11223z")
    parser.add_argument("--dora", default="", help="宝牌指示牌 (MPSZ)，例如: 4p")
    parser.add_argument("--visible", default="", help="场面上已可见的牌河/副露牌 (MPSZ)")
    parser.add_argument("--melds", type=int, default=0, help="已副露组数 (0~4)")
    parser.add_argument("--image", help="离线单张游戏截图识别调试")
    parser.add_argument("--auto-roi", action="store_true", help="离线单图模式自动定位手牌区域")
    parser.add_argument("--live", action="store_true", help="启动实时截屏与置顶悬浮窗")
    parser.add_argument("--config", default="config/regions.json", help="配置文件路径")
    args = parser.parse_args()

    engine = RiichiHeqieEngine()
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    if args.hand:
        state = GameState.from_mpsz(
            hand_str=args.hand,
            dora_str=args.dora,
            visible_str=args.visible,
            open_melds=args.melds,
        )
        print_advice(state, engine)
    elif args.image:
        run_image_mode(Path(args.image), cfg, engine, auto_roi=args.auto_roi)
    elif args.live:
        run_live_mode(cfg, engine)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
