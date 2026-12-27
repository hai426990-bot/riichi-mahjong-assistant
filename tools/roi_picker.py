"""交互式 ROI 框选与模板裁剪标定工具."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="标定游戏截图的归一化 ROI 区域或裁剪单张牌模板")
    parser.add_argument("--image", required=True, help="游戏原始截图路径 (PNG/JPG)")
    parser.add_argument(
        "--config",
        default="config/regions.json",
        help="输出 ROI 配置文件路径 (默认: config/regions.json)",
    )
    parser.add_argument(
        "--save-template",
        default="",
        help="若指定牌代码 (如 1m, 0p, 7z)，则框选单张牌并保存到 assets/templates/<code>.png",
    )
    args = parser.parse_args()

    try:
        import cv2
    except Exception as exc:
        raise RuntimeError(
            "当前环境无法加载 OpenCV (可能未安装或与 NumPy 2.x 存在 ABI 冲突)。\n"
            "请直接运行 start_monitor.bat，在内置网页控制窗的「区域标定（ROI 校准）」"
            "与「模板采集与纠错」中完成可视化标定与自动定位！"
        ) from exc

    img_path = Path(args.image)
    data = np.fromfile(str(img_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {img_path}")

    h, w = img.shape[:2]

    if args.save_template:
        code = args.save_template.strip().lower()
        print(f"请在窗口中框选单张牌 [{code}]，按 Enter/Space 确认，按 C 取消...")
        x, y, bw, bh = cv2.selectROI(f"Select Tile {code}", img, showCrosshair=True)
        cv2.destroyAllWindows()
        if bw > 0 and bh > 0:
            crop = img[y : y + bh, x : x + bw]
            out_dir = Path("assets/templates")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{code}.png"
            ok, encoded = cv2.imencode(".png", crop)
            if ok:
                encoded.tofile(str(out_path))
                print(f"已保存模板: {out_path} ({bw}x{bh})")
        return

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {"rois": {}}
    rois = cfg.setdefault("rois", {})

    for name, label in (
        ("hand", "自己手牌区"),
        ("dora", "宝牌指示牌区 (可选，按 C 跳过)"),
        ("river_self", "自己牌河区 (可选，按 C 跳过)"),
    ):
        print(f"请框选 [{label}]，按 Enter/Space 确认，按 C 跳过...")
        x, y, bw, bh = cv2.selectROI(f"Select {name}", img, showCrosshair=True)
        cv2.destroyAllWindows()
        if bw > 0 and bh > 0:
            rois[name] = [
                round(x / w, 4),
                round(y / h, 4),
                round(bw / w, 4),
                round(bh / h, 4),
            ]
            print(f"已更新 {name}: {rois[name]}")

    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ROI 配置已写入: {cfg_path}")


if __name__ == "__main__":
    main()
