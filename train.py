#!/usr/bin/env python3
"""Train a YOLO hotspot detector on the tiles made by prepare_yolo.py.

Usage:
    UV_PROJECT_ENVIRONMENT=.venv-train uv run --only-group train train.py
    UV_PROJECT_ENVIRONMENT=.venv-train uv run --only-group train train.py --model yolo11s.pt --epochs 150 --name small
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="mps", help="mps, cpu or a GPU number")
    parser.add_argument("--name", default="baseline")
    args = parser.parse_args()

    data = str(ROOT / "dataset_yolo/data.yaml")
    model = YOLO(args.model)
    model.train(
        data=data,
        epochs=args.epochs,
        patience=30,
        imgsz=640,
        batch=args.batch,
        device=args.device,
        workers=4,
        seed=0,
        project=str(ROOT / "runs"),
        name=args.name,
        # Colour carries the spectral information here, so leave it unchanged.
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.2,
        # Hotspots are a few pixels wide: avoid shrinking them much.
        scale=0.2,
        flipud=0.5,
    )
    best = YOLO(model.trainer.best)
    best.val(data=data, split="test", device=args.device,
             project=str(ROOT / "runs"), name=f"{args.name}_test")  # fmt: skip


if __name__ == "__main__":
    main()
