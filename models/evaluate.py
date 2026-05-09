"""
models/evaluate.py
Evaluates the trained model on the test split.
Reports mAP@0.5, mAP@0.5:0.95, precision, recall, F1.
Usage: python models/evaluate.py [--device cpu --batch 1]
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

def find_data_yaml():
    candidates = glob.glob("data/raw/**/data.yaml", recursive=True)
    return candidates[0] if candidates else None

def find_weights():
    canonical = Path("models/weights/best.pt")
    if canonical.exists() and canonical.stat().st_size > 1024:
        return str(canonical)

    candidates = glob.glob("runs/**/best.pt", recursive=True)
    for candidate in candidates:
        if Path(candidate).stat().st_size > 1024:
            return candidate

    candidates = glob.glob("models/weights/**/best.pt", recursive=True)
    for candidate in candidates:
        if Path(candidate).stat().st_size > 1024:
            return candidate

    return None


def parse_args() -> argparse.Namespace:
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False

    parser = argparse.ArgumentParser(description="Evaluate the PPE detector")
    parser.add_argument("--device", type=str, default=os.getenv("PPE_DEVICE", "cpu" if not has_cuda else "0"))
    parser.add_argument("--batch", type=int, default=int(os.getenv("PPE_EVAL_BATCH", "1" if not has_cuda else "16")))
    parser.add_argument("--imgsz", type=int, default=int(os.getenv("PPE_EVAL_IMGSZ", "640")))
    return parser.parse_args()


def evaluate(args: argparse.Namespace):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed.")
        sys.exit(1)

    weights = find_weights()
    if not weights:
        print("[ERROR] No trained weights found. Run models/train.py first.")
        print("        Or use: yolov8m.pt for quick pre-trained evaluation.")
        weights = "yolov8m.pt"

    data_yaml = find_data_yaml()
    if not data_yaml:
        print("[ERROR] data.yaml not found. Run data/download_dataset.py first.")
        sys.exit(1)

    print(f"[INFO] Evaluating: {weights}")
    print(f"[INFO] Dataset:    {data_yaml}\n")

    model = YOLO(weights)
    metrics = model.val(
        data=data_yaml,
        split="test",
        imgsz=args.imgsz,
        device=args.device,
        batch=args.batch,
        workers=0,
        verbose=True,
    )

    print("\n" + "=" * 50)
    print("  EVALUATION RESULTS")
    print("=" * 50)
    print(f"  mAP@0.50       : {metrics.box.map50:.4f}")
    print(f"  mAP@0.50:0.95  : {metrics.box.map:.4f}")
    print(f"  Precision      : {metrics.box.mp:.4f}")
    print(f"  Recall         : {metrics.box.mr:.4f}")
    print("=" * 50)

    # Per-class breakdown
    print("\nPer-class breakdown:")
    names = metrics.names
    for i, (p, r, ap50, ap) in enumerate(zip(
        metrics.box.p, metrics.box.r, metrics.box.ap50, metrics.box.ap
    )):
        cls_name = names.get(i, f"class_{i}")
        print(f"  {cls_name:20s}  P={p:.3f}  R={r:.3f}  AP50={ap50:.3f}  AP={ap:.3f}")

    return metrics

if __name__ == "__main__":
    evaluate(parse_args())