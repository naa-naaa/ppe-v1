"""
models/train.py
Fine-tunes YOLOv8 on the downloaded PPE dataset.
Usage: python models/train.py [--epochs N --batch N --device cpu]
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

def find_data_yaml():
    """Find the data.yaml produced by the Roboflow download."""
    candidates = glob.glob("data/raw/**/data.yaml", recursive=True)
    if candidates:
        return candidates[0]
    # Fallback: check common pattern
    candidates = glob.glob("data/raw/data.yaml")
    if candidates:
        return candidates[0]
    return None


def parse_args() -> argparse.Namespace:
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False

    parser = argparse.ArgumentParser(description="Train the PPE detector")
    parser.add_argument("--epochs", type=int, default=int(os.getenv("PPE_EPOCHS", "1" if not has_cuda else "50")))
    parser.add_argument("--batch", type=int, default=int(os.getenv("PPE_BATCH", "2" if not has_cuda else "16")))
    parser.add_argument("--device", type=str, default=os.getenv("PPE_DEVICE", "cpu" if not has_cuda else "0"))
    parser.add_argument("--imgsz", type=int, default=int(os.getenv("PPE_IMGSZ", "640")))
    parser.add_argument("--model", type=str, default=os.getenv("PPE_MODEL", "yolov8n.pt" if not has_cuda else "yolov8m.pt"))
    return parser.parse_args()


def train(args: argparse.Namespace):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    data_yaml = find_data_yaml()
    if not data_yaml:
        print("[ERROR] data.yaml not found. Run data/download_dataset.py first.")
        sys.exit(1)

    print(f"[INFO] Using dataset config: {data_yaml}")
    print(f"[INFO] Loading model: {args.model}")

    model = YOLO(args.model)

    print(f"[INFO] Starting training on device: {args.device}")
    print(f"       Epochs: {args.epochs}  Batch: {args.batch}  Image size: {args.imgsz}\n")

    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="models/weights",
        name="ppe_yolov8",
        exist_ok=True,
        patience=max(args.epochs, 1),
        save=True,
        save_period=max(args.epochs, 1),
        workers=0,
        amp=args.device != "cpu",
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.1,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
    )

    candidate_weights = []
    candidate_weights.extend(Path("runs").glob("**/best.pt"))
    candidate_weights.extend(Path("models/weights").glob("**/best.pt"))
    best = next((path for path in candidate_weights if path.exists()), None)
    if best is not None:
        Path("models/weights").mkdir(parents=True, exist_ok=True)
        shutil.copy(str(best), "models/weights/best.pt")
        print(f"\n[DONE] Best weights saved to: models/weights/best.pt")
    else:
        print(f"\n[DONE] Training complete. Check runs/ or models/weights/ for results.")

    return results

if __name__ == "__main__":
    print("=" * 55)
    print("  PPE YOLOv8 Training")
    print("=" * 55)
    results = train(parse_args())
    print("\n[INFO] Run evaluation: python models/evaluate.py")