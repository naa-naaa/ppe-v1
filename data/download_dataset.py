"""
data/download_dataset.py
Downloads a PPE detection dataset into YOLO format under data/raw/.

Preference order:
1. Roboflow export from the configured project in .env
2. HuggingFace fallback dataset converted from COCO to YOLO
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

import yaml
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).parent.parent
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
HF_REPO_ID = "keremberke/protective-equipment-detection"
HF_CLASSES = [
    "glove",
    "goggles",
    "helmet",
    "mask",
    "no_glove",
    "no_goggles",
    "no_helmet",
    "no_mask",
    "no_shoes",
    "shoes",
]
HF_ARCHIVES = {
    "full": {
        "train": "data/train.zip",
        "val": "data/valid.zip",
        "test": "data/test.zip",
    },
    "mini": {
        "train": "data/valid-mini.zip",
        "val": "data/valid-mini.zip",
        "test": "data/valid-mini.zip",
    },
}


load_dotenv(PROJECT_ROOT / ".env")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download PPE dataset into YOLO format")
    parser.add_argument("--source", choices=("auto", "roboflow", "huggingface"), default="auto")
    parser.add_argument("--variant", choices=("mini", "full"), default=os.getenv("HF_PPE_VARIANT", "mini"))
    parser.add_argument("--force", action="store_true", help="Overwrite any existing dataset directory")
    return parser.parse_args()


def ensure_clean_dir(path: Path, force: bool) -> None:
    if path.exists() and force:
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def has_data_yaml(path: Path) -> bool:
    return any(path.rglob("data.yaml"))


def normalize_bbox(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    x_center = (x + w / 2.0) / width
    y_center = (y + h / 2.0) / height
    return x_center, y_center, w / width, h / height


def write_yaml(dataset_dir: Path) -> None:
    yaml_path = dataset_dir / "data.yaml"
    content = {
        "path": str(dataset_dir).replace("\\", "/"),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {idx: name for idx, name in enumerate(HF_CLASSES)},
    }
    yaml_path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")


def convert_coco_archive(archive_path: Path, split_dir: Path) -> None:
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    with ZipFile(archive_path) as archive:
        annotation_names = [name for name in archive.namelist() if name.endswith("_annotations.coco.json")]
        if not annotation_names:
            raise RuntimeError(f"No COCO annotation file found in {archive_path}")

        annotations = json.loads(archive.read(annotation_names[0]))
        category_id_to_name = {category["id"]: category["name"] for category in annotations["categories"]}
        image_id_to_annotations: dict[int, list[dict]] = {}
        for annotation in annotations["annotations"]:
            image_id_to_annotations.setdefault(annotation["image_id"], []).append(annotation)
        image_file_to_meta = {image["file_name"]: image for image in annotations["images"]}

        for file_name, meta in image_file_to_meta.items():
            image_bytes = archive.read(file_name)
            (images_dir / file_name).write_bytes(image_bytes)

            label_path = labels_dir / f"{Path(file_name).stem}.txt"
            lines: list[str] = []
            for annotation in image_id_to_annotations.get(meta["id"], []):
                class_id = int(annotation["category_id"])
                if class_id not in category_id_to_name:
                    continue
                x_center, y_center, width_norm, height_norm = normalize_bbox(
                    annotation["bbox"], meta["width"], meta["height"]
                )
                lines.append(
                    f"{class_id} {x_center:.6f} {y_center:.6f} {width_norm:.6f} {height_norm:.6f}"
                )
            label_path.write_text("\n".join(lines), encoding="utf-8")


def download_roboflow(force: bool) -> Path:
    api_key = os.getenv("ROBOFLOW_API_KEY")
    workspace = os.getenv("ROBOFLOW_WORKSPACE")
    project_name = os.getenv("ROBOFLOW_PROJECT")
    version_number = int(os.getenv("ROBOFLOW_VERSION", "28"))
    if not api_key or not workspace or not project_name:
        raise RuntimeError("ROBOFLOW_API_KEY, ROBOFLOW_WORKSPACE, and ROBOFLOW_PROJECT must be set")

    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise RuntimeError("roboflow package not installed") from exc

    output_dir = RAW_ROOT / "roboflow"
    ensure_clean_dir(output_dir, force)

    print("[INFO] Connecting to Roboflow...")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_name)
    version = project.version(version_number)

    print(f"[INFO] Downloading Roboflow dataset to {output_dir} ...")
    dataset = version.download("yolov8", location=str(output_dir))
    location = Path(dataset.location)
    print(f"[OK]  Dataset saved to: {location}")
    if not has_data_yaml(location):
        raise RuntimeError(f"Roboflow download did not produce data.yaml under {location}")
    return location


def download_huggingface(variant: str, force: bool) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub package not installed") from exc

    output_dir = RAW_ROOT / f"huggingface_{variant}"
    ensure_clean_dir(output_dir, force)

    print(f"[INFO] Downloading HuggingFace dataset ({variant}) ...")
    archives = HF_ARCHIVES[variant]
    for split_name, archive_name in archives.items():
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        archive_path = Path(
            hf_hub_download(HF_REPO_ID, archive_name, repo_type="dataset")
        )
        convert_coco_archive(archive_path, split_dir)
        print(f"[OK]  Converted split: {split_name} from {archive_name}")

    write_yaml(output_dir)
    print(f"[OK]  Dataset written to: {output_dir}")
    return output_dir


def main() -> None:
    args = parse_args()

    print("=" * 55)
    print("  PPE Dataset Downloader")
    print("=" * 55)

    save_path: Path | None = None
    attempts: list[tuple[str, object]] = []

    if args.source in ("auto", "roboflow"):
        try:
            save_path = download_roboflow(args.force)
        except Exception as exc:
            attempts.append(("roboflow", exc))
            if args.source == "roboflow":
                raise

    if save_path is None and args.source in ("auto", "huggingface"):
        try:
            save_path = download_huggingface(args.variant, args.force)
        except Exception as exc:
            attempts.append(("huggingface", exc))
            if args.source == "huggingface":
                raise

    if save_path is None:
        for source_name, error in attempts:
            print(f"[WARN] {source_name} failed: {error}")
        print("[ERROR] Could not prepare a valid dataset.")
        print("        Try setting a valid Roboflow project in .env or rerun with --source huggingface.")
        sys.exit(1)

    print(f"\n[DONE] Dataset ready at: {save_path}")
    print("       Now run: python models/train.py")


if __name__ == "__main__":
    main()