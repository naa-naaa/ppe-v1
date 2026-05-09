"""
core/detector.py
YOLOv8 inference wrapper — loads model once, exposes detect(frame) method.
Returns structured detection results per frame.
"""

from pathlib import Path
import numpy as np


# ── Canonical PPE class name normaliser ─────────────────────────────────────
# Maps raw Roboflow/dataset class names → internal standard names
CLASS_MAP = {
    # Helmets / hard hats
    "helmet": "helmet",
    "hard-hat": "helmet",
    "hard_hat": "helmet",
    "hardhat": "helmet",
    "Worker-with-helmet": "helmet",
    "with helmet": "helmet",
    # Vests
    "vest": "vest",
    "safety-vest": "vest",
    "safety_vest": "vest",
    "hi-vis": "vest",
    "reflective-vest": "vest",
    "Worker-with-safety-vest": "vest",
    "with vest": "vest",
    # Gloves
    "gloves": "gloves",
    "glove": "gloves",
    "safety-gloves": "gloves",
    # Goggles / eye protection
    "goggles": "goggles",
    "glasses": "goggles",
    "safety-glasses": "goggles",
    "eye-protection": "goggles",
    # Harness
    "harness": "harness",
    "safety-harness": "harness",
    # Boots
    "boots": "boots",
    "safety-boots": "boots",
    "safety-shoes": "boots",
    "shoes": "boots",
    # No-PPE variants (violations) — flagged directly
    "no-helmet": "NO_helmet",
    "no_helmet": "NO_helmet",
    "no helmet": "NO_helmet",
    "Worker-without-helmet": "NO_helmet",
    "without helmet": "NO_helmet",
    "no-vest": "NO_vest",
    "no vest": "NO_vest",
    "no_vest": "NO_vest",
    "Worker-without-safety-vest": "NO_vest",
    "without vest": "NO_vest",
    "no-gloves": "NO_gloves",
    "no_glove": "NO_gloves",
    "no-goggles": "NO_goggles",
    "no_goggles": "NO_goggles",
    "no-mask": "NO_mask",
    "no_mask": "NO_mask",
    "no-harness": "NO_harness",
    "no-boots": "NO_boots",
    "no_shoes": "NO_boots",
    # Person
    "person": "person",
    "worker": "person",
    "Worker": "person",
    "human": "person",
}


class PPEDetector:
    """
    Wraps an Ultralytics YOLO model for PPE detection.

    Usage:
        detector = PPEDetector()
        detections = detector.detect(frame_bgr)
    """

    DEFAULT_WEIGHTS = "models/weights/best.pt"
    FALLBACK_WEIGHTS = "yolov8m.pt"   # COCO pretrained — runs without training
    PERSON_WEIGHTS = "yolov8n.pt"

    def __init__(
        self,
        weights_path: str = None,
        conf_threshold: float = 0.40,
        iou_threshold: float = 0.45,
        device: str = "0",            # "0" = GPU 0 (RTX 4050)
    ):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics not installed. Run: pip install ultralytics")

        if weights_path is None:
            weights_path = self.DEFAULT_WEIGHTS
            if not Path(weights_path).exists():
                print(f"[WARN] {weights_path} not found — using COCO pretrained fallback.")
                print("       Run models/train.py to get PPE-specific weights.")
                weights_path = self.FALLBACK_WEIGHTS

        print(f"[Detector] Loading model: {weights_path}")
        try:
            self.model = YOLO(weights_path)
        except Exception as e:
            if weights_path != self.FALLBACK_WEIGHTS:
                print(f"[WARN] Failed to load {weights_path}: {e}")
                print(f"[WARN] Falling back to pretrained model: {self.FALLBACK_WEIGHTS}")
                self.model = YOLO(self.FALLBACK_WEIGHTS)
            else:
                raise

        target_device = f"cuda:{device}" if device.isdigit() else device
        try:
            self.model.to(target_device)
            self.device = target_device
        except Exception as e:
            print(f"[WARN] Could not use device '{target_device}': {e}")
            print("[WARN] Falling back to CPU device.")
            self.model.to("cpu")
            self.device = "cpu"
        self.conf = conf_threshold
        self.iou = iou_threshold

        # Build reverse lookup: dataset class_id → normalised name
        self.id_to_name = {
            i: CLASS_MAP.get(name, name.lower())
            for i, name in self.model.names.items()
        }
        names_detected = list(self.id_to_name.values())
        print(f"[Detector] Classes detected: {names_detected}")

        self.person_model = None
        self.person_id_to_name = {}
        if "person" not in names_detected:
            print("[Detector] Primary model has no person class. Enabling auxiliary person detector.")
            self.person_model = YOLO(self.PERSON_WEIGHTS)
            try:
                self.person_model.to(self.device)
            except Exception:
                self.person_model.to("cpu")
            self.person_id_to_name = {
                i: CLASS_MAP.get(name, name.lower())
                for i, name in self.person_model.names.items()
            }

    def _predict(self, model, id_to_name: dict[int, str], frame: np.ndarray, only_person: bool = False) -> list[dict]:
        conf = min(self.conf, 0.25) if only_person else self.conf
        results = model.predict(
            frame,
            conf=conf,
            iou=self.iou,
            verbose=False,
            device=self.device,
        )

        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                raw_name = model.names[cls_id]
                norm_name = id_to_name.get(cls_id, raw_name.lower())
                if only_person and norm_name != "person":
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append({
                    "class_id": cls_id,
                    "class_name": norm_name,
                    "raw_class": raw_name,
                    "conf": round(box.conf[0].item(), 3),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "is_violation": norm_name.startswith("NO_"),
                })

        return detections

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Run inference on a single BGR frame (numpy array).

        Returns list of dicts:
          {
            "class_id": int,
            "class_name": str,     # normalised
            "raw_class": str,      # original from model
            "conf": float,
            "bbox": [x1, y1, x2, y2],   # pixel coords
            "is_violation": bool,  # True if class starts with NO_
          }
        """
        detections = self._predict(self.model, self.id_to_name, frame)
        if self.person_model is not None:
            detections.extend(self._predict(self.person_model, self.person_id_to_name, frame, only_person=True))

        return detections