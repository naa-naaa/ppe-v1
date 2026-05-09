"""
pipeline/annotator.py
Draws bounding boxes and compliance overlays on video frames.

Colour scheme:
  Green  → compliant worker
  Red    → non-compliant worker (violation)
  Yellow → detected PPE item
  Blue   → person bounding box (when tracked)
"""

import cv2
import numpy as np
from typing import Optional

# Colour palette (BGR)
COLOUR_COMPLIANT   = (34, 197, 94)     # Green
COLOUR_VIOLATION   = (0, 60, 220)      # Red (BGR)
COLOUR_PPE_BOX     = (0, 200, 255)     # Orange-yellow
COLOUR_PERSON_BOX  = (220, 120, 0)     # Blue
COLOUR_TEXT_BG     = (20, 20, 20)      # Dark background for text
COLOUR_TIER1       = (0, 60, 220)
COLOUR_TIER2       = (0, 100, 255)
COLOUR_TIER3       = (0, 0, 200)


def draw_detections(
    frame: np.ndarray,
    detections: list[dict],
    worker_results: dict,  # track_id → compliance result dict
) -> np.ndarray:
    """
    Draw all bounding boxes on the frame.

    Parameters:
        frame       : BGR numpy frame
        detections  : list of detection dicts from PPEDetector.detect()
        worker_results : {track_id: {"compliant": bool, "missing": [...], ...}}

    Returns annotated frame (in-place modification + return).
    """
    annotated = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cls = det["class_name"]
        conf = det["conf"]
        tid = det.get("track_id", -1)
        is_violation_class = det.get("is_violation", False)

        # Determine box colour
        if cls == "person":
            result = worker_results.get(tid, {})
            compliant = result.get("compliant", True)
            colour = COLOUR_COMPLIANT if compliant else COLOUR_VIOLATION
            label_parts = [f"Worker #{tid}" if tid > 0 else "Worker"]
            if not compliant:
                missing = result.get("missing", [])
                label_parts.append(f"MISSING: {', '.join(missing)}")
            label = " | ".join(label_parts)
            thickness = 3
        elif is_violation_class:
            colour = COLOUR_VIOLATION
            label = f"NO {cls.replace('NO_', '')} ({conf:.2f})"
            thickness = 2
        else:
            colour = COLOUR_PPE_BOX
            label = f"{cls} ({conf:.2f})"
            thickness = 1

        # Draw box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, thickness)

        # Draw label background + text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        font_thickness = 1
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
        lx, ly = x1, max(y1 - 5, th + 5)
        cv2.rectangle(annotated, (lx, ly - th - 4), (lx + tw + 4, ly + 2), COLOUR_TEXT_BG, -1)
        cv2.putText(annotated, label, (lx + 2, ly), font, font_scale, colour, font_thickness, cv2.LINE_AA)

    return annotated


def draw_hud(
    frame: np.ndarray,
    zone_id: str,
    frame_idx: int,
    fps: float,
    total_workers: int,
    compliant_count: int,
    active_violations: list[str],
    tier_flags: dict,
) -> np.ndarray:
    """
    Draw heads-up-display overlay in the top-left corner.
    Shows: zone, FPS, worker count, compliance %, active alerts.
    """
    h, w = frame.shape[:2]
    panel_h = 130
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (350, panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    font = cv2.FONT_HERSHEY_SIMPLEX
    y = 20
    cv2.putText(frame, f"ZONE: {zone_id}", (8, y), font, 0.55, (200, 200, 200), 1)
    y += 22
    compliance_pct = int(100 * compliant_count / total_workers) if total_workers else 100
    colour = COLOUR_COMPLIANT if compliance_pct == 100 else COLOUR_VIOLATION
    cv2.putText(frame, f"Workers: {total_workers}  Compliant: {compliant_count} ({compliance_pct}%)",
                (8, y), font, 0.50, colour, 1)
    y += 22
    cv2.putText(frame, f"FPS: {fps:.1f}  Frame: {frame_idx}", (8, y), font, 0.45, (160, 160, 160), 1)
    y += 22
    if active_violations:
        cv2.putText(frame, f"! VIOLATIONS: {len(active_violations)}", (8, y), font, 0.50, COLOUR_VIOLATION, 2)

    return frame