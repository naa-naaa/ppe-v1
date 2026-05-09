"""
core/tracker.py
Simple IoU-based person tracker — assigns persistent IDs across frames.
Falls back gracefully if bytetrack/lap is unavailable.
"""

import numpy as np
from typing import Optional


def iou(boxA: list, boxB: list) -> float:
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter)


class SimpleTracker:
    """
    Greedy IoU tracker.
    Each frame, matches new detections to existing tracks by maximum IoU.
    Assigns new IDs when no match found above threshold.

    Usage:
        tracker = SimpleTracker()
        tracks = tracker.update(detections)   # detections = list of bbox dicts
        # Each track has 'track_id' added
    """

    def __init__(self, iou_threshold: float = 0.35, max_lost: int = 15):
        self.iou_thresh = iou_threshold
        self.max_lost = max_lost
        self._tracks: dict[int, dict] = {}   # track_id → track state
        self._next_id = 1
        self._lost: dict[int, int] = {}      # track_id → frames lost

    def update(self, detections: list[dict]) -> list[dict]:
        """
        detections: list of dicts with "bbox" key (and any other fields).
        Returns: same list with "track_id" added.
        """
        # Only match person detections for tracking
        person_dets = [d for d in detections if d.get("class_name") in ("person", "worker")]

        if not person_dets:
            # Increment lost counters, remove old tracks
            for tid in list(self._lost.keys()):
                self._lost[tid] = self._lost.get(tid, 0) + 1
                if self._lost[tid] > self.max_lost:
                    self._tracks.pop(tid, None)
                    del self._lost[tid]
            return detections

        # Greedy matching
        matched_track_ids = set()
        matched_det_indices = set()

        if self._tracks:
            for det_idx, det in enumerate(person_dets):
                best_iou = self.iou_thresh
                best_tid = None
                for tid, track in self._tracks.items():
                    if tid in matched_track_ids:
                        continue
                    score = iou(det["bbox"], track["bbox"])
                    if score > best_iou:
                        best_iou = score
                        best_tid = tid
                if best_tid is not None:
                    # Update track
                    self._tracks[best_tid]["bbox"] = det["bbox"]
                    det["track_id"] = best_tid
                    matched_track_ids.add(best_tid)
                    matched_det_indices.add(det_idx)
                    self._lost.pop(best_tid, None)

            # Increment lost counter for unmatched tracks
            for tid in list(self._tracks.keys()):
                if tid not in matched_track_ids:
                    self._lost[tid] = self._lost.get(tid, 0) + 1
                    if self._lost[tid] > self.max_lost:
                        del self._tracks[tid]
                        del self._lost[tid]

        # Assign new IDs to unmatched detections
        for det_idx, det in enumerate(person_dets):
            if det_idx not in matched_det_indices:
                tid = self._next_id
                self._next_id += 1
                det["track_id"] = tid
                self._tracks[tid] = {"bbox": det["bbox"]}
                self._lost[tid] = 0

        # Detections that are not persons don't get track IDs
        for det in detections:
            if "track_id" not in det:
                det["track_id"] = -1

        return detections

    def reset(self):
        self._tracks.clear()
        self._lost.clear()
        self._next_id = 1