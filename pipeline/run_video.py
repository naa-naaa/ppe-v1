"""
pipeline/run_video.py
Main entry point — runs PPE detection on a video file (.mp4).

Usage:
    python pipeline/run_video.py --video data/sample_videos/workers.mp4
    python pipeline/run_video.py --video data/sample_videos/workers.mp4 --zone construction_floor
    python pipeline/run_video.py --video data/sample_videos/workers.mp4 --no-display
"""

import sys
import os
import time
import argparse
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
from dotenv import load_dotenv

load_dotenv()

from core.detector import PPEDetector
from core.compliance import ZoneComplianceEngine
from core.remediator import RemediationDispatcher
from core.tracker import SimpleTracker
from pipeline.annotator import draw_detections, draw_hud
from audit.logger import ViolationLogger


def parse_args():
    p = argparse.ArgumentParser(description="PPE Detection on video file")
    p.add_argument("--video",   type=str, required=True,  help="Path to input .mp4 file")
    p.add_argument("--zone",    type=str, default=None,   help="Override zone ID (default: from config)")
    p.add_argument("--camera",  type=str, default="cam_0",help="Camera ID for zone lookup")
    p.add_argument("--weights", type=str, default=None,   help="Path to .pt weights file")
    p.add_argument("--conf",    type=float, default=0.40, help="Detection confidence threshold")
    p.add_argument("--skip",    type=int, default=2,      help="Process every N-th frame (1=all)")
    p.add_argument("--no-display", action="store_true",   help="Disable live window (headless)")
    p.add_argument("--output",  type=str, default=None,   help="Save annotated video to this path")
    return p.parse_args()


def main():
    args = parse_args()

    if not Path(args.video).exists():
        print(f"[ERROR] Video not found: {args.video}")
        sys.exit(1)

    # ── Init components ───────────────────────────────────────────────────────
    print("[INFO] Initialising detector...")
    detector  = PPEDetector(weights_path=args.weights, conf_threshold=args.conf)
    compliance = ZoneComplianceEngine()
    dwell     = compliance.dwell_threshold
    dispatcher = RemediationDispatcher(dwell_threshold=dwell)
    tracker   = SimpleTracker()
    logger    = ViolationLogger()

    zone_id = args.zone or compliance.get_zone_for_camera(args.camera)
    print(f"[INFO] Zone: {zone_id}")

    # ── Open video ────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {args.video}")
        sys.exit(1)

    src_fps  = cap.get(cv2.CAP_PROP_FPS) or 25
    w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_f  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] Video: {w}x{h} @ {src_fps:.1f} fps  ({total_f} frames)")

    # Output writer
    writer = None
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, src_fps / max(args.skip, 1), (w, h))
        print(f"[INFO] Saving output to: {args.output}")

    # ── Main loop ─────────────────────────────────────────────────────────────
    frame_idx = 0
    processed = 0
    t_start = time.time()
    fps_display = src_fps

    print("\n[INFO] Running detection — press Q to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % args.skip != 0:
            continue

        processed += 1
        t_frame = time.time()

        # 1. Detect
        detections = detector.detect(frame)

        # 2. Track
        detections = tracker.update(detections)

        # 3. Group non-person PPE detections by nearest person
        person_dets = [d for d in detections if d["class_name"] == "person"]
        ppe_dets    = [d for d in detections if d["class_name"] not in ("person",)]

        # Build per-worker PPE set (simple assignment based on vertical proximity)
        worker_ppe: dict[int, set] = {d["track_id"]: set() for d in person_dets if d["track_id"] > 0}

        for ppe in ppe_dets:
            px, py = (ppe["bbox"][0] + ppe["bbox"][2]) // 2, (ppe["bbox"][1] + ppe["bbox"][3]) // 2
            best_tid = -1
            best_dist = float("inf")
            for pd in person_dets:
                if pd["track_id"] < 1:
                    continue
                pbx = (pd["bbox"][0] + pd["bbox"][2]) // 2
                pby = (pd["bbox"][1] + pd["bbox"][3]) // 2
                dist = abs(px - pbx) + abs(py - pby)
                if dist < best_dist:
                    best_dist = dist
                    best_tid = pd["track_id"]
            if best_tid > 0 and best_dist < 300:
                worker_ppe.setdefault(best_tid, set()).add(ppe["class_name"])

        # 4. Evaluate compliance + dispatch alerts
        worker_results: dict[int, dict] = {}
        for pd in person_dets:
            tid = pd["track_id"]
            if tid < 1:
                continue
            ppe_found = worker_ppe.get(tid, set())
            result = compliance.evaluate(ppe_found, zone_id=zone_id)
            worker_results[tid] = result

            if not result["compliant"]:
                tier = dispatcher.update(
                    worker_id=f"W{tid}",
                    zone_id=zone_id,
                    missing_ppe=result["missing"],
                    risk_level=result["risk_level"],
                    frame=frame,
                )
                if tier > 0:
                    logger.log(
                        camera_id=args.camera,
                        zone_id=zone_id,
                        risk_level=result["risk_level"],
                        worker_id=f"W{tid}",
                        detected_ppe=result["detected"],
                        missing_ppe=result["missing"],
                        compliant=False,
                        remediation_tier=tier,
                        frame_index=frame_idx,
                    )
            else:
                dispatcher.clear(f"W{tid}")

        # Purge stale tracks
        dispatcher.clear_stale(max_gap=5.0)

        # 5. Annotate
        annotated = draw_detections(frame, detections, worker_results)
        total_w = len(person_dets)
        comp_w  = sum(1 for r in worker_results.values() if r["compliant"])
        fps_display = processed / (time.time() - t_start)
        annotated = draw_hud(
            annotated,
            zone_id=zone_id,
            frame_idx=frame_idx,
            fps=fps_display,
            total_workers=total_w,
            compliant_count=comp_w,
            active_violations=[tid for tid, r in worker_results.items() if not r["compliant"]],
            tier_flags={},
        )

        # 6. Display / write
        if writer:
            writer.write(annotated)

        if not args.no_display:
            cv2.imshow("PPE Detection — Q to quit", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("\n[INFO] User quit.")
                break

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    logger.close()

    elapsed = time.time() - t_start
    print(f"\n[DONE] Processed {processed} frames in {elapsed:.1f}s ({processed/elapsed:.1f} fps)")
    print("       Run: python audit/report.py  — to see the compliance summary.")


if __name__ == "__main__":
    main()