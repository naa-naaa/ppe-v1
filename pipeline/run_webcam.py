"""
pipeline/run_webcam.py  — live webcam detection
Usage: python pipeline/run_webcam.py [--zone construction_floor]
"""
import sys, time, argparse
from pathlib import Path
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
    p = argparse.ArgumentParser()
    p.add_argument("--zone",   type=str, default=None)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--conf",   type=float, default=0.40)
    return p.parse_args()

def main():
    args = parse_args()
    detector   = PPEDetector(conf_threshold=args.conf)
    compliance = ZoneComplianceEngine()
    dispatcher = RemediationDispatcher(dwell_threshold=compliance.dwell_threshold)
    tracker    = SimpleTracker()
    logger     = ViolationLogger()
    zone_id    = args.zone or compliance.get_zone_for_camera("webcam")
    cap        = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam"); sys.exit(1)
    print(f"[INFO] Webcam opened. Zone: {zone_id}. Press Q to quit.")
    t_start = time.time(); processed = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        processed += 1
        detections = tracker.update(detector.detect(frame))
        person_dets = [d for d in detections if d["class_name"]=="person"]
        ppe_dets    = [d for d in detections if d["class_name"]!="person"]
        worker_ppe  = {d["track_id"]: set() for d in person_dets if d["track_id"]>0}
        for ppe in ppe_dets:
            px=(ppe["bbox"][0]+ppe["bbox"][2])//2; py=(ppe["bbox"][1]+ppe["bbox"][3])//2
            best_tid=-1; best_dist=float("inf")
            for pd in person_dets:
                if pd["track_id"]<1: continue
                dist=abs(px-(pd["bbox"][0]+pd["bbox"][2])//2)+abs(py-(pd["bbox"][1]+pd["bbox"][3])//2)
                if dist<best_dist: best_dist=dist; best_tid=pd["track_id"]
            if best_tid>0 and best_dist<300: worker_ppe.setdefault(best_tid,set()).add(ppe["class_name"])
        worker_results={}
        for pd in person_dets:
            tid=pd["track_id"]
            if tid<1: continue
            result=compliance.evaluate(worker_ppe.get(tid,set()),zone_id=zone_id)
            worker_results[tid]=result
            if not result["compliant"]:
                tier=dispatcher.update(f"W{tid}",zone_id,result["missing"],result["risk_level"],frame)
                if tier>0: logger.log("webcam",zone_id,result["risk_level"],f"W{tid}",result["detected"],result["missing"],False,tier,processed)
            else: dispatcher.clear(f"W{tid}")
        dispatcher.clear_stale()
        fps=processed/(time.time()-t_start)
        annotated=draw_detections(frame,detections,worker_results)
        annotated=draw_hud(annotated,zone_id,processed,fps,len(person_dets),sum(1 for r in worker_results.values() if r["compliant"]),[],[])
        cv2.imshow("PPE Live — Q to quit",annotated)
        if cv2.waitKey(1)&0xFF==ord('q'): break
    cap.release(); cv2.destroyAllWindows(); logger.close()

if __name__=="__main__": main()