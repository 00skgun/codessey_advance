"""Reproduce full-video, event-level tracking and feature experiments."""
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import associate, score_event
from features import TargetMatcher
from tracker import Tracker
from vision import MotionDetector


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def feature_experiment(out):
    target = cv2.imread(str(ROOT/"data/target.png"))
    matcher = TargetMatcher(target)
    rows, images = [], []
    for name, angle, occlusion in [("front",0,0),("rotate30",30,0),("rotate60",60,0),("occlude30",0,.3),("occlude50",0,.5),("negative",0,1)]:
        canvas = np.full((320,480,3),55,np.uint8)
        if occlusion < 1:
            # Rotate on a larger canvas so corners are not cropped.
            matrix = cv2.getRotationMatrix2D((80,80),angle,1)
            matrix[:,2] += [160,80]
            canvas = cv2.warpAffine(target,matrix,(480,320),borderValue=(55,55,55))
            if occlusion:
                canvas[80:240,160:160+int(160*occlusion)] = 55
        result = matcher.match(canvas)
        rows.append({"condition":name,"target_keypoints":len(matcher.keypoints),"scene_keypoints":result.keypoints,"matched_keypoints":result.matches,"inliers":result.inliers,"match_rate":result.matches/len(matcher.keypoints),"detected":int(result.detected)})
        if result.detected:
            cv2.polylines(canvas,[result.polygon.astype(np.int32)],True,(0,255,255),2)
        cv2.putText(canvas,f"{name}: matches={result.matches} inliers={result.inliers}",(10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        images.append(canvas)
    cv2.imwrite(str(out/"feature_conditions.jpg"),np.vstack([np.hstack(images[:3]),np.hstack(images[3:])]))
    write_csv(out/"feature_matching.csv",rows)
    return rows


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(3202)
    out=ROOT/"outputs"
    out.mkdir(exist_ok=True)
    truth={}
    with (ROOT/"data/synthetic/truth.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            truth.setdefault((r["video"],int(r["frame"])),[]).append({"trial":int(r["trial"]),"object_id":int(r["object_id"]),"box":tuple(int(r[k]) for k in ["x","y","w","h"]),"excluded":float(r["occlusion_fraction"])>=.5})
    events=json.loads((ROOT/"data/synthetic/events.json").read_text())
    configs=[("greedy",.005,"greedy","centroid",False,80),
             ("hungarian",.005,"hungarian","centroid",False,80),
             ("iou",.005,"greedy","iou",False,80),
             ("kalman",.005,"hungarian","centroid",True,80),
             ("tight_gate",.005,"greedy","centroid",False,25),
             ("lr_0.001",.001,"greedy","centroid",False,80),
             ("lr_0.05",.05,"greedy","centroid",False,80)]
    measurements, summaries, occupancy, trace = [], [], [], []
    start=time.perf_counter()
    for name, rate, assignment, metric, kalman, distance in configs:
        for condition in ["single","overlap","stop","lighting"]:
            filename=condition+".avi"
            capture=cv2.VideoCapture(str(ROOT/"data/synthetic"/filename))
            if not capture.isOpened():
                raise OSError(filename)
            detector=MotionDetector(rate)
            tracker=Tracker(distance,15,assignment,metric,kalman=kalman)
            per_event={}
            frame=0
            while True:
                ok,image=capture.read()
                if not ok:
                    break
                boxes,mask=detector.detect(image)
                tracks=tracker.update(boxes if frame>=5 else [])
                annotations=truth.get((filename,frame),[])
                mapping=associate(annotations,tracks)
                for g in annotations:
                    row={"frame":frame,"object_id":g["object_id"],"track_id":mapping.get(g["object_id"]),"excluded":g["excluded"]}
                    per_event.setdefault(g["trial"],[]).append(row)
                    if name=="greedy":
                        trace.append({"video":filename,"trial":g["trial"],**row})
                if name in ("greedy","lr_0.001","lr_0.05"):
                    occupancy.append({"method":name,"condition":condition,"frame":frame,"foreground_fraction":float(np.mean(mask>0)),"detections":len(boxes)})
                frame+=1
            capture.release()
            if frame!=500:
                raise AssertionError(f"Expected 500 frames in {filename}, got {frame}")
            group=[]
            for event in [e for e in events if e["condition"]==condition]:
                score=score_event(per_event.get(event["trial"],[]))
                result={"method":name,"video":filename,"condition":condition,"trial":event["trial"],"frame_start":event["start"],"frame_end":event["end"],**score,
                        "notes":"synthetic; >=50% occlusion excluded; counts computed from frame trace"}
                measurements.append(result)
                group.append(result)
            summaries.append({"method":name,"condition":condition,"trials":len(group),"id_switches":sum(g["id_switches"] for g in group),"tracking_failures":sum(g["tracking_failures"] for g in group),"switch_trial_rate":sum(g["id_switches"]>0 for g in group)/len(group),"failure_trial_rate":sum(g["tracking_failures"]>0 for g in group)/len(group),"retention_rate":sum(g["retained_object_frames"] for g in group)/sum(g["eligible_object_frames"] for g in group),"excluded_object_frames":sum(g["excluded_object_frames"] for g in group)})
            print(name,condition,summaries[-1],flush=True)
    write_csv(out/"tracking_events.csv",measurements)
    write_csv(out/"tracking_summary.csv",summaries)
    write_csv(out/"frame_associations.csv",trace)
    write_csv(out/"background_occupancy.csv",occupancy)
    feature_rows=feature_experiment(out)
    files=[ROOT/"tracker.py",ROOT/"vision.py",ROOT/"features.py",ROOT/"evaluation.py",ROOT/"scripts/evaluate.py",ROOT/"data/manifest.json"]
    evidence={"python":platform.python_version(),"opencv":cv2.__version__,"numpy":np.__version__,"elapsed_s":round(time.perf_counter()-start,3),"videos_processed":len(configs)*4,"frames_processed":len(configs)*4*500,"event_results":len(measurements),"feature_conditions":len(feature_rows),"ground_truth":"generated synthetic geometry; not real-person identity labels", "sha256":{str(p.relative_to(ROOT)).replace("\\","/"):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (out/"evaluation_run.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
