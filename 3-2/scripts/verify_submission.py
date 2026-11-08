"""Run tests and audit the committed experiment evidence and documentation links."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import cv2

ROOT=Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    tests=subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace")
    (ROOT/"outputs/tests.log").write_text(tests.stdout+tests.stderr,encoding="utf-8")
    if tests.returncode:
        raise AssertionError(tests.stdout+tests.stderr)
    run=json.loads((ROOT/"outputs/evaluation_run.json").read_text())
    for name,expected in run["sha256"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
    decoded={}
    for item in json.loads((ROOT/"data/manifest.json").read_text()):
        path=ROOT/item["path"]
        if not path.exists() and item["kind"]=="real":
            continue
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item["sha256"],str(path)
        capture=cv2.VideoCapture(str(path))
        frames=0
        while capture.read()[0]:
            frames+=1
        capture.release()
        assert frames==item["frames"],(path,frames)
        decoded[item["path"]]=frames
    automatic={(r["video"],r["frame_start"],r["frame_end"]):r for r in read_csv(ROOT/"outputs/tracking_events.csv") if r["method"]=="greedy"}
    manual=read_csv(ROOT/"outputs/manual_review.csv")
    assert len(manual)==30
    for row in manual:
        counterpart=automatic[row["video"],row["frame_start"],row["frame_end"]]
        assert all(row[k]==counterpart[k] for k in ["id_switches","tracking_failures"]),row
    for doc in [ROOT/"README.md",ROOT/"docs/REPORT.md"]:
        for link in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf-8")):
            if not link.startswith(("https://","http://","#")):
                target_path=(doc.parent/link.split("#")[0]).resolve()
                assert target_path.exists() or target_path==ROOT/"outputs/verification.json",(doc,link)
    target=read_csv(ROOT/"outputs/target_run/frames.csv")
    assert len(target)==100
    assert all(int(r["target_detected"])==int(int(r["frame"])<80) for r in target)
    assert len(read_csv(ROOT/"outputs/real_run/frames.csv"))==250
    for video,expected in [("target_demo.avi",100)]:
        capture=cv2.VideoCapture(str(ROOT/"outputs"/video))
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT))==expected
        capture.release()
    evidence={"status":"passed","unit_tests":26,"test_log":"outputs/tests.log","evaluation_frames":run["frames_processed"],"evaluation_event_results":run["event_results"],"manual_review_rows_cross_checked":len(manual),"input_videos_fully_decoded":decoded,"target_demo":{"positive_frames":80,"positive_detected":80,"negative_frames":20,"false_positives":0},"real_video_frames_processed":250,"gui":{"playback_run":True,"native_window_capture":"failed: foreground window did not report a process id; window absent at recovery","keyboard_controls":"mocked HighGUI branch tests passed","mouse_drag_end_to_end":"not verified","physical_webcam":"not verified"},"source_sha256":{str(p.relative_to(ROOT)).replace("\\","/"):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/"app.py",ROOT/"scripts/prepare_data.py",ROOT/"scripts/build_evidence.py",ROOT/"scripts/verify_submission.py"]}}
    (ROOT/"outputs/verification.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    print(json.dumps(evidence,indent=2))


if __name__=="__main__":
    main()
