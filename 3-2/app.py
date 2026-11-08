"""Run: python app.py --source video.avi; q quit, p pause, s snapshot."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np

from features import TargetMatcher
from tracker import Tracker, center
from vision import MotionDetector

ROOT = Path(__file__).resolve().parent


def rectangle(value):
    try:
        values = tuple(map(int, value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("zone must be x,y,w,h") from exc
    if len(values) != 4 or min(values[:2]) < 0 or min(values[2:]) <= 0:
        raise argparse.ArgumentTypeError("zone must have nonnegative origin and positive size")
    return values


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="0", help="camera index or video filename")
    p.add_argument("--target", type=Path, help="textured reference image for ORB")
    p.add_argument("--output", type=Path, help="annotated .avi (MJPG) output")
    p.add_argument("--log-dir", type=Path, default=ROOT / "outputs" / "sessions" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--learning-rate", type=float, default=0.005)
    p.add_argument("--min-area", type=float, default=180)
    p.add_argument("--max-distance", type=float, default=80)
    p.add_argument("--max-missed", type=int, default=15)
    p.add_argument("--assignment", choices=["greedy", "hungarian"], default="greedy")
    p.add_argument("--metric", choices=["centroid", "iou"], default="centroid")
    p.add_argument("--kalman", action="store_true")
    p.add_argument("--zone", type=rectangle)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--start-paused", action="store_true", help="show first frame and wait for p")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--warmup", type=int, default=5)
    return p.parse_args(argv)


def run(args):
    if args.warmup < 0 or (args.max_frames is not None and args.max_frames <= 0):
        raise ValueError("warmup must be nonnegative and max-frames positive")
    detector = MotionDetector(args.learning_rate, args.min_area)
    tracker = Tracker(args.max_distance, args.max_missed, args.assignment, args.metric, kalman=args.kalman)
    matcher = TargetMatcher(cv2.imread(str(args.target))) if args.target else None
    source = int(args.source) if args.source.isdecimal() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video source: {args.source}")
    writer, frame_count, paused, target_frames = None, 0, False, 0
    inside, zone, drag = set(), args.zone, None
    args.log_dir.mkdir(parents=True, exist_ok=True)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    def mouse(event, x, y, flags, param):
        nonlocal zone, drag, inside
        if event == cv2.EVENT_LBUTTONDOWN:
            drag = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drag is not None:
            x0, y0 = drag
            if abs(x - x0) > 2 and abs(y - y0) > 2:
                zone = (min(x, x0), min(y, y0), abs(x - x0), abs(y - y0))
                inside.clear()
            drag = None

    started = time.perf_counter()
    try:
        if not args.headless:
            cv2.namedWindow("Motion tracker")
            cv2.setMouseCallback("Motion tracker", mouse)
        with (args.log_dir / "tracks.csv").open("w", newline="", encoding="utf-8") as tf, (args.log_dir / "frames.csv").open("w", newline="", encoding="utf-8") as ff, (args.log_dir / "intrusions.csv").open("w", newline="", encoding="utf-8") as ef:
            tracks_log, frames_log, events = csv.writer(tf), csv.writer(ff), csv.writer(ef)
            tracks_log.writerow(["frame", "time_s", "track_id", "x", "y", "w", "h"])
            frames_log.writerow(["frame", "processing_fps", "foreground_fraction", "detections", "orb_inliers", "target_detected"])
            events.writerow(["frame", "time_s", "track_id", "event", "zone"])
            while True:
                loop_started = time.perf_counter()
                if not paused:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    boxes, mask = detector.detect(frame)
                    visible = tracker.update(boxes if frame_count >= args.warmup else [])
                    result = matcher.match(frame) if matcher else None
                    view = frame.copy()
                    currently_inside = set()
                    for t in visible:
                        x, y, w, h = t.box
                        color = tuple(int(v) for v in np.random.default_rng(t.id).integers(90, 255, 3))
                        cv2.rectangle(view, (x, y), (x+w, y+h), color, 2)
                        cv2.putText(view, f"ID:{t.id}", (x, max(20, y-7)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
                        cv2.circle(view, tuple(center(t.box).astype(int)), 3, color, -1)
                        if len(t.history) > 1:
                            cv2.polylines(view, [np.array(t.history, np.int32)], False, color, 2)
                        tracks_log.writerow([frame_count, round(frame_count/fps, 3), t.id, *t.box])
                        if zone:
                            zx, zy, zw, zh = zone
                            cx, cy = center(t.box)
                            if zx <= cx < zx+zw and zy <= cy < zy+zh:
                                currently_inside.add(t.id)
                                if t.id not in inside:
                                    events.writerow([frame_count, round(frame_count/fps, 3), t.id, "enter", zone])
                    # Preserve membership for briefly missed tracks, avoid repeated entry alarms.
                    inside = currently_inside | {i for i in inside if i in tracker.tracks and tracker.tracks[i].missed > 0}
                    if zone:
                        zx, zy, zw, zh = zone
                        cv2.rectangle(view, (zx, zy), (zx+zw, zy+zh), (0, 0, 255), 2)
                    if currently_inside:
                        cv2.putText(view, "INTRUSION WARNING", (12, 85), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 255), 2)
                    if result and result.detected:
                        target_frames += 1
                        cv2.polylines(view, [np.rint(result.polygon).astype(np.int32)], True, (0, 255, 255), 2)
                        cv2.putText(view, "TARGET DETECTED (Target Found)", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
                    processing_fps = 1 / max(time.perf_counter() - loop_started, 1e-9)
                    cv2.rectangle(view, (0, 0), (view.shape[1], 30), (20, 20, 20), -1)
                    cv2.putText(view, f"FPS: {processing_fps:.1f} | Frame: {frame_count} | q quit  p pause  s save", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1)
                    frames_log.writerow([frame_count, round(processing_fps, 3), round(np.mean(mask > 0), 6), len(visible), result.inliers if result else 0, int(bool(result and result.detected))])
                    if args.output:
                        if writer is None:
                            args.output.parent.mkdir(parents=True, exist_ok=True)
                            writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"MJPG"), fps, (view.shape[1], view.shape[0]))
                            if not writer.isOpened():
                                raise ValueError(f"Cannot write video: {args.output}")
                        writer.write(view)
                    frame_count += 1
                    if args.start_paused and frame_count == 1 and not args.headless:
                        paused = True
                if not args.headless:
                    display = view.copy()
                    if paused:
                        cv2.putText(display, "PAUSED - press p to continue", (12, display.shape[0]-15), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,255,255), 2)
                    cv2.imshow("Motion tracker", display)
                    # Pace file playback to source FPS, including processing time.
                    delay = 30 if paused else max(1, int(1000/fps - (time.perf_counter()-loop_started)*1000))
                    key = cv2.waitKey(delay) & 0xFF
                    if key in (ord("q"), 27) or cv2.getWindowProperty("Motion tracker", cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if key == ord("p"):
                        paused = not paused
                    if key == ord("s"):
                        snapshot = args.log_dir / f"snapshot_{frame_count-1:06d}_{time.time_ns()}.png"
                        if not cv2.imwrite(str(snapshot), view):
                            raise OSError(f"Cannot save snapshot: {snapshot}")
                if args.max_frames and frame_count >= args.max_frames:
                    break
        if not frame_count:
            raise ValueError("Video source contains no readable frames")
        summary = {"frames": frame_count, "source_fps": fps, "elapsed_s": round(time.perf_counter()-started, 3), "target_frames": target_frames, "opencv": cv2.__version__, "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
        (args.log_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        print(json.dumps(run(parse_args()), indent=2))
    except (ValueError, OSError, cv2.error) as exc:
        raise SystemExit(str(exc)) from exc
