"""Generate explicitly synthetic fixtures; optionally download the real OpenCV sample."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import urllib.request

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = "https://raw.githubusercontent.com/opencv/opencv/4.10.0/samples/data/vtest.avi"
SOURCE_SHA256 = "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf"


def video_writer(path, fps, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise OSError(f"Video writer failed: {path}")
    return writer


def make_target():
    rng = np.random.default_rng(3202)
    image = np.full((160, 160, 3), 235, np.uint8)
    for _ in range(110):
        xy = rng.integers(8, 152, 2)
        cv2.circle(image, tuple(xy), int(rng.integers(2, 6)), tuple(int(x) for x in rng.integers(0, 180, 3)), -1)
    cv2.rectangle(image, (3, 3), (156, 156), (30, 30, 30), 4)
    cv2.putText(image, "CV-32", (15, 82), cv2.FONT_HERSHEY_DUPLEX, .9, (0, 0, 0), 2)
    cv2.arrowedLine(image, (25, 125), (135, 125), (10, 10, 10), 4, tipLength=.25)
    cv2.imwrite(str(ROOT / "data" / "target.png"), image)
    return image


def synthetic():
    directory = ROOT / "data" / "synthetic"
    directory.mkdir(parents=True, exist_ok=True)
    events, truth, manifest = [], [], []
    for condition, trials in [("single", 10), ("overlap", 10), ("stop", 5), ("lighting", 5)]:
        path = directory / f"{condition}.avi"
        writer = video_writer(path, 20, (480, 320))
        length = 46 if trials == 10 else 92
        for frame in range(500):
            image = np.full((320, 480, 3), 55, np.uint8)
            # Fixed low-contrast texture keeps the background nonuniform.
            for x in range(0, 480, 40):
                cv2.line(image, (x, 0), (x, 319), (60, 60, 60), 1)
            objects = []
            if 30 <= frame < 490:
                event = (frame - 30) // length
                local = (frame - 30) % length
                t = local / (length - 1)
                if local == 0:
                    events.append({"video": path.name, "condition": condition, "trial": event+1,
                                   "start": frame, "end": frame+length-1})
                # Brief blank boundary prevents benchmark trials sharing one detection.
                if 3 <= local < length - 2:
                    if condition == "stop":
                        position = 80 + local*4 if local < 25 else (180 if local < 69 else 180+(local-69)*6)
                    else:
                        position = 65 + 345*t
                    objects.append([1, int(position-22), 125, 44, 64])
                    if condition == "overlap":
                        objects.append([2, int(410-345*t-22), 129, 44, 64])
                if condition == "lighting" and local >= 28:
                    image[:] = np.minimum(image.astype(np.int16)+90, 255).astype(np.uint8)
                for obj, x, y, w, h in objects:
                    cv2.rectangle(image, (x, y), (x+w-1, y+h-1), (195, 165, 205) if obj == 1 else (180, 210, 170), -1)
                    cv2.line(image, (x+6, y+10), (x+w-7, y+h-10), (240, 240, 240), 2)
                for obj, x, y, w, h in objects:
                    occlusion = 0.0
                    if obj == 1 and len(objects) == 2:
                        _, bx, by, bw, bh = objects[1]
                        occlusion = max(0, min(x+w, bx+bw)-max(x,bx))*max(0,min(y+h,by+bh)-max(y,by))/(w*h)
                    truth.append([path.name, frame, event+1, obj, x, y, w, h, round(occlusion, 6)])
            writer.write(image)
        writer.release()
        manifest.append({"path": str(path.relative_to(ROOT)).replace("\\", "/"), "kind": "synthetic", "fps": 20, "frames": 500, "duration_s": 25, "trials": trials})
    with (directory / "truth.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "frame", "trial", "object_id", "x", "y", "w", "h", "occlusion_fraction"])
        w.writerows(truth)
    (directory / "events.json").write_text(json.dumps(events, indent=2), encoding="utf-8")
    target = make_target()
    path = directory / "target_demo.avi"
    writer = video_writer(path, 10, (480, 320))
    for i in range(100):
        scene = np.full((320,480,3), 55, np.uint8)
        if i < 80:
            angle = 12*np.sin(i/10)
            transform = cv2.getRotationMatrix2D((80,80), float(angle), 1)
            patch = cv2.warpAffine(target, transform, (160,160), borderValue=(55,55,55))
            x = 40+i*3
            scene[85:245,x:x+160] = patch
        writer.write(scene)
    writer.release()
    manifest.append({"path": "data/synthetic/target_demo.avi", "kind": "synthetic", "fps": 10, "frames": 100, "duration_s": 10, "target_present_frames": "0-79", "target_absent_frames": "80-99"})
    return manifest


def real(download):
    original = ROOT / "tmp" / "vtest.avi"
    if download and not original.exists():
        original.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, original)
    if not original.exists():
        return None
    source_sha = hashlib.sha256(original.read_bytes()).hexdigest()
    if source_sha != SOURCE_SHA256:
        raise ValueError("vtest.avi checksum mismatch; expected the pinned OpenCV sample")
    capture = cv2.VideoCapture(str(original))
    if not capture.isOpened():
        raise OSError("Cannot read vtest.avi")
    path = ROOT / "data" / "real" / "vtest_25s.avi"
    writer = video_writer(path, 10, (640,480))
    try:
        for _ in range(250):
            ok, frame = capture.read()
            if not ok:
                raise OSError("Real sample ended before 25 seconds")
            writer.write(cv2.resize(frame,(640,480)))
    finally:
        capture.release()
        writer.release()
    return {"path": "data/real/vtest_25s.avi", "kind": "real", "source": URL, "source_sha256": source_sha, "original_frame_range": [0,249], "resize": [640,480], "fps":10, "frames":250, "duration_s":25, "annotation": "qualitative visual review; no dense ground-truth identities"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download-real", action="store_true")
    args = p.parse_args()
    items = synthetic()
    sample = real(args.download_real)
    if sample:
        items.append(sample)
    for item in items:
        item["sha256"] = hashlib.sha256((ROOT/item["path"]).read_bytes()).hexdigest()
    (ROOT/"data"/"manifest.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    print(json.dumps(items, indent=2))


if __name__ == "__main__":
    main()
