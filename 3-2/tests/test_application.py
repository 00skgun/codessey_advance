import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app import parse_args, run
from features import TargetMatcher
from vision import MotionDetector

ROOT=Path(__file__).resolve().parents[1]


class ApplicationTests(unittest.TestCase):
    def test_headless_capture_and_logs(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as directory:
            folder=Path(directory)
            args=parse_args(["--source",str(ROOT/"data/synthetic/target_demo.avi"),"--target",str(ROOT/"data/target.png"),"--headless","--max-frames","12","--log-dir",str(folder),"--output",str(folder/"demo.avi"),"--zone","0,0,480,320"])
            summary=run(args)
            self.assertEqual(summary["frames"],12)
            self.assertEqual(summary["target_frames"],12)
            capture=cv2.VideoCapture(str(folder/"demo.avi"))
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),12)
            capture.release()
            with (folder/"frames.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),12)
            with (folder/"intrusions.csv").open() as f:
                self.assertGreaterEqual(len(list(csv.DictReader(f))),1)

    def test_pause_snapshot_quit_controls(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as directory:
            folder=Path(directory)
            args=parse_args(["--source",str(ROOT/"data/synthetic/target_demo.avi"),"--log-dir",str(folder)])
            with patch("app.cv2.namedWindow"),patch("app.cv2.setMouseCallback"),patch("app.cv2.imshow"),patch("app.cv2.getWindowProperty",return_value=1),patch("app.cv2.destroyAllWindows"),patch("app.cv2.waitKey",side_effect=[ord("p"),ord("s"),ord("p"),ord("q")]):
                summary=run(args)
            self.assertEqual(summary["frames"],2)
            self.assertEqual(len(list(folder.glob("snapshot_*.png"))),1)

    def test_missing_source_fails(self):
        with self.assertRaisesRegex(ValueError,"Cannot open"):
            run(parse_args(["--source","does-not-exist.avi","--headless"]))

    def test_invalid_learning_rate_fails(self):
        with self.assertRaises(ValueError):
            MotionDetector(learning_rate=1.5)

    def test_textureless_target_fails(self):
        with self.assertRaises(ValueError):
            TargetMatcher(np.zeros((100,100,3),np.uint8))

    def test_positive_and_negative_target(self):
        image=cv2.imread(str(ROOT/"data/target.png"))
        matcher=TargetMatcher(image)
        canvas=np.full((320,480,3),55,np.uint8)
        self.assertFalse(matcher.match(canvas).detected)
        canvas[80:240,160:320]=image
        self.assertTrue(matcher.match(canvas).detected)

    def test_morphology_removes_isolated_noise(self):
        detector=MotionDetector(min_area=50)
        bg=np.full((100,100,3),55,np.uint8)
        for _ in range(10):
            detector.detect(bg)
        fg=bg.copy()
        fg[20:40,30:50]=200
        fg[80,80]=255
        boxes,mask=detector.detect(fg)
        self.assertEqual(len(boxes),1)
        self.assertEqual(mask[80,80],0)


if __name__=="__main__":
    unittest.main()
