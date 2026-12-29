import csv
import io
import itertools
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

import app
from evaluate import ROOT, brightness, grade, tilt_image
from scanner import SIZES, Settings, detect_edges, order_corners, preprocess, read_image, save_image, scan


def sample_image():
    image = np.full((600, 800, 3), 30, dtype=np.uint8)
    quad = np.float32([[180, 65], [600, 42], [675, 502], [123, 534]])
    cv2.fillConvexPoly(image, quad.astype(np.int32), (230, 230, 230))
    cv2.putText(image, "Scan 3-1", (224, 236), 0, 1.8, (0, 0, 0), 4)
    return image, quad


class GeometryTests(unittest.TestCase):
    def test_all_permutations_including_foreshortened_card(self):
        card = np.float32([[322, 81], [700, 210], [578, 434], [103, 178]])
        for quad in (sample_image()[1], card):
            for order in itertools.permutations(quad):
                np.testing.assert_array_equal(order_corners(order), quad)

    def test_duplicate_points_rejected(self):
        with self.assertRaises(ValueError):
            order_corners([[0, 0], [0, 0], [80, 60], [0, 60]])

    def test_output_order_size_and_binary_values(self):
        image, ref = sample_image()
        for paper, (w, h) in SIZES.items():
            with self.subTest(paper=paper):
                result = scan(image, paper=paper)
                self.assertEqual(grade(result, ref, image.shape)["status"], "성공")
                self.assertEqual(result.binary.shape, (h, w))
                self.assertEqual(result.warped.shape, (h, w, 3))
                np.testing.assert_array_equal(np.unique(result.binary), [0, 255])

    def test_wrong_corners_or_warp_rejected(self):
        image, ref = sample_image()
        result = scan(image)
        self.assertEqual(grade(result, None, image.shape)["status"], "비대상 검출")
        shifted = np.roll(ref, 1, axis=0)
        self.assertEqual(grade(result, shifted, image.shape)["status"], "오검출")
        result.matrix[0, 2] += 200
        self.assertEqual(grade(result, ref, image.shape)["status"], "오검출")

    def test_blank_and_small_patch(self):
        image = np.zeros((240, 300, 3), dtype=np.uint8)
        self.assertIsNone(scan(image).binary)
        image[20:60, 20:60] = 255
        self.assertIsNone(scan(image).corners)

    def test_tilt_uses_independent_reference(self):
        image, ref = sample_image()
        tilted, points = tilt_image(image, ref, 50)
        self.assertFalse(np.allclose(ref, points))
        self.assertEqual(grade(scan(tilted), points, tilted.shape)["status"], "성공")


class InputTests(unittest.TestCase):
    def test_parameter_guards(self):
        for args in [(0, 5, 10), (4, 10, 20), (33, 10, 20), (3, 0, 0),
                     (1, 30, 20), (7, -1, 50), (7, 40, 256)]:
            with self.assertRaises(ValueError):
                Settings(*args)

    def test_korean_path_and_cli_errors(self):
        image, _ = sample_image()
        (ROOT / "tmp").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=ROOT / "tmp") as folder, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            path = Path(folder) / "테스트 문서.png"
            output = Path(folder) / "스캔 결과.png"
            save_image(path, image)
            np.testing.assert_array_equal(read_image(path), image)
            args = [str(path), "--headless", "--out"]
            self.assertEqual(app.main(args + [str(path)]), 2)
            self.assertEqual(app.main(args + [str(output), "--kernel", "2"]), 2)
            self.assertEqual(app.main(args + [str(output)]), 0)
            self.assertTrue(output.is_file())
            save_image(path, image * 0)
            empty = Path(folder) / "empty.png"
            self.assertEqual(app.main(args + [str(empty)]), 1)
            self.assertFalse(empty.exists())
            path.write_bytes(b"bad png")
            self.assertEqual(app.main(args + [str(output)]), 2)

    def test_histogram_counts_pixels(self):
        image, _ = sample_image()
        hist, stats = brightness(image)
        self.assertEqual(hist.shape, (256,))
        self.assertEqual(hist.sum(), np.prod(image.shape[:2]))
        self.assertEqual(stats["mean"], round(float(image.mean()), 1))

    def test_start_with_prompt_and_log_jpeg_path(self):
        image_path = ROOT / "data/images/16.png"
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as log:
            out = Path(folder) / "운송장.jpg"
            with patch("builtins.input", return_value=f'"{image_path}"'):
                code = app.main(["--headless", "--paper", "landscape", "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertIn("[저장 완료]", log.getvalue())
            self.assertIn(str(out.resolve()), log.getvalue())
            self.assertIn(f"{out.stat().st_size} bytes", log.getvalue())
            self.assertEqual(read_image(out).shape, (900, 1273, 3))

    def test_input_errors_are_distinct(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "empty.png").write_bytes(b"")
            (root / "broken.png").write_bytes(b"not a PNG")
            save_image(root / "tiny.png", np.zeros((4, 4), dtype=np.uint8))
            cases = [
                ("", "비어 있습니다"), (root / "absent.png", "파일이 없습니다"),
                (root, "폴더"), (root / "empty.png", "빈 파일"),
                (root / "broken.png", "손상"), (root / "tiny.png", "16픽셀"),
            ]
            for path, message in cases:
                with self.subTest(path=path), redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(app.main([str(path), "--headless"]), 2)
                    self.assertIn(message, err.getvalue())

    def test_no_document_leaves_previous_output_untouched(self):
        with TemporaryDirectory() as folder, redirect_stderr(io.StringIO()) as err:
            out = Path(folder) / "existing.png"
            out.write_bytes(b"original bytes")
            args = [str(ROOT / "data/images/08.png"), "--headless", "--out", str(out)]
            self.assertEqual(app.main(args), 1)
            self.assertIn("문서 미검출", err.getvalue())
            self.assertEqual(out.read_bytes(), b"original bytes")

    def test_write_failure_reports_destination(self):
        with TemporaryDirectory() as folder, redirect_stderr(io.StringIO()) as err:
            out = Path(folder) / "folder.png"
            out.mkdir()
            args = [str(ROOT / "data/images/16.png"), "--headless", "--out", str(out)]
            self.assertEqual(app.main(args), 2)
            self.assertIn("[저장 실패]", err.getvalue())
            self.assertIn(str(out.resolve()), err.getvalue())


class StageTests(unittest.TestCase):
    def test_preprocess_and_edges(self):
        image = read_image(ROOT / "data/images/16.png")
        small, gray, scale = preprocess(image)
        self.assertEqual(image.shape, (1086, 1448, 3))
        self.assertEqual(small.shape, (720, 960, 3))
        self.assertEqual(gray.shape, (720, 960))
        self.assertAlmostEqual(scale, 960 / 1448)
        blur, edges = detect_edges(small[:, :, 0], Settings())
        self.assertEqual(blur.shape, gray.shape)
        np.testing.assert_array_equal(np.unique(edges), [0, 255])

    def test_trackbar_change_refreshes_all_stages_and_saves_binary(self):
        image, _ = sample_image()
        # 화면 호출만 대체하고 실제 문서 검출과 파일 저장을 수행한다.
        windows = {name: Mock() for name in (
            "namedWindow", "moveWindow", "createTrackbar", "getTrackbarPos",
            "imshow", "waitKey", "getWindowProperty", "destroyAllWindows"
        )}
        windows["getTrackbarPos"].side_effect = [3, 20, 50, 4, 30, 85]
        windows["getWindowProperty"].return_value = 1
        windows["waitKey"].side_effect = [ord("s"), ord("q")]
        with TemporaryDirectory() as folder, patch.multiple(cv2, **windows), patch.object(
            app, "scan", wraps=scan
        ) as process, redirect_stdout(io.StringIO()):
            out = Path(folder) / "scan.png"
            app.interactive(image, Settings(), "a4", out)
            np.testing.assert_array_equal(read_image(out)[:, :, 0], scan(image).binary)
        self.assertEqual([c.args[1] for c in process.call_args_list], [Settings(), Settings(9, 30, 85)])
        self.assertEqual([c.args[0] for c in windows["createTrackbar"].call_args_list], list(app.SLIDERS))
        for name in app.WINDOWS:
            self.assertIn(call(name, cv2.WINDOW_AUTOSIZE), windows["namedWindow"].call_args_list)
            self.assertEqual(sum(c.args[0] == name for c in windows["imshow"].call_args_list), 2)
        windows["destroyAllWindows"].assert_called_once()


class DatasetTests(unittest.TestCase):
    def test_all_originals_match_evaluation(self):
        with (ROOT / "data/labels.csv").open(encoding="utf-8-sig") as f:
            labels = list(csv.DictReader(f))
        with (ROOT / "outputs/metrics.csv").open(encoding="utf-8-sig") as f:
            results = {r["id"]: r for r in csv.DictReader(f)}
        self.assertEqual(len(results), 20)
        self.assertEqual(len(labels), 20)
        for row in labels:
            key = row["id"]
            with self.subTest(case=key):
                image = read_image(ROOT / "data/images" / (key + ".png"))
                result = scan(image, paper=row["paper"])
                ref = np.fromstring(row["corners"], np.float32, sep=" ").reshape(4, 2) if row["corners"] else None
                measured = grade(result, ref, image.shape)
                self.assertEqual(measured["status"], results[key]["status"])
                if measured["status"] == "성공":
                    saved = read_image(ROOT / "outputs/scans" / (key + ".png"))
                    np.testing.assert_array_equal(saved[:, :, 0], result.binary)


if __name__ == "__main__":
    unittest.main()
