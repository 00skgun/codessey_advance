"""사진 한 장을 대화형 또는 명령줄 모드로 스캔한다."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from scanner import SIZES, Settings, read_image, save_image, scan


WINDOWS = ("1 Original", "2 Preprocessed", "3 Canny", "4 Corners", "5 Scan")
PANEL = "Settings"
SLIDERS = ("Blur radius", "Canny low", "Canny high")
NO_DOCUMENT = (
    "문서 미검출. 저장하지 않았습니다. 문서가 없는 사진이거나 테두리가 끊겼을 수 있습니다. "
    "네 모서리가 보이게 다시 찍거나 블러와 Canny 임계값을 조절하세요."
)


def input_path(argument):
    """명령줄 경로 또는 실행 후 입력한 경로 하나를 사용한다."""
    if argument is None:
        try:
            argument = input("이미지 경로 > ")
        except EOFError:
            raise ValueError("이미지 경로를 입력하거나 실행 인자로 전달하세요.") from None
    text = argument.strip().strip('"').strip("'")
    if not text:
        raise ValueError("이미지 경로가 비어 있습니다.")
    return Path(text).expanduser()


def save_scan(output, result, settings):
    """GUI와 일괄 실행에서 같은 방식으로 저장 결과를 기록한다."""
    if result.binary is None:
        print(NO_DOCUMENT, file=sys.stderr)
        return 1
    try:
        size = save_image(output, result.binary)
    except (OSError, cv2.error) as exc:
        print(f"[저장 실패] {output}  {exc}", file=sys.stderr)
        return 2
    print(f"[저장 완료] {output}  {size} bytes  {settings}  {result.source}")
    return 0


def cell_size():
    width, height = 1200, 760
    if sys.platform == "win32":
        import ctypes
        metrics = ctypes.windll.user32.GetSystemMetrics
        width, height = metrics(0), metrics(1)
    return min(600, (width - 90) // 3), min(470, (height - 220) // 2)


def preview(image, w, h):
    canvas = np.full((h, w, 3), 31, np.uint8)
    if image is None:
        cv2.putText(canvas, "No document found", (12, h // 2), 0, 0.65, (80, 160, 255), 2)
        return canvas
    ih, iw = image.shape[:2]
    ratio = min(w / iw, h / ih)
    tw, th = max(1, round(iw * ratio)), max(1, round(ih * ratio))
    thumb = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
    if thumb.ndim == 2:
        thumb = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
    x, y = (w - tw) // 2, (h - th) // 2
    canvas[y:y + th, x:x + tw] = thumb
    return canvas


def status_panel(width, settings, source, notice):
    panel = np.full((118, width, 3), 31, np.uint8)
    lines = [
        f"Kernel {settings.kernel}   Low {settings.low}   High {settings.high}",
        f"Edge source: {source}   |   S: save   Q: quit",
        notice,
    ]
    for j, line in enumerate(lines):
        cv2.putText(panel, line, (10, 26 + 34 * j), 0, min(0.55, width / 670),
                    (160, 236, 208) if j == 2 else (240, 240, 240), 1, cv2.LINE_AA)
    return panel


def interactive(image, settings, paper, output):
    w, h = cell_size()
    try:
        for i, title in enumerate(WINDOWS + (PANEL,)):
            cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
            cv2.moveWindow(title, 10 + (i % 3) * (w + 24), 10 + (i // 3) * (h + 55))
        initial = (settings.kernel // 2, settings.low, settings.high)
        for label, start, limit in zip(SLIDERS, initial, (15, 254, 255)):
            cv2.createTrackbar(label, PANEL, start, limit, lambda _: None)
        previous = None
        while True:
            radius, low, high = [cv2.getTrackbarPos(name, PANEL) for name in SLIDERS]
            if high <= low:
                high = low + 1
                cv2.setTrackbarPos(SLIDERS[2], PANEL, high)
            current = Settings(2 * radius + 1, low, high)
            if current != previous:
                result = scan(image, current, paper)
                stages = (image, result.blurred, result.edges, result.overlay, result.binary)
                for title, stage in zip(WINDOWS, stages):
                    cv2.imshow(title, preview(stage, w, h))
                notice = "Check red outline before saving" if result.binary is not None else "Try different settings"
                cv2.imshow(PANEL, status_panel(w, current, result.source, notice))
                previous = current
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if any(cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1 for name in WINDOWS + (PANEL,)):
                break
            if key in (ord("s"), ord("S")):
                status = save_scan(output, result, current)
                notice = ("Saved - see console for path", "No document - not saved", "Save failed - see console")[status]
                cv2.imshow(PANEL, status_panel(w, current, result.source, notice))
    finally:
        cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description="OpenCV 문서 스캐너 (S 저장, Q 또는 Esc 종료)")
    parser.add_argument("image", nargs="?", help="문서 사진 경로. 생략하면 실행 후 입력")
    parser.add_argument("--paper", choices=SIZES, default="a4", help="고정 출력 규격")
    parser.add_argument("--kernel", type=int, default=Settings.kernel)
    parser.add_argument("--low", type=int, default=Settings.low)
    parser.add_argument("--high", type=int, default=Settings.high)
    parser.add_argument("--out", type=Path, help="결과 PNG 또는 JPG 파일 경로")
    parser.add_argument("--headless", action="store_true", help="GUI 없이 한 번 검출하고 자동 저장")
    args = parser.parse_args(argv)
    try:
        path = input_path(args.image)
        settings = Settings(args.kernel, args.low, args.high)
        image = read_image(path)
        output = (args.out or (Path("scans") / f"{path.stem}_scan.png")).resolve()
        if output.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            raise ValueError(f"저장 형식은 PNG 또는 JPG여야 합니다. {output}")
        if output.exists() and output.samefile(path):
            raise ValueError(f"원본 보호를 위해 다른 저장 경로를 지정하세요. {output}")
        if args.headless:
            result = scan(image, settings, args.paper)
            return save_scan(output, result, settings)
        interactive(image, settings, args.paper, output)
    except (OSError, ValueError, cv2.error) as exc:
        print(f"실행 오류  {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
