"""표준 원본 20장의 EDA, 파라미터 비교, 기울기 통제 실험 및 HTML 보고서 생성."""

import base64
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform

import cv2
import numpy as np

from scanner import SIZES, Settings, read_image, save_image, scan


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
GROUPS = ["단순 배경·정면", "그림자", "비스듬한 촬영", "복잡한 배경"]
TRIALS = {
    "A": Settings(),
    "B": Settings(5, 50, 150),
    "C": Settings(9, 20, 50),
    "D": Settings(3, 10, 30),
    "E": Settings(7, 50, 150),
    "F": Settings(5, 20, 50),
    "G": Settings(5, 70, 200),
}
# 입력 이미지를 하나의 평면으로 간주한 별도 실험. 원본 20장 집계에서 제외한다.
TILTS = {"06": 45, "07": 50, "12": 55, "13": 60, "20": 65}


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def brightness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256)
    p10, median, p90 = np.percentile(gray, [10, 50, 90])
    return hist, {
        "mean": round(float(gray.mean()), 1),
        "std": round(float(gray.std()), 1),
        "p10": round(float(p10), 1),
        "median": round(float(median), 1),
        "p90": round(float(p90), 1),
        "dark_pct": round(float(hist[:80].sum() * 100 / gray.size), 1),
    }


def grade(result, reference, shape):
    """순서까지 같은 수동 기준점과 비교한다. 검출 좌표 자체를 정답으로 쓰지 않는다."""
    metrics = {"status": "미검출", "error_pct": None, "warp_pct": None}
    if result.corners is None:
        return metrics
    if reference is None:
        return dict(metrics, status="비대상 검출")
    diagonal = math.hypot(*shape[:2])
    error = float(np.linalg.norm(result.corners - reference, axis=1).max()) / diagonal
    if result.warped is None or result.binary is None or result.matrix is None:
        return dict(metrics, status="변환 실패")
    h, w = result.binary.shape
    projected = cv2.perspectiveTransform(reference[None, :, :], result.matrix)[0]
    ideal = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    warp = float(np.max(np.abs(projected / [w - 1, h - 1] - ideal)))
    ok = error <= 0.02 and warp <= 0.05 and result.binary.min() < result.binary.max()
    return {
        "status": "성공" if ok else "오검출",
        "error_pct": round(error * 100, 3),
        "warp_pct": round(warp * 100, 3),
    }


def assess(result, reference, shape):
    return {
        **grade(result, reference, shape),
        "source": result.source,
        "edge_pct": round(np.count_nonzero(result.edges) * 100 / result.edges.size, 2),
        "points": None if result.corners is None else result.corners.round().astype(int).tolist(),
    }


def thumbnail(image, limit=670):
    if image is None:
        return None
    s = min(1, limit / max(image.shape[:2]))
    thumb = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        raise ValueError("보고서 미리보기 인코딩 실패")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def tilt_image(image, reference, degree):
    # 가로축 주위로 평면을 회전한 뒤 핀홀 카메라로 투영한다. 위쪽이 더 멀어진다.
    h, w = image.shape[:2]
    plane = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    center = np.float32([(w - 1) / 2, (h - 1) / 2])
    x, y = (plane - center).T
    theta = math.radians(degree)
    focal = 2.0 * max(w, h)
    factor = 0.75 * focal / (focal - y * math.sin(theta))
    projected = np.column_stack((x * factor, y * math.cos(theta) * factor)) + center
    matrix = cv2.getPerspectiveTransform(plane, projected.astype(np.float32))
    tilted = cv2.warpPerspective(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return tilted, cv2.perspectiveTransform(reference[None], matrix)[0]


def evaluate_case(row):
    key = row["id"]
    image = read_image(ROOT / "data" / "images" / f"{key}.png")
    paper = row["paper"]
    points = row["corners"]
    ref = np.fromstring(points, np.float32, sep=" ").reshape(4, 2) if points else None
    hist, stats = brightness(image)
    results = {}
    for name, settings in TRIALS.items():
        result = scan(image, settings, paper)
        results[name] = assess(result, ref, image.shape)
        if name == "A":
            primary = result
    gray_only = scan(image, TRIALS["A"], paper, use_blue=False)
    results["gray"] = assess(gray_only, ref, image.shape)
    if results["A"]["status"] == "성공":
        save_image(OUT / "scans" / f"{key}.png", primary.binary)

    case = {
        **row, **stats,
        "shape": list(image.shape), "hist": hist.tolist(), "trials": results,
        "work_shape": list(primary.gray.shape),
        "images": [thumbnail(frame) for frame in (
            image, primary.gray, primary.blurred, primary.edges, primary.overlay,
            primary.warped, primary.binary,
        )],
    }
    if primary.matrix is not None:
        case["matrix"] = primary.matrix.round(7).tolist()
    if key in TILTS:
        tilted, tilted_ref = tilt_image(image, ref, TILTS[key])
        tilt_result = scan(tilted, TRIALS["A"], paper)
        case["tilt"] = {
            "id": key, "degrees": TILTS[key], **assess(tilt_result, tilted_ref, tilted.shape),
            "image": thumbnail(tilt_result.overlay, 420),
        }
    return case


def make_summary(cases):
    rows = []
    for group in GROUPS + ["전체"]:
        subset = [c for c in cases if group == "전체" or c["group"] == group]
        success = sum(c["trials"]["A"]["status"] == "성공" for c in subset)
        rows.append({
            "group": group, "count": len(subset), "success": success,
            "failure": len(subset) - success, "rate_pct": round(100 * success / len(subset), 1),
            "with_reference": sum(bool(c["corners"]) for c in subset),
        })
    return rows


def export_results(cases, summary):
    fields = ("id", "original", "group", "lighting", "angle", "background", "paper",
              "mean", "std", "p10", "median", "p90", "dark_pct", "corners", "observation")
    write_csv("summary.csv", summary)
    write_csv("metrics.csv", [
        {**{name: c[name] for name in fields}, **c["trials"]["A"]} for c in cases
    ])
    write_csv("histograms.csv", [
        {"id": c["id"], **dict(enumerate(c["hist"]))} for c in cases
    ])
    write_csv("experiments.csv", [
        {"id": c["id"], "trial": name, **asdict(TRIALS.get(name, TRIALS["A"])), **result}
        for c in cases for name, result in c["trials"].items()
    ])
    write_csv("tilts.csv", [
        {k: v for k, v in c["tilt"].items() if k != "image"} for c in cases if "tilt" in c
    ])


def build_html(cases, summary):
    payload = {
        "cases": cases, "summary": summary, "sizes": SIZES,
        "settings": {key: asdict(value) for key, value in TRIALS.items()},
        "runtime": f"Python {platform.python_version()} · OpenCV {cv2.__version__} · NumPy {np.__version__}",
    }
    template = (ROOT / "templates" / "report.html.in").read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = template.replace("__REPORT_DATA__", data.replace("</", "<\\/"))
    (ROOT / "report.html").write_text(html, encoding="utf-8")


def main():
    with (ROOT / "data" / "labels.csv").open(encoding="utf-8-sig") as file:
        labels = list(csv.DictReader(file))
    if [r["id"] for r in labels] != [f"{i:02d}" for i in range(1, 21)]:
        raise ValueError("표준 이미지 01~20의 기록을 확인하세요.")
    OUT.mkdir(exist_ok=True)
    cases = [evaluate_case(row) for row in labels]
    summary = make_summary(cases)
    export_results(cases, summary)
    build_html(cases, summary)
    for row in summary:
        print(f"{row['group']}  {row['success']}/{row['count']}  {row['rate_pct']:.0f}%")
    print("보고서", ROOT / "report.html")


if __name__ == "__main__":
    main()
