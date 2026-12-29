"""문서 검출과 투시 변환. GUI와 일괄 평가에서 같은 함수를 호출한다."""

from dataclasses import dataclass
from math import atan2
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


# 사용자가 고르는 고정 출력 크기 (너비, 높이). 검출에는 관여하지 않는다.
SIZES = {
    "a4": (900, 1273),
    "landscape": (1273, 900),
    "receipt": (700, 1400),
    "card": (1080, 600),
}


@dataclass(frozen=True)
class Settings:
    """창, CLI, 일괄 실험이 함께 사용하는 한 번의 검출 설정."""
    kernel: int = 7
    low: int = 20
    high: int = 50

    def __post_init__(self):
        if self.kernel not in range(1, 32, 2):
            raise ValueError("블러 크기는 1~31 사이의 홀수여야 합니다.")
        if not 0 <= self.low < self.high <= 255:
            raise ValueError("Canny 값은 0 ≤ low < high ≤ 255여야 합니다.")


@dataclass
class Scan:
    gray: np.ndarray
    blurred: np.ndarray
    edges: np.ndarray
    overlay: np.ndarray
    corners: Optional[np.ndarray] = None
    matrix: Optional[np.ndarray] = None
    warped: Optional[np.ndarray] = None
    binary: Optional[np.ndarray] = None
    source: str = "none"


def read_image(path: Path) -> np.ndarray:
    # Windows에서 한글 경로도 처리할 수 있도록 바이트로 읽는다.
    if not path.exists():
        raise FileNotFoundError(f"이미지 파일이 없습니다. 경로를 확인하세요. {path}")
    if not path.is_file():
        raise ValueError(f"폴더 대신 이미지 파일을 지정하세요. {path}")
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if not data.size:
        raise ValueError(f"빈 파일입니다. 원본 사진을 확인하세요. {path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"손상된 파일이거나 지원하지 않는 이미지 형식입니다. {path}")
    if min(image.shape[:2]) < 16:
        raise ValueError(f"너비와 높이가 모두 16픽셀 이상인 사진을 사용하세요. {path}")
    return image


def save_image(path: Path, image: np.ndarray) -> int:
    """저장 후 파일 크기를 확인하고 실제 바이트 수를 반환한다."""
    ok, buf = cv2.imencode(path.suffix, image)
    if not ok or not buf.size:
        raise OSError(f"인코딩 실패 {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    size = path.write_bytes(buf.tobytes())
    if size != buf.nbytes or path.stat().st_size != size:
        raise OSError(f"저장한 이미지의 크기가 올바르지 않습니다. {path}")
    return size


def preprocess(image: np.ndarray):
    """원본은 보존하고 검출용 BGR 사본과 흑백 영상, 좌표 복원용 배율을 만든다."""
    height, width = image.shape[:2]
    scale = min(1.0, 960 / max(height, width))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return small, gray, scale


def detect_edges(channel: np.ndarray, settings: Settings):
    """단일 채널의 잡음을 줄인 영상과 Canny 경계 지도를 반환한다."""
    kernel = (settings.kernel, settings.kernel)
    blurred = cv2.GaussianBlur(channel, kernel, 0)
    edges = cv2.Canny(blurred, settings.low, settings.high)
    return blurred, edges


def order_corners(points: np.ndarray) -> np.ndarray:
    """중심 주위를 시계방향으로 돈 뒤, 수평에 가까운 대변 중 위쪽 변부터 읽는다."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    cx, cy = points.mean(axis=0)
    # 이미지에서 y는 아래로 증가하므로 atan2 오름차순은 시계방향이다.
    ring = np.array(sorted(points, key=lambda p: atan2(p[1] - cy, p[0] - cx)))
    sides = np.roll(ring, -1, axis=0) - ring
    lengths = np.hypot(sides[:, 0], sides[:, 1])
    if np.any(lengths == 0):
        raise ValueError("중복된 꼭짓점입니다.")
    horizontal = np.abs(sides[:, 0]) / lengths
    pair = max((0, 1), key=lambda i: horizontal[i] + horizontal[i + 2])
    start = min((pair, pair + 2), key=lambda i: ring[i, 1] + ring[(i + 1) % 4, 1])
    return np.roll(ring, -start, axis=0)


def find_document(edges: np.ndarray) -> Optional[np.ndarray]:
    # 약간 끊긴 엣지를 연결한다. 내부 윤곽도 탐색해 복잡한 배경에 대응한다.
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    h, w = edges.shape
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour)
        if area < 0.12 * h * w:
            break
        perimeter = cv2.arcLength(contour, True)
        for ratio in (0.015, 0.025, 0.04):
            quad = cv2.approxPolyDP(contour, ratio * perimeter, True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            # 화면 끝에 걸친 프레임과 원래 윤곽에서 크게 벗어난 근사를 제외한다.
            points = quad.reshape(4, 2)
            if np.any(points <= 0) or np.any(points >= (w - 1, h - 1)):
                continue
            if abs(area / cv2.contourArea(quad) - 1) <= 0.15:
                return order_corners(points)
    return None


def rectify(image: np.ndarray, corners: np.ndarray, size: Tuple[int, int]):
    """정렬된 네 점으로 투시 행렬을 구하고 원본을 고정 크기의 직사각형으로 펼친다."""
    w, h = size
    target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv2.getPerspectiveTransform(corners, target)
    warped = cv2.warpPerspective(image, matrix, size)
    return matrix, warped


def binarize(warped: np.ndarray) -> np.ndarray:
    """정면 영상의 지역별 밝기를 반영해 흑백 스캔본을 만든다."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )


def scan(image: np.ndarray, settings: Settings = Settings(), paper: str = "a4",
         *, use_blue: bool = True) -> Scan:
    height, width = image.shape[:2]
    small, gray, scale = preprocess(image)
    blurred, edges = detect_edges(gray, settings)
    corners = find_document(edges)
    source = "gray"

    # 흰 종이와 따뜻한 색의 책상은 명도가 비슷해도 파란 성분의 차이가 날 수 있다.
    if use_blue:
        blue_blur, blue_edges = detect_edges(small[:, :, 0], settings)
        blue = find_document(blue_edges)
        if blue is not None and (corners is None or cv2.contourArea(blue) > cv2.contourArea(corners)):
            corners, source = blue, "blue"
            blurred, edges = blue_blur, blue_edges

    result = Scan(gray, blurred, edges, image.copy())
    if corners is None:
        return result
    corners /= scale
    result.corners, result.source = corners, source
    lines = np.rint(corners).astype(np.int32)
    cv2.polylines(result.overlay, [lines], True, (15, 35, 250), 5, cv2.LINE_AA)
    for i, point in enumerate(lines, 1):
        x, y = map(int, point)
        cv2.circle(result.overlay, (x, y), 11, (15, 35, 250), -1, cv2.LINE_AA)
        pos = (max(3, min(x + 12, width - 35)), max(30, min(y + 30, height - 8)))
        cv2.putText(result.overlay, str(i), pos, 0, 1, (255, 255, 255), 6, cv2.LINE_AA)
        cv2.putText(result.overlay, str(i), pos, 0, 1, (15, 35, 250), 2, cv2.LINE_AA)
    result.matrix, result.warped = rectify(image, corners, SIZES[paper])
    result.binary = binarize(result.warped)
    return result
