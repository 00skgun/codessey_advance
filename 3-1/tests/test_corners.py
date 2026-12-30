"""정렬만 검증한다. OpenCV와 NumPy를 설치하지 않은 환경에서도 실행할 수 있다."""

import unittest
from itertools import permutations

from corners import order_corners


class CornerTests(unittest.TestCase):
    def test_all_input_orders(self):
        cases = [
            [(0, 0), (40, 0), (40, 80), (0, 80)],
            [(2.5, 1.5), (7.5, 1.5), (10, 6), (0, 6)],
            [(374, 92), (803, 245), (662, 497), (120, 203)],  # 15번 명함
            [(0, 2), (2, 0), (4, 2), (2, 4)],  # 수평도 동점 시 왼쪽 점부터
        ]
        for expected in cases:
            for permutation in permutations(expected):
                with self.subTest(points=permutation):
                    self.assertEqual(order_corners(permutation), expected)

    def test_invalid_geometry(self):
        for points in (
            [(0, 0), (4, 0), (0, 4)],           # 세 점
            [(0, 0), (4, 0), (4, 0), (0, 4)],   # 중복
            [(0, 0), (2, 0), (4, 0), (0, 4)],   # 세 점이 일직선
            [(0, 0), (4, 0), (1, 1), (0, 4)],   # 한 점이 삼각형 내부
        ):
            with self.subTest(points=points), self.assertRaises(ValueError):
                order_corners(points)
