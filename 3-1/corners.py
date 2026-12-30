"""이미지 좌표의 볼록 사각형을 순수 파이썬으로 정렬한다. y는 아래로 증가한다."""


def _cross(a, b, p):
    """화면에서 A → B의 오른쪽에 P가 있으면 양수다."""
    return ((b[0] - a[0]) * (p[1] - a[1])
            - (b[1] - a[1]) * (p[0] - a[0]))


def order_corners(points):
    """입력 순서와 무관하게 좌상, 우상, 우하, 좌하 순서의 좌표 목록을 만든다."""
    vertices = [(float(x), float(y)) for x, y in points]
    if len(vertices) != 4:
        raise ValueError("꼭짓점 네 개가 필요합니다.")
    if len(set(vertices)) != 4:
        raise ValueError("중복된 꼭짓점입니다.")

    # 시작점을 고정한다. x가 같으면 더 위에 있는 점을 택한다.
    left = vertices[0]
    for point in vertices[1:]:
        if point < left:
            left = point

    # 나머지 두 점이 모두 오른쪽에 놓이는 변만 따라가면 시계 방향이다.
    ring = [left]
    while len(ring) < 4:
        a = ring[-1]
        for b in vertices:
            if b in ring:
                continue
            if all(_cross(a, b, p) > 0 for p in vertices if p != a and p != b):
                ring.append(b)
                break
        else:
            raise ValueError("네 점이 볼록 사각형을 이루지 않습니다.")

    # 수평도 합이 더 큰 대변 쌍 중 중점의 y가 작은 변을 윗변으로 고른다.
    horizontal = []
    middle_y = []
    for i in range(4):
        x, y = ring[i]
        nx, ny = ring[(i + 1) % 4]
        dx, dy = nx - x, ny - y
        horizontal.append(abs(dx) / (dx * dx + dy * dy) ** 0.5)
        middle_y.append((y + ny) / 2)

    start = 0
    if horizontal[1] + horizontal[3] > horizontal[0] + horizontal[2]:
        start = 1
    if middle_y[start] > middle_y[start + 2]:
        start += 2
    return ring[start:] + ring[:start]
