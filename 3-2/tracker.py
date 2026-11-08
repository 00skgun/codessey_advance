"""Distance/IoU tracking without learned models or SciPy."""
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


def center(box):
    x, y, w, h = box
    return np.array([x + w / 2, y + h / 2], dtype=np.float64)


def iou(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    intersection = max(0, right - x) * max(0, bottom - y)
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return intersection / union if union > 0 else 0.0


def hungarian(cost):
    """Minimum-cost rectangular assignment, O(n^2 m), using dual potentials.

    Returns min(n, m) pairs. Gating/unmatched dummies belong to the caller.
    """
    a = np.asarray(cost, dtype=float)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("cost must be a finite 2D matrix")
    if not a.size:
        return []
    transposed = a.shape[0] > a.shape[1]
    if transposed:
        a = a.T
    n, m = a.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, way = np.zeros(m + 1, dtype=int), np.zeros(m + 1, dtype=int)
    for row in range(1, n + 1):
        p[0] = row
        j0 = 0
        minimum, used = np.full(m + 1, np.inf), np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], np.inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    reduced = a[i0 - 1, j - 1] - u[i0] - v[j]
                    if reduced < minimum[j]:
                        minimum[j], way[j] = reduced, j0
                    if minimum[j] < delta:
                        delta, j1 = minimum[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    pairs = [(int(p[j] - 1), j - 1) for j in range(1, m + 1) if p[j]]
    return [(j, i) for i, j in pairs] if transposed else pairs


def assign(cost, valid, method="greedy"):
    """One-to-one gated assignment; Hungarian prioritizes valid cardinality."""
    n, m = cost.shape
    if not n or not m:
        return []
    if method == "greedy":
        pairs, used_rows, used_cols = [], set(), set()
        for i, j in sorted(zip(*np.where(valid)), key=lambda ij: (cost[ij], *ij)):
            if i not in used_rows and j not in used_cols:
                pairs.append((int(i), int(j)))
                used_rows.add(i)
                used_cols.add(j)
        return pairs
    if method != "hungarian":
        raise ValueError("unknown assignment method")
    # Each row may use its own dummy. A large penalty makes a valid match
    # preferable to leaving a row unmatched, without forcing invalid edges.
    penalty = (min(n, m) + 1) * (float(np.max(np.abs(cost))) + 1)
    padded = np.full((n, m + n), penalty)
    padded[:, :m] = np.where(valid, cost, penalty * (n + m + 1))
    return [(i, j) for i, j in hungarian(padded) if j < m and valid[i, j]]


@dataclass
class Track:
    id: int
    box: tuple
    missed: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=80))
    kalman: object = None


class Tracker:
    def __init__(self, max_distance=80, max_missed=15, assignment="greedy",
                 metric="centroid", min_iou=0.1, kalman=False):
        if max_distance <= 0 or max_missed < 0 or not 0 <= min_iou <= 1:
            raise ValueError("invalid tracking thresholds")
        if metric not in ("centroid", "iou") or assignment not in ("greedy", "hungarian"):
            raise ValueError("invalid tracking method")
        self.max_distance, self.max_missed = max_distance, max_missed
        self.assignment, self.metric, self.min_iou = assignment, metric, min_iou
        self.use_kalman, self.tracks, self.next_id = kalman, {}, 1

    def _new(self, box):
        track = Track(self.next_id, tuple(box))
        self.next_id += 1
        if self.use_kalman:
            k = cv2.KalmanFilter(4, 2)
            k.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1],
                                           [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
            k.measurementMatrix = np.eye(2, 4, dtype=np.float32)
            k.processNoiseCov = np.eye(4, dtype=np.float32) * 0.1
            k.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
            k.errorCovPost = np.eye(4, dtype=np.float32) * 10
            cx, cy = center(box)
            k.statePost = np.array([[cx], [cy], [0], [0]], dtype=np.float32)
            track.kalman = k
        track.history.append(tuple(center(box).astype(int)))
        self.tracks[track.id] = track

    def update(self, boxes):
        boxes = [tuple(map(int, b)) for b in boxes]
        if any(len(b) != 4 or b[2] <= 0 or b[3] <= 0 for b in boxes):
            raise ValueError("boxes must be positive xywh rectangles")
        tracks = list(self.tracks.values())
        predicted = []
        for t in tracks:
            c = t.kalman.predict()[:2, 0] if t.kalman is not None else center(t.box)
            predicted.append((c[0] - t.box[2] / 2, c[1] - t.box[3] / 2, *t.box[2:]))
        cost = np.zeros((len(tracks), len(boxes)))
        for i, pred in enumerate(predicted):
            for j, box in enumerate(boxes):
                cost[i, j] = (np.linalg.norm(center(pred) - center(box)) if self.metric == "centroid"
                              else 1 - iou(pred, box))
        valid = cost <= self.max_distance if self.metric == "centroid" else cost <= 1 - self.min_iou
        pairs = assign(cost, valid, self.assignment)
        matched_tracks, matched_boxes = set(), set()
        for i, j in pairs:
            t = tracks[i]
            t.box, t.missed = boxes[j], 0
            if t.kalman is not None:
                t.kalman.correct(center(t.box).astype(np.float32).reshape(2, 1))
            t.history.append(tuple(center(t.box).astype(int)))
            matched_tracks.add(t.id)
            matched_boxes.add(j)
        for t in tracks:
            if t.id not in matched_tracks:
                t.missed += 1
                if t.missed > self.max_missed:
                    del self.tracks[t.id]
        for j, box in enumerate(boxes):
            if j not in matched_boxes:
                self._new(box)
        # Missing tracks are retained internally, never reported as observations.
        return [t for t in self.tracks.values() if t.missed == 0]
