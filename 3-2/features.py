"""ORB re-identification with ratio test and geometric verification."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class MatchResult:
    keypoints: int
    matches: int
    inliers: int
    detected: bool
    polygon: object = None


class TargetMatcher:
    def __init__(self, image, ratio=0.75, min_inliers=8):
        if image is None or not image.size:
            raise ValueError("target image could not be read")
        self.orb = cv2.ORB_create(nfeatures=1200, edgeThreshold=15, fastThreshold=12)
        self.target = image
        self.keypoints, self.descriptors = self.orb.detectAndCompute(image, None)
        if self.descriptors is None or len(self.keypoints) < min_inliers:
            raise ValueError("target needs at least 8 textured ORB keypoints")
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ratio, self.min_inliers = ratio, min_inliers

    def match(self, frame):
        keypoints, descriptors = self.orb.detectAndCompute(frame, None)
        if descriptors is None or len(descriptors) < 2:
            return MatchResult(len(keypoints), 0, 0, False)
        candidates = [pair[0] for pair in self.bf.knnMatch(self.descriptors, descriptors, k=2)
                      if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance]
        # Multiple target points must not claim the same scene keypoint.
        unique = {}
        for m in sorted(candidates, key=lambda m: m.distance):
            unique.setdefault(m.trainIdx, m)
        good = list(unique.values())
        if len(good) < 4:
            return MatchResult(len(keypoints), len(good), 0, False)
        src = np.float32([self.keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        h, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        inliers = int(mask.sum()) if mask is not None else 0
        polygon, detected = None, False
        if h is not None and np.isfinite(h).all():
            height, width = self.target.shape[:2]
            corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
            polygon = cv2.perspectiveTransform(corners, h)
            area = abs(cv2.contourArea(polygon))
            scene_h, scene_w = frame.shape[:2]
            finite = np.isfinite(polygon).all()
            bounded = finite and (polygon[:, :, 0] >= -scene_w).all() and (polygon[:, :, 0] <= 2*scene_w).all() and (polygon[:, :, 1] >= -scene_h).all() and (polygon[:, :, 1] <= 2*scene_h).all()
            detected = bool(inliers >= self.min_inliers and inliers / len(good) >= 0.45
                            and bounded and 100 < area < scene_h * scene_w * 0.9
                            and cv2.isContourConvex(polygon))
        return MatchResult(len(keypoints), len(good), inliers, detected, polygon)
