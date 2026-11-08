"""MOG2 foreground extraction and contour filtering."""
import cv2
import numpy as np


class MotionDetector:
    def __init__(self, learning_rate=0.005, min_area=180, history=500):
        if not 0 <= learning_rate <= 1 or min_area <= 0:
            raise ValueError("invalid detector thresholds")
        self.learning_rate, self.min_area = learning_rate, min_area
        self.background = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=25, detectShadows=True)
        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, frame):
        raw = self.background.apply(frame, learningRate=self.learning_rate)
        mask = np.where(raw == 255, 255, 0).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Whole-frame illumination changes are logged in mask occupancy, rather
        # than being presented as one correctly tracked foreground object.
        max_area = frame.shape[0] * frame.shape[1] * 0.85
        boxes = [cv2.boundingRect(c) for c in contours
                 if self.min_area <= cv2.contourArea(c) <= max_area]
        return sorted(boxes), mask
