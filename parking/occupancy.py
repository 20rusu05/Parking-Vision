from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from parking.config import Layout
from parking.detector import Detection
from parking.violations import DoubleParkingAlert


@dataclass(frozen=True)
class ParkingStatus:
    occupied: tuple[bool, ...]
    double_parked: tuple[DoubleParkingAlert, ...] = ()

    @property
    def total(self) -> int:
        return len(self.occupied)

    @property
    def free(self) -> int:
        return self.total - sum(self.occupied)

    @property
    def occupied_count(self) -> int:
        return sum(self.occupied)


class OccupancyTracker:
    def __init__(
        self, layout: Layout, width: int, height: int,
        overlap_threshold: float = 0.25, stable_frames: int = 3,
        release_frames: int | None = None,
    ):
        layout.validate()
        layout.check_frame(width, height)
        if not 0 < overlap_threshold <= 1:
            raise ValueError("Overlap must be greater than 0 and at most 1.")
        if stable_frames < 1:
            raise ValueError("The confirmation count must be at least 1.")
        if release_frames is not None and release_frames < 1:
            raise ValueError("The release confirmation count must be at least 1.")
        self.polygons = [space.pixels(width, height).astype(np.float32) for space in layout.spaces]
        self.areas = [cv2.contourArea(p) for p in self.polygons]
        if any(area < 1 for area in self.areas):
            raise ValueError("A space is too small at the video resolution.")
        self.threshold = overlap_threshold
        self.stable_frames = stable_frames
        self.release_frames = stable_frames if release_frames is None else release_frames
        self._states: list[bool] | None = None
        self._streaks = [0] * len(self.polygons)

    def update(self, detections: list[Detection]) -> ParkingStatus:
        boxes = []
        for detection in detections:
            contour = detection.contour()
            if contour is not None:
                boxes.append(contour)
        observed = [False] * len(self.polygons)
        for box in boxes:
            vehicle_area = cv2.contourArea(box)
            center = tuple(float(v) for v in box.mean(axis=0))
            contained = []
            for index, (polygon, area) in enumerate(zip(self.polygons, self.areas)):
                intersection = cv2.intersectConvexConvex(polygon, box)[0]
                if intersection / area >= self.threshold:
                    observed[index] = True
                coverage = intersection / vehicle_area
                if coverage >= .6 and cv2.pointPolygonTest(polygon, center, False) >= 0:
                    contained.append((coverage, index))
            if contained:
                _, index = max(contained)
                observed[index] = True
        if self._states is None:
            self._states = observed.copy()
        else:
            for index, value in enumerate(observed):
                if value == self._states[index]:
                    self._streaks[index] = 0
                else:
                    self._streaks[index] += 1
                    confirmations = self.stable_frames if value else self.release_frames
                    if self._streaks[index] >= confirmations:
                        self._states[index] = value
                        self._streaks[index] = 0
        return ParkingStatus(tuple(self._states))
