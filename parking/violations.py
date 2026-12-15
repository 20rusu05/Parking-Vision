from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math

import cv2
import numpy as np

from parking.config import Layout
from parking.detector import Detection


@dataclass(frozen=True)
class DoubleParkingAlert:
    spaces: tuple[str, str]
    points: tuple[tuple[float, float], ...]


@dataclass
class Candidate:
    anchor: np.ndarray
    since: float


class DoubleParkingTracker:
    def __init__(self, layout: Layout, width: int, height: int, seconds: float = 3.0):
        if not math.isfinite(seconds) or seconds < .5:
            raise ValueError("Confirming parking across two spaces requires at least 0.5 seconds.")
        layout.validate()
        layout.check_frame(width, height)
        self.layout, self.width, self.height, self.seconds = layout, width, height, seconds
        self.polygons = [s.pixels(width, height).astype(np.float32) for s in layout.spaces]
        self.areas = [cv2.contourArea(p) for p in self.polygons]
        self.lower_bounds = np.asarray([p.min(axis=0) for p in self.polygons])
        self.upper_bounds = np.asarray([p.max(axis=0) for p in self.polygons])
        self.neighbors = set()
        for i, j in combinations(range(len(self.polygons)), 2):
            first, second = self.polygons[i], self.polygons[j]
            gap = np.linalg.norm(np.maximum(0, np.maximum(self.lower_bounds[i] - self.upper_bounds[j],
                                                         self.lower_bounds[j] - self.upper_bounds[i])))
            if gap > .3 * math.sqrt(min(self.areas[i], self.areas[j])):
                continue
            intersection = cv2.intersectConvexConvex(first, second)[0]
            if intersection == 0:
                distance = min(
                    min(abs(cv2.pointPolygonTest(second, tuple(float(v) for v in point), True)) for point in first),
                    min(abs(cv2.pointPolygonTest(first, tuple(float(v) for v in point), True)) for point in second),
                )
                if distance > .3 * math.sqrt(min(self.areas[i], self.areas[j])):
                    continue
            if intersection / min(self.areas[i], self.areas[j]) <= .1:
                self.neighbors.add((i, j))
        self.candidates: dict[tuple[int, int], Candidate] = {}

    @staticmethod
    def stationary(anchor: np.ndarray, current: np.ndarray) -> bool:
        area_a, area_b = cv2.contourArea(anchor), cv2.contourArea(current)
        intersection = cv2.intersectConvexConvex(anchor, current)[0]
        union = area_a + area_b - intersection
        short_side = max(1.0, min(cv2.minAreaRect(anchor)[1]))
        displacement = np.linalg.norm(anchor.mean(axis=0) - current.mean(axis=0))
        return union > 0 and intersection / union >= .7 and displacement <= .2 * short_side

    def update(self, detections: list[Detection], seconds: float) -> tuple[DoubleParkingAlert, ...]:
        observed: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
        contours = [(d, contour) for d in detections if (contour := d.contour()) is not None]
        for detection, contour in contours:
            if detection.confidence < .35:
                continue
            area = cv2.contourArea(contour)
            lower, upper = contour.min(axis=0), contour.max(axis=0)
            overlaps = {}
            nearby = np.flatnonzero(np.all(upper > self.lower_bounds, axis=1) &
                                    np.all(lower < self.upper_bounds, axis=1))
            for index in nearby:
                polygon, slot_area = self.polygons[index], self.areas[index]
                intersection = cv2.intersectConvexConvex(polygon, contour)[0]
                if intersection / area >= .3 and intersection / slot_area >= .15:
                    overlaps[index] = intersection
            for pair in combinations(sorted(overlaps), 2):
                if pair not in self.neighbors:
                    continue
                common = cv2.intersectConvexConvex(self.polygons[pair[0]], self.polygons[pair[1]])[1]
                duplicate = (cv2.intersectConvexConvex(common, contour)[0]
                             if common is not None and len(common) >= 3 and cv2.contourArea(common) > 0 else 0)
                if any((overlaps[index] - duplicate) / area < .3 for index in pair):
                    continue
                if self.explained_by_separate_vehicles(contour, pair, [
                    other for d, other in contours
                    if d is not detection and d.confidence >= detection.confidence
                ]):
                    continue
                coverage = (overlaps[pair[0]] + overlaps[pair[1]] - duplicate) / area
                if coverage >= .65 and (pair not in observed or coverage > observed[pair][0]):
                    observed[pair] = coverage, contour
        next_candidates = {}
        alerts = []
        for pair, (_, contour) in observed.items():
            previous = self.candidates.get(pair)
            candidate = (previous if previous is not None and self.stationary(previous.anchor, contour)
                         else Candidate(contour.copy(), seconds))
            next_candidates[pair] = candidate
            if seconds - candidate.since + 1e-9 >= self.seconds:
                normalized = contour / [self.width - 1, self.height - 1]
                alerts.append(DoubleParkingAlert(tuple(self.layout.spaces[i].id for i in pair),
                                                 tuple(tuple(float(v) for v in point) for point in normalized)))
        self.candidates = next_candidates
        return tuple(alerts)

    def explained_by_separate_vehicles(
        self, contour: np.ndarray, pair: tuple[int, int], others: list[np.ndarray],
    ) -> bool:
        contained: list[list[np.ndarray]] = [[], []]
        for other in others:
            area = cv2.contourArea(other)
            if cv2.intersectConvexConvex(contour, other)[0] / area < .35:
                continue
            center = tuple(float(v) for v in other.mean(axis=0))
            for position, index in enumerate(pair):
                polygon = self.polygons[index]
                if (cv2.intersectConvexConvex(polygon, other)[0] / area >= .75
                        and cv2.pointPolygonTest(polygon, center, False) >= 0):
                    contained[position].append(other)
        for first in contained[0]:
            for second in contained[1]:
                intersection = cv2.intersectConvexConvex(first, second)[0]
                union = cv2.contourArea(first) + cv2.contourArea(second) - intersection
                if union <= 0 or intersection / union >= .2:
                    continue
                first_overlap = cv2.intersectConvexConvex(contour, first)[0]
                second_overlap = cv2.intersectConvexConvex(contour, second)[0]
                common = cv2.intersectConvexConvex(first, second)[1]
                duplicate = (cv2.intersectConvexConvex(contour, common)[0]
                             if common is not None and len(common) >= 3 and cv2.contourArea(common) > 0 else 0)
                if (first_overlap + second_overlap - duplicate) / cv2.contourArea(contour) >= .65:
                    return True
        return False
