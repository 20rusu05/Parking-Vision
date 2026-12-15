from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import cv2
import numpy as np

from parking.config import Layout, Space


@dataclass(frozen=True)
class SlotProposal:
    points: tuple[tuple[float, float], ...]
    confidence: float
    occupied: bool

    def bounds(self) -> tuple[float, float, float, float]:
        points = np.asarray(self.points)
        return float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())


def decode_slots(boxes, scores, labels, shape: tuple[int, int],
                 occupied_class: int, confidence: float) -> list[SlotProposal]:
    height, width = shape
    proposals = []
    for box, score, label in zip(boxes, scores, labels):
        if (not np.isfinite([*box, score, label]).all() or not confidence <= score <= 1
                or label not in (0, 1)):
            continue
        x1, y1, x2, y2 = np.clip(box, [0, 0, 0, 0], [width - 1, height - 1, width - 1, height - 1])
        points = ((float(x1), float(y1)), (float(x2), float(y1)),
                  (float(x2), float(y2)), (float(x1), float(y2)))
        if x2 <= x1 or y2 <= y1 or cv2.contourArea(np.rint(points).astype(np.int32)) < 4:
            continue
        proposals.append(SlotProposal(points, float(score), int(label) == occupied_class))
    return sorted(proposals, key=lambda proposal: proposal.confidence, reverse=True)


def proposals_layout(proposals: list[SlotProposal], width: int, height: int,
                     source: str, second: float = 0.0) -> Layout:
    ordered = sorted(proposals, key=lambda proposal: (proposal.bounds()[1], proposal.bounds()[0]))
    spaces = tuple(Space(f"P{i:03d}", tuple((x / (width - 1), y / (height - 1)) for x, y in p.points))
                   for i, p in enumerate(ordered, 1))
    result = Layout(width, height, spaces, source, second)
    result.validate()
    return result


def merge_slots(proposals: list[SlotProposal]) -> list[SlotProposal]:
    kept: list[SlotProposal] = []
    for proposal in sorted(proposals, key=lambda p: p.confidence, reverse=True):
        polygon = np.asarray(proposal.points, dtype=np.float32)
        area = cv2.contourArea(polygon)
        if not cv2.isContourConvex(polygon) or area < 4:
            continue
        duplicate = False
        for other in kept:
            other_polygon = np.asarray(other.points, dtype=np.float32)
            other_area = cv2.contourArea(other_polygon)
            intersection = cv2.intersectConvexConvex(polygon, other_polygon)[0]
            if (intersection / (area + other_area - intersection) > .35
                    or intersection / min(area, other_area) > .65):
                duplicate = True
                break
        if not duplicate:
            kept.append(proposal)
    return kept


def filter_isolated_slots(proposals: list[SlotProposal]) -> list[SlotProposal]:
    if len(proposals) < 12:
        return proposals
    boxes = np.asarray([p.bounds() for p in proposals])
    sizes = boxes[:, 2:] - boxes[:, :2]
    centers = (boxes[:, 2:] + boxes[:, :2]) / 2
    areas = sizes[:, 0] * sizes[:, 1]
    kept = []
    for index, proposal in enumerate(proposals):
        differences = np.abs(centers - centers[index])
        spans = np.maximum(sizes, sizes[index])
        ratio = np.maximum(areas, areas[index]) / np.minimum(areas, areas[index])
        aligned = (((differences[:, 0] <= .35 * spans[:, 0]) &
                    (differences[:, 1] >= .45 * spans[:, 1]) & (differences[:, 1] <= 1.7 * spans[:, 1])) |
                   ((differences[:, 1] <= .35 * spans[:, 1]) &
                    (differences[:, 0] >= .45 * spans[:, 0]) & (differences[:, 0] <= 1.7 * spans[:, 0])))
        aligned &= ratio < 2
        aligned[index] = False
        if proposal.confidence >= .8 or aligned.any():
            kept.append(proposal)
    return kept if len(kept) >= .7 * len(proposals) else proposals


def crop_origins(length: int, edge: int) -> list[int]:
    if length <= edge:
        return [0]
    return sorted(set(range(0, length - edge + 1, max(1, round(edge * .75)))) | {length - edge})


class SlotDetector:
    def __init__(self, model: str | Path | None = None, confidence: float = .35,
                 image_size: int = 1920, device: str = "cpu"):
        if not 0 < confidence <= 1:
            raise ValueError("The confidence threshold must be greater than 0 and at most 1.")
        if image_size < 32:
            raise ValueError("The space detector resolution must be at least 32.")
        runtime = Path(__file__).resolve().parents[1] / ".runtime"
        for variable, folder in (("YOLO_CONFIG_DIR", "ultralytics"), ("MPLCONFIGDIR", "matplotlib")):
            target = runtime / folder
            target.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(variable, str(target))
        from ultralytics import YOLO

        model_path = Path(model) if model is not None else (
            Path(__file__).resolve().parents[1] / "models/parking-lot-yolo26m.pt"
        )
        if not model_path.is_file():
            raise ValueError(f"Missing parking space model: {model_path}")
        self.model = YOLO(model_path)
        names = self.model.names
        names = dict(enumerate(names)) if isinstance(names, list) else names
        classes = {name: index for index, name in names.items()}
        if self.model.task != "detect" or set(classes) != {"space-empty", "space-occupied"}:
            raise ValueError("Incompatible model: requires detection classes space-empty and space-occupied.")
        self.occupied_class = classes["space-occupied"]
        self.confidence = confidence
        self.image_size = image_size
        self.device = device

    def _predict(self, frame: np.ndarray, image_size: int) -> list[SlotProposal]:
        result = self.model.predict(source=frame, conf=self.confidence, imgsz=image_size,
                                    device=self.device, verbose=False, max_det=1000, agnostic_nms=True)[0]
        if result.boxes is None:
            return []
        return decode_slots(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(),
                            result.boxes.cls.cpu().numpy(), frame.shape[:2],
                            self.occupied_class, self.confidence)

    def detect(self, frame: np.ndarray) -> list[SlotProposal]:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 2:
            raise ValueError("The detector requires a three-channel BGR image of at least 2 x 2 pixels.")
        proposals = self._predict(frame, self.image_size)
        height, width = frame.shape[:2]
        if max(height, width) >= 1280 and min(height, width) >= 720:
            edge = min(min(height, width), max(768, int(np.ceil(max(height, width) / 3 / 32)) * 32))
            for y in crop_origins(height, edge):
                for x in crop_origins(width, edge):
                    crop = frame[y:y + edge, x:x + edge]
                    for proposal in self._predict(crop, min(self.image_size, 1280)):
                        x1, y1, x2, y2 = proposal.bounds()
                        if ((x > 0 and x1 < 8) or (y > 0 and y1 < 8) or
                            (x + edge < width and x2 > edge - 9) or (y + edge < height and y2 > edge - 9)):
                            continue
                        proposals.append(SlotProposal(tuple((a + x, b + y) for a, b in proposal.points),
                                                      proposal.confidence, proposal.occupied))
            rotated = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            for proposal in self._predict(rotated, self.image_size):
                points = tuple((y, height - 1 - x) for x, y in proposal.points)
                proposals.append(SlotProposal(points, proposal.confidence, proposal.occupied))
        return filter_isolated_slots(merge_slots(proposals))
