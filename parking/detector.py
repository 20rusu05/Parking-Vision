from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    confidence: float = 1.0
    label: str = "car"
    polygon: tuple[tuple[float, float], ...] | None = None

    def contour(self) -> np.ndarray | None:
        if self.polygon is not None:
            points = np.array(self.polygon, dtype=np.float32)
        else:
            x1, y1, x2, y2 = self.box
            if x2 <= x1 or y2 <= y1:
                return None
            points = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        if points.shape != (4, 2) or not np.isfinite(points).all() or not cv2.isContourConvex(points):
            return None
        return points if cv2.contourArea(points) > 0 else None


class VehicleDetector:
    def __init__(
        self, model_path: str = "models/yolo11n-obb.pt", confidence: float = 0.10,
        image_size: int = 1024, device: str = "cpu",
    ):
        runtime = Path(__file__).resolve().parents[1] / ".runtime"
        for variable, folder in (("YOLO_CONFIG_DIR", "ultralytics"), ("MPLCONFIGDIR", "matplotlib")):
            target = runtime / folder
            target.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(variable, str(target))
        from ultralytics import YOLO

        if not 0 < confidence <= 1:
            raise ValueError("The confidence threshold must be greater than 0 and at most 1.")
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(model_path)
        if self.model.task != "obb":
            raise ValueError("Aerial vehicle detection requires an oriented bounding box (OBB) model.")
        names = self.model.names
        self.names = dict(enumerate(names)) if isinstance(names, list) else names
        vehicle_names = {"small vehicle", "large vehicle"}
        self.classes = [i for i, name in self.names.items()
                        if name.lower().replace("-", " ").replace("_", " ") in vehicle_names]
        if not self.classes:
            raise ValueError("The aerial model must contain small-vehicle or large-vehicle classes.")
        self.confidence = confidence
        self.image_size = image_size
        self.device = device

    def detect(self, frame: np.ndarray) -> list[Detection]:
        result = self.model.predict(
            source=frame, conf=self.confidence, imgsz=self.image_size,
            classes=self.classes, device=self.device, verbose=False,
            max_det=1000,
        )[0]
        if result.obb is None:
            return []
        polygons = result.obb.xyxyxyxy.cpu().numpy()
        confidences = result.obb.conf.cpu().numpy()
        classes = result.obb.cls.cpu().numpy()
        return [
            Detection((float(p[:, 0].min()), float(p[:, 1].min()),
                       float(p[:, 0].max()), float(p[:, 1].max())),
                      float(score), self.names[int(class_id)],
                      tuple(tuple(float(v) for v in point) for point in p))
            for p, score, class_id in zip(polygons, confidences, classes)
        ]
