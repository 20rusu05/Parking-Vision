from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Viewport:
    width: int
    height: int
    zoom: float = 1.0
    cx: float = 0.5
    cy: float = 0.5

    def image_point(self, x: float, y: float) -> tuple[float, float]:
        return ((x / (self.width - 1) - 0.5) / self.zoom + self.cx,
                (y / (self.height - 1) - 0.5) / self.zoom + self.cy)

    def screen_points(self, points) -> np.ndarray:
        return np.rint((np.asarray(points) - [self.cx, self.cy]) * self.zoom *
                       [self.width - 1, self.height - 1] +
                       [(self.width - 1) / 2, (self.height - 1) / 2]).astype(np.int32)

    def clamp(self) -> None:
        half = 0.5 / self.zoom
        self.cx = float(np.clip(self.cx, half, 1 - half))
        self.cy = float(np.clip(self.cy, half, 1 - half))

    def zoom_at(self, factor: float, x: float, y: float) -> None:
        before = self.image_point(x, y)
        self.zoom = float(np.clip(self.zoom * factor, 1, 10))
        after = self.image_point(x, y)
        self.cx += before[0] - after[0]
        self.cy += before[1] - after[1]
        self.clamp()

    def reset(self) -> None:
        self.zoom, self.cx, self.cy = 1.0, 0.5, 0.5

    def image(self, original: np.ndarray) -> np.ndarray:
        height, width = original.shape[:2]
        sx = (self.width - 1) * self.zoom / (width - 1)
        sy = (self.height - 1) * self.zoom / (height - 1)
        tx = (self.width - 1) * (0.5 - self.cx * self.zoom)
        ty = (self.height - 1) * (0.5 - self.cy * self.zoom)
        return cv2.warpAffine(original, np.array([[sx, 0, tx], [0, sy, ty]], dtype=np.float32),
                              (self.width, self.height), flags=cv2.INTER_LINEAR)
