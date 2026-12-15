from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class RunOptions:

    video: Path | None = None
    output: Path | None = None
    mode: str = "auto"
    no_display: bool = False
    configure_only: bool = False
    double_parking: bool = True
    double_parking_seconds: float = 3.0
    layout_path: Path | None = None
    report_dir: Path | None = None


@dataclass(frozen=True)
class Space:
    id: str
    points: tuple[tuple[float, float], ...]

    def pixels(self, width: int, height: int) -> np.ndarray:
        return np.rint(np.array(self.points) * [width - 1, height - 1]).astype(np.int32)


@dataclass(frozen=True)
class Layout:
    width: int
    height: int
    spaces: tuple[Space, ...]
    source: str = ""
    reference_second: float = 0.0

    def validate(self) -> None:
        if self.width < 2 or self.height < 2:
            raise ValueError("Layout resolution must be at least 2 x 2.")
        if not math.isfinite(self.reference_second) or self.reference_second < 0:
            raise ValueError("The layout reference time is invalid.")
        if not self.spaces:
            raise ValueError("Mark at least one parking space.")
        ids = set()
        for space in self.spaces:
            if not space.id or space.id in ids:
                raise ValueError("Each space must have a unique ID.")
            ids.add(space.id)
            if len(space.points) != 4 or any(len(p) != 2 for p in space.points):
                raise ValueError(f"Space {space.id} must have four corners.")
            if any(not math.isfinite(v) or not 0 <= v <= 1 for p in space.points for v in p):
                raise ValueError(f"Invalid coordinates for space {space.id}.")
            polygon = space.pixels(self.width, self.height)
            if not cv2.isContourConvex(polygon) or cv2.contourArea(polygon) < 4:
                raise ValueError(f"Space {space.id}: choose corners in outline order without self-intersections.")

    def check_frame(self, width: int, height: int) -> None:
        if abs((width / height) / (self.width / self.height) - 1) > 0.01:
            raise ValueError("The layout has a different aspect ratio. Mark spaces again using --configure.")


def default_layout_path(video: Path) -> Path:
    identity = str(video.resolve()).casefold()
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:10]
    return Path("configs") / f"{video.stem}-{digest}.json"


def save_layout(layout: Layout, path: Path) -> None:
    layout.validate()
    data = {
        "version": 1,
        "source": layout.source,
        "reference_second": layout.reference_second,
        "frame_size": [layout.width, layout.height],
        "spaces": [{"id": s.id, "points": s.points} for s in layout.spaces],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def load_layout(path: Path) -> Layout:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["version"] != 1:
            raise ValueError("Unknown layout version.")
        size = data["frame_size"]
        if len(size) != 2 or any(type(v) is not int for v in size):
            raise ValueError("Invalid layout resolution.")
        spaces = tuple(
            Space(str(item["id"]), tuple(tuple(float(v) for v in p) for p in item["points"]))
            for item in data["spaces"]
        )
        layout = Layout(size[0], size[1], spaces, str(data.get("source", "")),
                        float(data.get("reference_second", 0)))
        layout.validate()
        return layout
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Invalid layout ({path}): {error}") from error
