from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import time
from typing import Protocol

import cv2
import numpy as np

from parking.config import Layout
from parking.charts import OccupancyChart
from parking.detector import Detection
from parking.occupancy import OccupancyTracker, ParkingStatus
from parking.render import fit_display, render_frame
from parking.violations import DoubleParkingTracker


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


@dataclass(frozen=True)
class VideoSummary:
    frames: int
    status: ParkingStatus
    output: Path | None
    stopped: bool


def process_video(
    video: Path, layout: Layout, detector: Detector, output: Path | None = None,
    show: bool = True, overlap: float = 0.25, stable_frames: int = 3,
    detect_every: int = 1, show_boxes: bool = False,
    output_width: int = 1280,
    show_ids: bool = False,
    release_frames: int | None = None,
    report_dir: Path | None = None,
    double_parking: bool = True,
    double_parking_seconds: float = 3.0,
) -> VideoSummary:
    if detect_every < 1:
        raise ValueError("The detection interval must be at least 1.")
    if output is not None and output.resolve() == video.resolve():
        raise ValueError("The output video must use a different path from the source video.")
    if output is not None and output.suffix.lower() not in {".mp4", ".avi"}:
        raise ValueError("Choose an .mp4 or .avi output file.")
    cap = cv2.VideoCapture(str(video))
    writer = None
    count = 0
    stopped = False
    window = "Parking Vision | Space: pause | L: labels | O: overlays | Q / ESC: exit"
    preview_ids, preview_spaces = show_ids, True
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open the video: {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        chart = OccupancyChart(report_dir, video, fps) if report_dir else None
        tracker = None
        violations = None
        status = None
        detections: list[Detection] = []
        if show:
            cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        while True:
            started = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            if tracker is None:
                tracker = OccupancyTracker(layout, width, height, overlap, stable_frames, release_frames)
                if double_parking:
                    violations = DoubleParkingTracker(layout, width, height, double_parking_seconds)
            if count % detect_every == 0:
                detections = detector.detect(frame)
                status = tracker.update(detections)
                if violations is not None:
                    status = replace(status, double_parked=violations.update(detections, count / fps))
            assert status is not None
            if chart is not None:
                chart.record(count, status)
            scale = min(1.0, output_width / width)
            display_frame = (cv2.resize(frame, (round(width * scale), round(height * scale)),
                                         interpolation=cv2.INTER_AREA) if scale < 1 else frame)
            display_detections = None
            if show_boxes:
                display_detections = [Detection(
                    tuple(v * scale for v in d.box), d.confidence, d.label,
                    tuple(tuple(v * scale for v in p) for p in d.polygon) if d.polygon is not None else None,
                ) for d in detections]
            seconds = count / fps
            annotated = render_frame(display_frame, layout, status, seconds, display_detections, show_ids=show_ids)
            if output is not None:
                annotated = cv2.copyMakeBorder(
                    annotated, 0, annotated.shape[0] % 2, 0, annotated.shape[1] % 2,
                    cv2.BORDER_CONSTANT, value=(25, 29, 37),
                )
            if output is not None and writer is None:
                output.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*("mp4v" if output.suffix.lower() == ".mp4" else "MJPG"))
                writer = cv2.VideoWriter(str(output), fourcc, fps, (annotated.shape[1], annotated.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot create the output video: {output}")
            if writer is not None:
                writer.write(annotated)
            count += 1
            if count == 1 or count % max(1, round(fps * 5)) == 0:
                progress = f"{count}/{total_frames}" if total_frames > 0 else str(count)
                print(f"Frames: {progress} | Free: {status.free}/{status.total}", flush=True)
            if show:
                preview = annotated
                if preview_ids != show_ids or not preview_spaces:
                    preview = render_frame(display_frame, layout, status, seconds, display_detections,
                                           show_ids=preview_ids, show_spaces=preview_spaces)
                elapsed = time.perf_counter() - started
                delay = max(1, round((1 / fps - elapsed) * 1000))
                paused = False
                while True:
                    cv2.imshow(window, fit_display(preview))
                    key = cv2.waitKey(50 if paused else delay) & 0xFF
                    if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        stopped = True
                        break
                    if key == ord(" "):
                        paused = not paused
                    elif key in (ord("l"), ord("L"), ord("o"), ord("O")):
                        if key in (ord("l"), ord("L")):
                            preview_ids = not preview_ids
                        else:
                            preview_spaces = not preview_spaces
                        preview = render_frame(display_frame, layout, status, seconds, display_detections,
                                               show_ids=preview_ids, show_spaces=preview_spaces)
                        cv2.imshow(window, fit_display(preview))
                    if not paused:
                        break
                if stopped:
                    break
        if count == 0 or status is None:
            raise ValueError("The video contains no readable frames.")
        if chart is not None:
            chart.save(stopped)
        return VideoSummary(count, status, output, stopped)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
