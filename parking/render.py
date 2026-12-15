from __future__ import annotations

import cv2
import numpy as np

from parking.config import Layout
from parking.detector import Detection
from parking.occupancy import ParkingStatus

FREE = (70, 210, 65)
OCCUPIED = (65, 65, 235)
WHITE = (242, 245, 249)
WARNING = (30, 165, 255)


def fit_display(image: np.ndarray, max_width: int = 1280, max_height: int = 800) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, max_width / width, max_height / height)
    if scale == 1:
        return image
    return cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)


def render_frame(
    frame: np.ndarray, layout: Layout, status: ParkingStatus,
    seconds: float = 0.0, detections: list[Detection] | None = None,
    show_ids: bool = False, show_spaces: bool = True,
) -> np.ndarray:
    if len(layout.spaces) != status.total:
        raise ValueError("The state count does not match the layout.")
    height, width = frame.shape[:2]
    image = frame.copy()
    polygons = [space.pixels(width, height) for space in layout.spaces]
    flagged = {space for alert in status.double_parked for space in alert.spaces}
    colors = [WARNING if space.id in flagged else OCCUPIED if state else FREE
              for space, state in zip(layout.spaces, status.occupied)]
    ui_scale = max(0.45, width / 1280)
    label_scale = max(0.4, 0.6 * ui_scale)
    for space, polygon, color in zip(layout.spaces, polygons, colors):
        if not show_spaces:
            break
        cv2.polylines(image, [polygon], True, color, max(1, round(ui_scale)), cv2.LINE_AA)
        if not show_ids:
            continue
        center = np.mean(polygon, axis=0).astype(int)
        if not (0 <= center[0] < width and 0 <= center[1] < height):
            continue
        (tw, th), _ = cv2.getTextSize(space.id, cv2.FONT_HERSHEY_SIMPLEX, label_scale, 1)
        x = max(0, min(width - tw - 8, int(center[0]) - tw // 2))
        y = max(th + 5, min(height - 4, int(center[1]) + th // 2))
        cv2.rectangle(image, (x - 3, y - th - 4), (x + tw + 4, y + 4), (25, 29, 37), -1)
        cv2.putText(image, space.id, (x, y), cv2.FONT_HERSHEY_SIMPLEX, label_scale, WHITE, 1, cv2.LINE_AA)
    if detections is not None and show_spaces:
        for detection in detections:
            contour = detection.contour()
            if contour is not None:
                cv2.polylines(image, [np.rint(contour).astype(np.int32)], True, (255, 210, 70), 1)

    if show_spaces:
        for alert in status.double_parked:
            points = np.rint(np.asarray(alert.points) * [width - 1, height - 1]).astype(np.int32)
            cv2.polylines(image, [points], True, WARNING, max(2, round(2 * ui_scale)), cv2.LINE_AA)
            label = "POSSIBLE TWO-SPACE PARKING: " + " + ".join(alert.spaces)
            font_scale = min(label_scale, .4 * width / max(1, cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .4, 1)[0][0] + 8))
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            x = max(3, min(width - tw - 4, int(points[:, 0].min())))
            y = max(th + 6, min(height - 5, int(points[:, 1].min()) - 7))
            cv2.rectangle(image, (x - 3, y - th - 4), (x + tw + 3, y + 4), (25, 29, 37), -1)
            cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, WARNING, 1, cv2.LINE_AA)

    scale = ui_scale
    header_height = max(64, round(94 * scale))
    header_height += header_height % 2
    header = np.full((header_height, width, 3), (25, 29, 37), dtype=np.uint8)
    cv2.putText(header, f"FREE: {status.free} / {status.total}", (14, round(header_height * 0.43)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95 * scale, FREE, 2, cv2.LINE_AA)
    details = f"OCCUPIED: {status.occupied_count}   |   TOTAL: {status.total}"
    if status.double_parked:
        details += f"   |   TWO-SPACE ALERTS: {len(status.double_parked)}"
    text_width = cv2.getTextSize(details, cv2.FONT_HERSHEY_SIMPLEX, .55 * scale, 1)[0][0]
    cv2.putText(header, details,
                (14, round(header_height * 0.79)), cv2.FONT_HERSHEY_SIMPLEX,
                .55 * scale * min(1, (width - 28) / max(1, text_width)), WARNING if status.double_parked else WHITE, 1, cv2.LINE_AA)
    if width >= 640:
        cv2.putText(header, f"VIDEO {int(seconds // 60):02d}:{int(seconds % 60):02d}",
                    (width - round(175 * scale), round(header_height * 0.43)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, WHITE, max(1, round(scale)), cv2.LINE_AA)
    return np.concatenate((header, image), axis=0)
