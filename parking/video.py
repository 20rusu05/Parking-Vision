import math

import cv2
import numpy as np


def read_reference_frame(cap, second: float, skip_black: bool = True):
    def read_at(time):
        cap.set(cv2.CAP_PROP_POS_MSEC, time * 1000)
        ok, frame = cap.read()
        return frame if ok else None

    frame = read_at(second)
    if frame is None:
        raise ValueError("Cannot read the reference frame. Check the time and video file.")
    if not skip_black:
        return frame, second
    fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    end = min(second + 10, (frames - 1) / fps) if math.isfinite(fps) and fps > 0 and frames > 0 else second + 10
    candidate = second
    while True:
        gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
        if gray.std() >= 8 and np.mean(gray > 20) >= .08:
            return frame, candidate
        candidate += .5
        if candidate > end:
            raise ValueError("No visible frame found within the next 10 seconds. Choose a video with visible parking spaces.")
        frame = read_at(candidate)
        if frame is None:
            raise ValueError("Cannot read a visible frame for parking space detection.")
