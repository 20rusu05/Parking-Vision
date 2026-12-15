from __future__ import annotations

import cv2
import numpy as np

from parking.config import Layout, Space
from parking.render import WHITE, fit_display
from parking.viewport import Viewport


class SpaceSelector:
    HEADER = 136
    WINDOW = "Mark parking spaces - Parking Vision"
    BUTTONS = (("n", "New space (N)"), ("e", "Edit (E)"), ("u", "Undo (U)"),
               ("delete", "Delete (D)"), ("l", "Labels (L)"), ("f", "Reset zoom (F)"), ("s", "Save (S)"))

    def __init__(self, frame: np.ndarray, source: str, existing: Layout | None = None,
                 reference_second: float = 0.0):
        self.original = frame
        self.height, self.width = frame.shape[:2]
        self.display_height, self.display_width = fit_display(frame, 1200, 640).shape[:2]
        self.view = Viewport(self.display_width, self.display_height)
        self.source = source
        self.reference_second = reference_second
        self.spaces = list(existing.spaces) if existing else []
        self.pending: list[tuple[float, float]] = []
        self.mode = "edit" if self.spaces else "new"
        self.selected: int | None = None
        self.show_ids = False
        self.message = ("Review spaces: select and drag corners; D deletes, N adds, S saves."
                        if self.spaces else
                        "Choose 4 corners in order around the outline. Scroll to zoom in for precision.")
        self.history: list[tuple[Space, ...]] = []
        self.drag = None
        self.pan = None
        self.save_requested = False
        self.buttons: list[tuple[str, tuple[int, int, int, int]]] = []

    def remember(self) -> None:
        self.history.append(tuple(self.spaces))
        self.history = self.history[-100:]

    def undo(self) -> None:
        if self.pending:
            self.pending.pop()
        elif self.history:
            self.spaces = list(self.history.pop())
        elif self.spaces:
            self.spaces.pop()
        self.selected = None
        self.message = "The last change was undone."

    def action(self, key: str) -> None:
        if self.drag is not None:
            self.finish_drag()
        if key == "u":
            self.undo()
        elif key == "n":
            self.mode, self.selected = "new", None
            self.pending.clear()
            self.message = "New space: choose its 4 corners in order around the outline."
        elif key == "e":
            self.mode = "edit"
            self.pending.clear()
            self.message = "Click a space to select it; drag its corners to adjust the outline."
        elif key == "d" and self.selected is not None:
            self.delete_selected()
        elif key in ("d", "delete"):
            self.mode = "delete"
            self.pending.clear()
            self.selected = None
            self.message = "Delete: click a space or its label. U undoes; E returns to editing."
        elif key == "r":
            self.pending.clear()
            self.message = "The points of the current outline were cleared."
        elif key == "f":
            self.view.reset()
            self.pan = None
            self.message = "Full image: zoom 1x, centered. Scroll or press + to zoom in."
        elif key == "l":
            self.show_ids = not self.show_ids
            self.message = "Labels shown for all spaces." if self.show_ids else "Labels hidden except for the selected space."
        elif key == "s":
            self.save_requested = True
        elif key in ("+", "=", "-"):
            self.view.zoom_at(1 / 1.4 if key == "-" else 1.4,
                              self.display_width / 2, self.display_height / 2)

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and y < self.HEADER:
            for key, (x1, y1, x2, y2) in self.buttons:
                if x1 <= x <= x2 and y1 <= y <= y2:
                    self.action(key)
                    return
            return
        y -= self.HEADER
        inside = 0 <= x < self.display_width and 0 <= y < self.display_height
        if event == cv2.EVENT_MOUSEWHEEL and inside:
            delta = (flags >> 16) & 0xFFFF
            if delta >= 32768:
                delta -= 65536
            self.view.zoom_at(1.4 if delta > 0 else 1 / 1.4, x, y)
            return
        if event == cv2.EVENT_MBUTTONDOWN and inside:
            self.pan = (x, y, self.view.cx, self.view.cy)
        elif event == cv2.EVENT_MBUTTONUP:
            self.pan = None
        elif event == cv2.EVENT_MOUSEMOVE and self.pan:
            px, py, cx, cy = self.pan
            self.view.cx = cx - (x - px) / ((self.display_width - 1) * self.view.zoom)
            self.view.cy = cy - (y - py) / ((self.display_height - 1) * self.view.zoom)
            self.view.clamp()
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            index, corner, _ = self.drag
            points = list(self.spaces[index].points)
            points[corner] = tuple(float(v) for v in np.clip(self.view.image_point(x, y), 0, 1))
            self.spaces[index] = Space(self.spaces[index].id, tuple(points))
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            self.finish_drag()
        elif event == cv2.EVENT_MOUSEMOVE and self.mode == "delete":
            self.selected = self.space_at(x, y) if inside else None
            if self.selected is not None:
                self.message = f"Click to delete {self.spaces[self.selected].id}. U undoes the deletion."
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.undo()
        elif event == cv2.EVENT_LBUTTONDOWN and inside:
            if self.mode == "delete":
                self.selected = self.space_at(x, y)
                self.delete_selected()
            elif self.mode == "edit":
                self.select_corner(x, y)
            else:
                self.add_point(x, y)

    def finish_drag(self) -> None:
        index, _, previous = self.drag
        try:
            Layout(self.width, self.height, (self.spaces[index],)).validate()
        except ValueError:
            self.spaces = list(previous)
            self.message = "Invalid outline: the corner was restored to its previous position."
        else:
            if tuple(self.spaces) != previous:
                self.history.append(previous)
                self.history = self.history[-100:]
            self.message = "Outline adjusted. U undoes this change."
        self.drag = None

    def delete_selected(self) -> None:
        if self.selected is None:
            self.message = "No space here. Click inside an outline or on its label; scroll to zoom in."
            return
        self.remember()
        removed = self.spaces.pop(self.selected)
        self.selected = None
        self.drag = None
        self.message = f"{removed.id} removed. U undoes; S saves changes."

    @staticmethod
    def label_bounds(points: np.ndarray, label: str) -> tuple[int, int, int, int]:
        center = np.mean(points, axis=0).astype(int)
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        left = int(center[0] - width // 2)
        return left - 2, int(center[1] - height - 3), left + width + 2, int(center[1] + 3)

    def space_at(self, x: int, y: int) -> int | None:
        for index in reversed(range(len(self.spaces))):
            if not self.show_ids and index != self.selected:
                continue
            points = self.view.screen_points(self.spaces[index].points)
            center = np.mean(points, axis=0)
            if not (0 <= center[0] < self.display_width and 0 <= center[1] < self.display_height):
                continue
            x1, y1, x2, y2 = self.label_bounds(points, self.spaces[index].id)
            if x1 <= x <= x2 and y1 <= y <= y2:
                return index
        for index in reversed(range(len(self.spaces))):
            points = self.view.screen_points(self.spaces[index].points)
            if cv2.pointPolygonTest(points, (float(x), float(y)), False) >= 0:
                return index
        return None

    def select_corner(self, x: int, y: int) -> None:
        if self.selected is not None:
            points = self.view.screen_points(self.spaces[self.selected].points)
            distances = np.linalg.norm(points - [x, y], axis=1)
            corner = int(distances.argmin())
            if distances[corner] <= 8:
                self.drag = (self.selected, corner, tuple(self.spaces))
                return
        self.selected = self.space_at(x, y)
        if self.selected is None:
            self.message = "Select a space or its label. Press Delete to enable deletion by clicking."
            return
        self.message = f"{self.spaces[self.selected].id} selected. Drag a corner or press D / Delete."
        points = self.view.screen_points(self.spaces[self.selected].points)
        distances = np.linalg.norm(points - [x, y], axis=1)
        corner = int(distances.argmin())
        if distances[corner] <= 8:
            self.drag = (self.selected, corner, tuple(self.spaces))

    def add_point(self, x: int, y: int) -> None:
        self.pending.append(self.view.image_point(x, y))
        if len(self.pending) != 4:
            return
        used = {int(space.id[1:]) for space in self.spaces
                if space.id.startswith("P") and space.id[1:].isdigit()}
        number = 1
        while number in used:
            number += 1
        candidate = Space(f"P{number:03d}", tuple(self.pending))
        try:
            Layout(self.width, self.height, (candidate,)).validate()
            polygon = candidate.pixels(self.width, self.height).astype(np.float32)
            area = cv2.contourArea(polygon)
            for space in self.spaces:
                other = space.pixels(self.width, self.height).astype(np.float32)
                intersection = cv2.intersectConvexConvex(polygon, other)[0]
                if intersection / min(area, cv2.contourArea(other)) > 0.75:
                    raise ValueError("This space almost completely overlaps an existing space.")
        except ValueError as error:
            self.message = str(error)
        else:
            self.remember()
            self.spaces.append(candidate)
            self.selected = len(self.spaces) - 1
            self.message = f"{candidate.id} added. Continue with the next space or press Save."
        self.pending.clear()

    def draw(self) -> np.ndarray:
        image = self.view.image(self.original)
        for index, space in enumerate(self.spaces):
            points = self.view.screen_points(space.points)
            selected = index == self.selected
            color = ((70, 70, 255) if self.mode == "delete" else (255, 190, 70)) if selected else (60, 210, 245)
            cv2.polylines(image, [points], True, color, 2 if selected else 1, cv2.LINE_AA)
            center = np.mean(points, axis=0).astype(int)
            if (self.show_ids or selected) and 0 <= center[0] < self.display_width and 0 <= center[1] < self.display_height:
                x1, y1, x2, y2 = self.label_bounds(points, space.id)
                cv2.rectangle(image, (x1, y1), (x2, y2), (25, 29, 37), -1)
                cv2.putText(image, space.id, (x1 + 2, int(center[1])), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, color, 1, cv2.LINE_AA)
            if self.mode == "edit" and selected:
                for point in points:
                    cv2.circle(image, tuple(point), 6, color, -1, cv2.LINE_AA)
        if self.pending:
            points = self.view.screen_points(self.pending)
            cv2.polylines(image, [points], False, (255, 180, 70), 2, cv2.LINE_AA)
            for point in points:
                cv2.circle(image, tuple(point), 4, (255, 180, 70), -1)
        header = np.full((self.HEADER, self.display_width, 3), (25, 29, 37), dtype=np.uint8)
        modes = {"new": "NEW SPACE", "edit": "EDIT", "delete": "DELETE"}
        selection = self.spaces[self.selected].id if self.selected is not None else "-"
        title = (f"SPACES: {len(self.spaces)}   |   MODE: {modes[self.mode]}"
                 f"   |   ZOOM: {self.view.zoom:.1f}x   |   SELECTED: {selection}   |   POINTS: {len(self.pending)}/4")
        texts = ((title, 23), ("Scroll / +/-: zoom | Middle button + drag: pan | R: clear points | ESC: exit", 96),
                 (self.message, 122))
        for text, baseline in texts:
            text_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.49, 1)[0][0]
            scale = min(0.49, 0.49 * (self.display_width - 20) / max(1, text_width))
            cv2.putText(header, text, (10, baseline), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 1, cv2.LINE_AA)
        self.buttons.clear()
        x = 10
        for key, label in self.BUTTONS:
            width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)[0][0] + 20
            self.buttons.append((key, (x, 37, x + width, 68)))
            color = ((65, 65, 170) if key == "delete" and self.mode == "delete"
                     else (70, 115, 65) if key == "l" and self.show_ids
                     else (70, 115, 65) if key == "s" else (65, 70, 82))
            cv2.rectangle(header, (x, 37), (x + width, 68), color, -1)
            cv2.putText(header, label, (x + 10, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.43, WHITE, 1, cv2.LINE_AA)
            x += width + 7
        return np.concatenate((header, image), axis=0)

    def fit_screen(self) -> None:
        try:
            from tkinter import Tk
            root = Tk()
            root.withdraw()
            width, height = root.winfo_screenwidth(), root.winfo_screenheight()
            root.destroy()
            self.display_height, self.display_width = fit_display(
                self.original, min(1500, width - 100), max(240, height - self.HEADER - 140)
            ).shape[:2]
            self.view = Viewport(self.display_width, self.display_height)
        except Exception:
            pass

    def run(self) -> Layout | None:
        self.fit_screen()
        cv2.namedWindow(self.WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.WINDOW, self.on_mouse)
        try:
            while True:
                cv2.imshow(self.WINDOW, self.draw())
                key = cv2.waitKeyEx(25)
                if cv2.getWindowProperty(self.WINDOW, cv2.WND_PROP_VISIBLE) < 1 or key == 27:
                    return None
                if key in (8, 127, 65535, 3014656):
                    self.action("d")
                elif 0 <= key < 128:
                    self.action(chr(key).lower())
                if self.save_requested:
                    self.save_requested = False
                    if self.pending:
                        self.message = "Complete the current outline or press R to clear it."
                    elif not self.spaces:
                        self.message = "Mark at least one space before saving."
                    else:
                        layout = Layout(self.width, self.height, tuple(self.spaces), self.source, self.reference_second)
                        layout.validate()
                        return layout
        finally:
            cv2.destroyAllWindows()
