from __future__ import annotations

from pathlib import Path

from parking.occupancy import ParkingStatus


class OccupancyChart:
    def __init__(self, directory: Path, video: Path, fps: float):
        self.directory, self.video, self.fps = directory, video, fps
        self.rows: list[tuple[float, float]] = []

    def record(self, frame: int, status: ParkingStatus) -> None:
        self.rows.append((frame / self.fps,
                          100 * status.occupied_count / status.total))

    def save(self, stopped: bool) -> None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        self.directory.mkdir(parents=True, exist_ok=True)
        figure = Figure(figsize=(10, 4.5), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        seconds = [r[0] for r in self.rows] + [len(self.rows) / self.fps]
        values = [r[1] for r in self.rows] + [self.rows[-1][1]]
        axis.step(seconds, values, where="post", color="#196ec5", linewidth=1.5)
        axis.fill_between(seconds, values, step="post", alpha=.15, color="#196ec5")
        axis.set(xlabel="Video time (seconds)", ylabel="Occupied spaces (%)",
                 title=f"Parking occupancy — {self.video.name}" + (" (processing stopped)" if stopped else ""),
                 ylim=(0, 100), xlim=(0, seconds[-1]))
        axis.grid(alpha=.25)
        figure.savefig(self.directory / "occupancy.png", dpi=160)
