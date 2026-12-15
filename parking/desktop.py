from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import webbrowser

from parking.config import RunOptions


@dataclass
class LaunchOptions:
    video: str
    output: str = ""
    save_video: bool = True
    configure: str = "auto"
    double_parking: bool = True
    double_parking_seconds: str = "3"

    def options(self) -> RunOptions:
        video = Path(self.video.strip())
        if not self.video.strip() or not video.is_file():
            raise ValueError("Choose an existing video file.")
        output = None
        if self.save_video:
            output = Path(self.output.strip())
            if not self.output.strip() or output.suffix.lower() not in {".mp4", ".avi"}:
                raise ValueError("Choose an .mp4 or .avi output file.")
            if output.resolve() == video.resolve():
                raise ValueError("Choose a different output path to preserve the original video.")
        if self.configure not in {"saved", "review", "auto", "manual"}:
            raise ValueError("Unknown parking space mode.")
        seconds = 3.0
        if self.double_parking:
            import math
            try:
                seconds = float(self.double_parking_seconds.replace(",", "."))
            except ValueError as error:
                raise ValueError("The confirmation time must be a number of seconds.") from error
            if not math.isfinite(seconds) or seconds < .5:
                raise ValueError("The confirmation time must be at least 0.5 seconds.")
        return RunOptions(video=video, output=output, mode=self.configure,
                          double_parking=self.double_parking, double_parking_seconds=seconds)


def styled_root(title: str):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title(title)
    root.configure(background="#111827")
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TFrame", background="#111827")
    style.configure("TLabel", background="#111827", foreground="#e5e7eb", font=("Segoe UI", 10))
    style.configure("Title.TLabel", font=("Segoe UI", 23, "bold"), foreground="#f8fafc")
    style.configure("Muted.TLabel", foreground="#9ca3af")
    style.configure("TButton", font=("Segoe UI", 10), padding=(12, 8))
    style.configure("Start.TButton", background="#2563eb", foreground="white", font=("Segoe UI", 11, "bold"))
    style.map("Start.TButton", background=[("active", "#1d4ed8")])
    style.configure("TCheckbutton", background="#111827", foreground="#e5e7eb", font=("Segoe UI", 10))
    style.map("TCheckbutton", background=[("active", "#111827")], foreground=[("disabled", "#6b7280")])
    style.configure("TEntry", padding=7)
    style.configure("TCombobox", padding=6)
    root.option_add("*TCombobox*Listbox.font", ("Segoe UI", 10))
    return root


class StartMenu:
    MODES = {"Automatically detect spaces": "auto", "Review saved spaces": "review",
             "Mark spaces manually from scratch": "manual",
             "Start with saved spaces": "saved"}

    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk

        self.root, self.result = root, None
        root.geometry("820x570")
        root.minsize(720, 540)
        self.video, self.output = (tk.StringVar(root) for _ in range(2))
        self.mode = tk.StringVar(root, next(iter(self.MODES)))
        self.save_video, self.double_parking = tk.BooleanVar(root, True), tk.BooleanVar(root, True)
        self.confirm_seconds = tk.StringVar(root, "3")
        self.error = tk.StringVar(root)
        panel = ttk.Frame(root, padding=28)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(0, weight=1)
        ttk.Label(panel, text="Parking Vision", style="Title.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(panel, text="Choose an aerial (top-down) video and start parking detection.", style="Muted.TLabel").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(2, 20))
        ttk.Label(panel, text="Video").grid(row=2, column=0, sticky="w")
        ttk.Entry(panel, textvariable=self.video).grid(row=3, column=0, sticky="ew", pady=(5, 14), padx=(0, 10))
        ttk.Button(panel, text="Choose video…", command=self.browse_video).grid(row=3, column=1, pady=(5, 14))
        ttk.Label(panel, text="Parking spaces").grid(row=9, column=0, sticky="w")
        ttk.Combobox(panel, textvariable=self.mode, values=list(self.MODES), state="readonly").grid(
            row=10, column=0, columnspan=2, sticky="ew", pady=(5, 15))
        ttk.Checkbutton(panel, text="Save the processed video", variable=self.save_video,
                        command=self.toggle_output).grid(row=11, column=0, columnspan=2, sticky="w")
        self.output_entry = ttk.Entry(panel, textvariable=self.output)
        self.output_entry.grid(row=12, column=0, sticky="ew", padx=(0, 10), pady=(6, 14))
        self.output_button = ttk.Button(panel, text="Save as…", command=self.browse_output)
        self.output_button.grid(row=12, column=1, pady=(6, 14))
        ttk.Checkbutton(panel, text="Flag possible parking across two spaces", variable=self.double_parking,
                        command=self.toggle_confirmation).grid(row=13, column=0, columnspan=2, sticky="w")
        duration = ttk.Frame(panel)
        duration.grid(row=14, column=0, columnspan=2, sticky="w", pady=(8, 8))
        ttk.Label(duration, text="Confirm after").pack(side="left")
        self.seconds_entry = ttk.Entry(duration, textvariable=self.confirm_seconds, width=6)
        self.seconds_entry.pack(side="left", padx=8)
        ttk.Label(duration, text="seconds stationary in the video").pack(side="left")
        ttk.Label(panel, text="The occupancy chart opens when processing finishes.", style="Muted.TLabel").grid(
            row=15, column=0, columnspan=2, sticky="w", pady=(6, 3))
        ttk.Label(panel, textvariable=self.error, foreground="#fca5a5", wraplength=700).grid(
            row=16, column=0, columnspan=2, sticky="w", pady=(5, 8))
        actions = ttk.Frame(panel)
        actions.grid(row=17, column=0, columnspan=2, sticky="e")
        ttk.Button(actions, text="Close", command=root.destroy).pack(side="left", padx=(0, 10))
        self.start_button = ttk.Button(actions, text="Start processing", style="Start.TButton", command=self.start)
        self.start_button.pack(side="left")
        root.bind("<Return>", lambda event: self.start())

    def browse_video(self):
        from tkinter import filedialog
        filename = filedialog.askopenfilename(parent=self.root, title="Choose a video", initialdir=str(Path.cwd()),
                                              filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.m4v"), ("All files", "*.*")])
        if filename:
            self.video.set(filename)
            self.output.set(str(Path("outputs") / (Path(filename).stem + "-result.mp4")))

    def browse_output(self):
        from tkinter import filedialog
        filename = filedialog.asksaveasfilename(parent=self.root, title="Save the processed video", defaultextension=".mp4",
                                               initialfile=Path(self.output.get() or "result.mp4").name,
                                               filetypes=[("MP4", "*.mp4"), ("AVI", "*.avi")])
        if filename:
            self.output.set(filename)

    def toggle_output(self):
        state = "normal" if self.save_video.get() else "disabled"
        self.output_entry.configure(state=state)
        self.output_button.configure(state=state)

    def toggle_confirmation(self):
        self.seconds_entry.configure(state="normal" if self.double_parking.get() else "disabled")

    def start(self):
        if self.save_video.get() and not self.output.get().strip() and self.video.get().strip():
            self.output.set(str(Path("outputs") / (Path(self.video.get()).stem + "-result.mp4")))
        try:
            self.result = LaunchOptions(
                video=self.video.get(), output=self.output.get(), save_video=self.save_video.get(),
                configure=self.MODES[self.mode.get()], double_parking=self.double_parking.get(),
                double_parking_seconds=self.confirm_seconds.get(),
            ).options()
        except ValueError as error:
            self.error.set(str(error))
            return
        self.root.destroy()


def choose_start_options() -> RunOptions | None:
    root = styled_root("Parking Vision — Start")
    menu = StartMenu(root)
    root.mainloop()
    return menu.result


def open_path(path: Path, parent) -> None:
    from tkinter import messagebox
    try:
        if not path.exists():
            raise OSError(f"The file no longer exists: {path}")
        if hasattr(os, "startfile"):
            os.startfile(str(path.resolve()))
        else:
            webbrowser.open(path.resolve().as_uri())
    except OSError as error:
        messagebox.showerror("Cannot open the result", str(error), parent=parent)


class ResultsWindow:
    def __init__(self, root, chart: Path, output: Path | None, frames: int, stopped: bool):
        from tkinter import ttk
        from PIL import Image, ImageTk

        panel = ttk.Frame(root, padding=24)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="Processing stopped" if stopped else "Processing complete", style="Title.TLabel").pack(anchor="w")
        ttk.Label(panel, text=f"{frames} frames processed · Parking occupancy over time",
                  style="Muted.TLabel").pack(anchor="w", pady=(4, 14))
        with Image.open(chart) as original:
            image = original.copy()
        image.thumbnail((min(1100, root.winfo_screenwidth() - 100), max(180, root.winfo_screenheight() - 300)))
        self.preview = ImageTk.PhotoImage(image, master=root)
        ttk.Label(panel, image=self.preview).pack(fill="both", expand=True)
        ttk.Label(panel, text=str(chart.parent.resolve()), style="Muted.TLabel", wraplength=image.width).pack(
            anchor="w", pady=(10, 14))
        actions = ttk.Frame(panel)
        actions.pack(fill="x")
        ttk.Button(actions, text="Open chart", command=lambda: open_path(chart, root)).pack(side="left", padx=(0, 8))
        if output is not None:
            ttk.Button(actions, text="Open video", command=lambda: open_path(output, root)).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="Open folder", command=lambda: open_path(chart.parent, root)).pack(side="left")
        ttk.Button(actions, text="Close", command=root.destroy).pack(side="right", padx=(12, 0))
        root.resizable(False, False)


def show_results(chart: Path, output: Path | None, frames: int, stopped: bool) -> None:
    root = styled_root("Parking Vision — Results")
    try:
        window = ResultsWindow(root, chart, output, frames, stopped)
        root.results_view = window
        root.mainloop()
    finally:
        try:
            root.destroy()
        except Exception:
            pass
