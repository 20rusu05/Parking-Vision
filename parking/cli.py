from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import cv2

from parking.config import Layout, RunOptions, default_layout_path, load_layout, save_layout
from parking.detector import VehicleDetector
from parking.pipeline import process_video
from parking.selector import SpaceSelector
from parking.video import read_reference_frame


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Detect parking occupancy in top-down video. Run without arguments to open the menu.",
        allow_abbrev=False,
    )
    result.add_argument("--video", type=Path, help="Input video path.")
    result.add_argument("--output", type=Path, help="Save the processed video as .mp4 or .avi.")
    result.add_argument("--configure", action="store_true", help="Review saved spaces before processing.")
    result.add_argument("--no-display", action="store_true", help="Process without windows; requires --video, --output and a saved layout.")
    return result


def choose_video() -> Path | None:
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    try:
        filename = filedialog.askopenfilename(
            title="Choose a parking video", initialdir=str(Path.cwd()),
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.m4v"), ("All files", "*.*")],
        )
    finally:
        root.destroy()
    return Path(filename) if filename else None


def propose_spaces(frame, video: Path, second: float) -> Layout | None:
    print("Detecting spaces: full frame, detail crops and orientations. Please wait...", flush=True)
    try:
        from parking.slot_detector import SlotDetector, proposals_layout

        proposals = SlotDetector().detect(frame)
        if not proposals:
            print("The model found no spaces in this frame.")
            return None
        layout = proposals_layout(proposals, frame.shape[1], frame.shape[0], str(video), second)
    except Exception as error:
        print(f"Automatic detection is unavailable: {error}")
        return None
    print(f"{len(proposals)} spaces proposed. Review them in the editor and press S to save.", flush=True)
    return layout


def run(options: RunOptions) -> int:
    try:
        if options.mode not in {"auto", "review", "manual", "saved"}:
            raise ValueError("Unknown parking space mode.")
        if not math.isfinite(options.double_parking_seconds) or options.double_parking_seconds < .5:
            raise ValueError("The confirmation time must be at least 0.5 seconds.")
        if options.no_display and (options.video is None or options.output is None):
            raise ValueError("Headless processing requires an input video and an output path.")
        if options.no_display and options.configure_only:
            raise ValueError("Editing spaces requires a window.")
        video = options.video or choose_video()
        if video is None:
            print("Selection cancelled.")
            return 0
        video = video.resolve()
        if not video.is_file():
            raise ValueError(f"The video file does not exist: {video}")
        if options.output is not None:
            if options.output.resolve() == video:
                raise ValueError("The output cannot overwrite the original video.")
            if options.output.suffix.lower() not in {".mp4", ".avi"}:
                raise ValueError("The output must be .mp4 or .avi.")

        config_path = options.layout_path or default_layout_path(video)
        mode = "saved" if options.no_display else options.mode
        layout = None
        if config_path.exists():
            try:
                layout = load_layout(config_path)
            except ValueError:
                if mode == "saved":
                    raise
                print("The saved layout is invalid. Starting a new layout.")
        if mode == "saved":
            if layout is None:
                raise ValueError(f"Missing layout: {config_path}. Run with the editor first.")
        else:
            second = layout.reference_second if layout else 0.0
            cap = cv2.VideoCapture(str(video))
            try:
                if not cap.isOpened():
                    raise ValueError("Cannot open the video.")
                frame, second = read_reference_frame(cap, second, skip_black=mode == "auto")
            finally:
                cap.release()
            if layout is not None:
                try:
                    layout.check_frame(frame.shape[1], frame.shape[0])
                except ValueError:
                    layout = None
                if layout is not None and abs(layout.reference_second - second) > .001:
                    layout = None
            if mode == "manual":
                layout = None
            elif mode == "auto":
                proposed = propose_spaces(frame, video, second)
                if proposed is not None:
                    layout = proposed
                elif layout is None:
                    raise ValueError("Automatic detection found no spaces. Choose another video or manual marking in the menu.")
                else:
                    print("No new proposals found. Keeping the saved spaces for review.")
            print("Review each outline. S saves and starts; ESC cancels without changes.")
            layout = SpaceSelector(frame, str(video), layout, second).run()
            if layout is None:
                print("Marking cancelled. The saved layout was not changed.")
                return 0
            save_layout(layout, config_path)
            print(f"Layout saved: {config_path}")
        print(f"Parking: {len(layout.spaces)} spaces | Layout: {config_path}")
        if options.configure_only:
            return 0

        cap = cv2.VideoCapture(str(video))
        try:
            ok, first_frame = cap.read()
            if not ok:
                raise ValueError("The video contains no readable frames.")
            layout.check_frame(first_frame.shape[1], first_frame.shape[0])
        finally:
            cap.release()
        report_dir = options.report_dir or Path("outputs") / (default_layout_path(video).stem + "-analysis")
        print("Loading the top-down vehicle model...", flush=True)
        detector = VehicleDetector()
        summary = process_video(
            video, layout, detector, output=options.output, show=not options.no_display,
            detect_every=3, release_frames=9, report_dir=report_dir,
            double_parking=options.double_parking,
            double_parking_seconds=options.double_parking_seconds,
        )
        prefix = "Stopped by user" if summary.stopped else "Processing complete"
        print(f"{prefix}: {summary.frames} frames | Free: {summary.status.free}/{summary.status.total}")
        if summary.output:
            print(f"Output video: {summary.output.resolve()}")
        print(f"Chart: {report_dir.resolve()}")
        chart = report_dir / "occupancy.png"
        if not options.no_display and chart.is_file():
            try:
                from parking.desktop import show_results
                show_results(chart, summary.output, summary.frames, summary.stopped)
            except Exception as error:
                print(f"The chart was saved, but the results window could not open: {error}", file=sys.stderr)
        return 0
    except KeyboardInterrupt:
        print("\nProcessing interrupted.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, cv2.error, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        try:
            from parking.desktop import choose_start_options
            options = choose_start_options()
        except Exception as error:
            print(f"Cannot open the menu: {error}. Use --video path/to/video.mp4.", file=sys.stderr)
            return 1
        return 0 if options is None else run(options)
    arguments = parser()
    args = arguments.parse_args(argv)
    if args.no_display and (not args.video or not args.output):
        arguments.error("--no-display requires --video and --output.")
    if args.no_display and args.configure:
        arguments.error("--configure cannot be combined with --no-display.")
    return run(RunOptions(video=args.video, output=args.output,
                          mode="review" if args.configure else "auto", no_display=args.no_display))
