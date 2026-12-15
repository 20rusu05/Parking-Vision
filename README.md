# Parking Vision

Parking Vision is a Python computer vision application for analyzing parking lots in aerial (top-down) videos. It combines YOLO-based vehicle detection with parking space outlines to determine which spaces are free or occupied throughout a recording. The processed video displays parking occupancy, helping users follow changes in availability over time.

The application supports automatic parking space proposals as well as manual marking. Before processing begins, users can review and adjust the outlines in an interactive editor, then save the layout for future runs. It can also flag possible parking across two spaces after a vehicle remains stationary for a configurable amount of time.

A graphical menu provides access to video selection, parking layout options, and output settings, while command-line options support direct processing and running without display windows. After processing, the application generates an occupancy chart and can save an annotated video for later review. The project uses OpenCV for video processing, PyTorch and Ultralytics for model inference, and Matplotlib for chart generation. The YOLO models used are YOLO26m for parking spots detection and YOLO11n-OBB for vehicle detection.


## Requirements

- Python 3.11–3.13
- [uv](https://docs.astral.sh/uv/) for dependency management
- A desktop environment with Tkinter for the menu and OpenCV windows
- Model files in `models/`: `yolo11n-obb.pt` for vehicle detection and `parking-lot-yolo26m.pt` for automatic parking space detection

The default configuration runs inference on the CPU.

## Installation

Open a terminal in the project directory and install the dependencies:

```powershell
uv sync
```

## Running the project

Start the graphical menu:

```powershell
uv run python main.py
```

Choose a video, select how to define the parking spaces, and start processing. Review the parking outlines in the editor and press **S** to save and continue, or **Esc** to cancel. The menu also lets you save the processed video and adjust the confirmation time for possible parking violations.

To process a video directly from the terminal:

```powershell
uv run python main.py --video video1.mp4 --output outputs/result.mp4
```

To review or edit the saved parking layout before processing:

```powershell
uv run python main.py --video video1.mp4 --configure
```

To process without opening windows, first save a layout for the same video using the editor, then run:

```powershell
uv run python main.py --video video1.mp4 --output outputs/result.mp4 --no-display
```

Run all commands from the project directory so that the models and configuration files can be found. During video playback, press **Space** to pause or resume and **Q** or **Esc** to stop.

## Results

- Parking layouts are saved as JSON files in `configs/`. Their filenames depend on the video's absolute path, so moving a video requires saving a layout again.
- An occupancy chart is saved as `outputs/<video>-<path-hash>-analysis/occupancy.png`.
- The annotated video is saved to the path specified with `--output` or selected in the menu.
