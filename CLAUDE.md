# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

- **Run app**: `python launcher.py` (Desktop GUI version using `pywebview`).
- **Run server (Dev)**: `uvicorn app.main:app --reload` (FastAPI backend only).
- **Setup (Windows)**: `lancer_app.bat` (Creates `.venv` and installs dependencies).
- **Install dependencies**: `pip install -r requirements.txt`.

## Architecture & Structure

This is a Windows-portable video tracking application using YOLO for object detection and homography for real-world coordinate mapping.

### Core Components
- **`launcher.py`**: GUI entry point. Starts the FastAPI server in a background thread and opens a `pywebview` window.
- **`app/main.py`**: FastAPI backend. Manages video uploads, analysis jobs, calibration settings, and serves the static frontend.
- **`app/video_processor.py`**: Computer vision engine.
    - Uses **Ultralytics YOLO** (v8 or v11 models) for tracking.
    - Loads **`app/calibration.json`** to perform homography (mapping pixels to meters).
    - Generates **"Spaghetti Maps"** (trajectory diagrams) and CSV/JSON metrics.
- **`app/jobs_store.py`**: Simple in-memory storage for tracking the status and results of processing jobs.
- **`app/static/index.html`**: SPA frontend using vanilla JS/HTML, communicating with the FastAPI REST API.

### Data Flow
1.  **Upload**: User selects a video (via `pywebview` native dialog) and uploads it to `/upload` or `/analyze-local`.
2.  **Process**: `main.py` starts a background task (`run_job`) that calls `process_video`.
3.  **Metrics**: YOLO detects and tracks people. Points are transformed into real-world coordinates (meters) using a homography matrix from `calibration.json`.
4.  **Results**: CSV and PNG (Spaghetti Map) results are saved to `app/static/results/`.
5.  **UI**: The frontend polls for job status via `/jobs/{job_id}` and displays results when done.

### Key Dependencies
- **FastAPI/Uvicorn**: Web framework and server.
- **Ultralytics (YOLO)**: AI model for person tracking.
- **OpenCV (`cv2`)**: Video reading and image processing.
- **pywebview**: Native desktop wrapper for the web UI.
- **Matplotlib**: Generation of trajectory maps.

## Development Commands

### Setup & Run
- Create a virtual environment (once): `python -m venv .venv`
- Activate the environment:
  - Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
  - Windows CMD: `.venv\\Scripts\\activate`
  - Unix/macOS: `source .venv/bin/activate`
- Install dependencies: `pip install -r requirements.txt`
- Start the full application (GUI): `python launcher.py`
- Run the FastAPI server only (dev mode): `uvicorn app.main:app --reload`

### Linting & Formatting
- Install linting tools (optional): `pip install black flake8`
- Format code: `black .`
- Run lint checks: `flake8 .`

### Testing
- Install testing tools (optional): `pip install pytest`
- Run all tests: `pytest`
- Run a single test: `pytest path/to/test_file.py::test_name`

*Add the optional dev tools to your `requirements.txt` or a separate `dev-requirements.txt` as needed.*
