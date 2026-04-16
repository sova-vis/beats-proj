# Runtime Requirements

## 1) Core Software

- Python `3.13.x` is the current project environment (`.venv` is `3.13.2`).
- Node.js version compatible with Vite 7: `^20.19.0` or `>=22.12.0`.
- `ffmpeg` and `ffprobe` installed and available on `PATH`.

## 2) Python Dependencies

Install from `requirements.txt`:

- `numpy>=2.3,<3`
- `scipy>=1.16,<2`
- `librosa>=0.11,<0.12`
- `opencv-python>=4.13,<5`
- `mediapipe>=0.10.32,<0.11`
- `fastapi>=0.116,<1`
- `uvicorn>=0.35,<1`
- `python-multipart>=0.0.20,<1`

## 3) Frontend Dependencies

`frontend/package.json` includes:

- Runtime: `react`, `react-dom`, `@tanstack/react-query`, `recharts`
- Dev/build: `vite@7`, `@vitejs/plugin-react`, `tailwindcss`, `postcss`, `autoprefixer`

## 4) Required Project Assets

- MediaPipe pose model file: `models/pose_landmarker.task`
- Input media file with supported extension.
- Video extensions: `.avi .m4v .mkv .mov .mp4 .mpeg .mpg .webm`
- Audio extensions (for beat-only/CLI workflows): `.aac .flac .m4a .mp3 .ogg .opus .wav .wma`

## 5) Runtime Ports And Connectivity

- Backend API expected on `http://localhost:8000` (recommended).
- Frontend dev server default: `http://localhost:5173`.
- Configure frontend API target with `VITE_API_BASE_URL=http://localhost:8000`.
- CORS defaults allow localhost/127.0.0.1 origins.

## 6) Filesystem And Storage

- CLI outputs default to `output/`.
- API job data stored under `server_data/jobs/<job_id>/`.
- The process needs read/write permission to project output folders, upload locations, and generated media paths.

## 7) Operational Expectations

- Processing is CPU-heavy (video decode, pose inference, rendering).
- API worker currently runs a single concurrent job by default (`max_concurrent_jobs=1`).
- Large/long videos require significant disk and processing time.
