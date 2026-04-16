# How To Use This Project

## 1) Quick Start (Backend + Frontend)

From repo root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start backend API (terminal 1):

```powershell
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

Start frontend (terminal 2):

```powershell
cd frontend
npm install
$env:VITE_API_BASE_URL="http://localhost:8000"
npm run dev
```

Open the Vite URL (usually `http://localhost:5173`), upload a video, and submit a job.

## 2) Web UI Workflow

1. Upload one video file (`.avi`, `.m4v`, `.mkv`, `.mov`, `.mp4`, `.mpeg`, `.mpg`, `.webm`).
2. Optionally add comparison windows in seconds using start/end fields.
3. Optionally override scoring thresholds (`perfect_window_seconds`, default `0.25`; `good_window_seconds`, default `0.50`, must be `>= perfect`).
4. Submit job and monitor stage progression.
5. Review final score, diagnostics, and play/download final artifacts.

## 3) API Usage (Without Frontend)

Create a job:

```bash
curl -X POST "http://localhost:8000/api/jobs/punch-beat" \
  -F "media_file=@C:/path/to/video.mp4" \
  -F "window=5-25" \
  -F "window=40-60" \
  -F "perfect_window_seconds=0.25" \
  -F "good_window_seconds=0.50"
```

Check status:

```bash
curl "http://localhost:8000/api/jobs/<job_id>"
```

List artifacts:

```bash
curl "http://localhost:8000/api/jobs/<job_id>/artifacts"
```

Download artifact:

```bash
curl -L "http://localhost:8000/api/jobs/<job_id>/artifacts/final_video_mp4" -o result.mp4
```

## 4) CLI Usage

General help:

```powershell
python main.py --help
```

Run full punch-beat pipeline:

```powershell
python main.py "C:\path\video.mp4" --task punch-beat --window 5-25 --window 40-60
```

Beat-only:

```powershell
python main.py "C:\path\video.mp4" --task beat
```

Pose-only:

```powershell
python main.py "C:\path\video.mp4" --task pose
```

Annotation-only (requires prior beat + pose outputs):

```powershell
python main.py "C:\path\video.mp4" --task annotate
```

## 5) Important Behavior Notes

- Window format is `START-END` in seconds (example: `12.5-19.0`).
- If no windows are provided, scoring uses full video duration.
- Output for CLI runs goes to `output/` unless `--output-root` is set.
- API job outputs are stored per job in `server_data/jobs/<job_id>/output/`.
- Frontend includes two different defaults for backend URL in code (`8000` and `8001` paths); setting `VITE_API_BASE_URL` explicitly avoids mismatch.
