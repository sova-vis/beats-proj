# Punch-Beat Project

End-to-end punch/beat analysis pipeline with:
- Python backend + CLI processing pipeline
- FastAPI job API
- React/Vite frontend for uploads, status, and diagnostics

## Project Structure

- `server/` FastAPI app, models, job store, and runner
- `frontend/` React + Vite UI
- `models/` local ML assets (includes `pose_landmarker.task`)
- `docs/` usage and runtime docs
- Root Python files (`main.py`, `punch_logic.py`, etc.) core processing pipeline modules

## Quick Start

1. Create and activate virtual environment:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
2. Start backend API:
```powershell
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```
3. Start frontend:
```powershell
cd frontend
npm install
$env:VITE_API_BASE_URL="http://localhost:8000"
npm run dev
```

## Additional Docs

- Usage guide: `docs/how-to-use.md`
- Runtime requirements: `docs/runtime-requirements.md`
