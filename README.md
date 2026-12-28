# Fit Core AI

FastAPI routine engine for Fit Core.

## Requirements

- Python 3.11+
- pip
- A server-side OpenAI API key for generation. Offline fallbacks require no key.

## Environment

Use the tracked templates and [deployment notes](docs/openai-runtime.md).
Set APP_ENV=production, LLM_PROVIDER=openai, DATABASE_URL and AI_CORS_ALLOWED_ORIGINS externally.
Inject OPENAI_API_KEY via the runtime secret store. Keep credentials out of logs and images.
Production always routes to OpenAI. It never probes or starts a local model.
The default supplement KB ships under data/documents.

## Install

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements/dev.txt
```

macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements/dev.txt
```

`requirements.txt` installs runtime dependencies. `requirements/dev.txt` adds test/evaluation tooling.

## Build / Verification

Python services do not have a compile build step. Use tests as the build gate:

```bash
pytest
```

Optional smoke run:

```bash
python scripts/smoke_routine.py
```

## Run Locally

With the virtual environment activated:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Or:

```bash
python main.py
```

Default URL:

```text
http://localhost:8000
```

FastAPI docs:

```text
http://localhost:8000/docs
```

## Local Ollama Setup

For explicit development experiments only, install requirements/dev.txt and start Ollama separately.

```bash
ollama pull gemma4:latest
ollama serve
```

Then start the AI server with:

```bash
LLM_PROVIDER=local LOCAL_LLM_MODEL=gemma4:latest uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

PowerShell equivalent:

```powershell
$env:LLM_PROVIDER="local"
$env:LOCAL_LLM_MODEL="gemma4:latest"
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

## Project Notes

- API entry point: `main.py`
- Routine pipeline: `engines/routine_pipeline.py`
- LLM routing: `engines/llm_router.py`
- Public request/response schemas: `engines/schemas.py`
- Exercise tier source data: `scripts/exercise_tier.xlsx` and generated CSV/data exports
- Tests: `tests/`

## Common Issues

- If imports fail, confirm the virtual environment is activated and dependencies were installed from both `requirements.txt` and `requirements/dev.txt`.
- Check the health endpoint and application error categories without printing secrets.
- If local LLM calls fail, confirm Ollama is running and `LOCAL_LLM_MODEL` is installed.
- Whisper is optional. The slim image supports supplement chat using the curated JSON files.
