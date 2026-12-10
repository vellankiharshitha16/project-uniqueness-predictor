# Project Uniqueness Predictor

Project Uniqueness Predictor is a full-stack hybrid AI similarity and research discovery application that evaluates the thematic originality of academic and technical project ideas across any domain using local TF-IDF matching, Sentence Transformer semantic embeddings, external scholarly APIs, and Google Gemini evaluation.

## Problem Statement

Students and researchers frequently commit to project proposals without knowing how closely their idea overlaps with existing academic projects or published literature. Manual searching across repositories and paper indexes is fragmented and time-consuming. This application unifies local corpus screening, semantic comparison, external research discovery, and structured qualitative review into a single workflow.

## Key Features

- **All-Domain Analysis**: Accepts project titles and abstracts from any academic or engineering discipline without requiring labeled training datasets or supervised classifier training.
- **Local TF-IDF Similarity**: Evaluates title and abstract n-gram overlap against the stored SQLite reference dataset with shared-term explanations.
- **Semantic Similarity (`all-MiniLM-L6-v2`)**: Detects conceptual similarity beyond exact wording using pretrained Sentence Transformer embeddings cached in SQLite.
- **External Research Discovery**: Searches **OpenAlex**, **Crossref**, and **arXiv** concurrently, normalizes and deduplicates records by DOI/ID/title, and displays clickable source links.
- **Google Gemini 13-Section Report**: Synthesizes measured similarity scores and retrieved scholarly evidence via `google-genai` into a structured 13-section qualitative report without fabricating citations.
- **Independent Dataset Management**: Supports CSV upload/validation, duplicate detection, adding, editing, deleting, and exporting reference records.
- **Dual-Theme Research Console**: Includes Midnight Graphite (Night) and Warm Porcelain (Day) themes with `localStorage` persistence, live provider telemetry, analysis history, and Markdown/CSV exports.

## System Architecture

1. **Frontend Console (`frontend/`)**: HTML5, CSS3, and Vanilla JavaScript SPA communicating with FastAPI via Fetch API and rendering theme-aware SVG charts.
2. **Backend API (`backend/app/api/routes.py`)**: Modular FastAPI router exposing analysis, research search, Gemini status, history, and dataset endpoints.
3. **Hybrid NLP & ML Pipeline (`backend/app/ml/`)**: Preprocessing, dual-field TF-IDF similarity, Sentence Transformer semantic engine, and normalized hybrid ranking.
4. **Research Providers (`backend/app/research/`)**: Async `httpx` clients for OpenAlex, Crossref, and arXiv with DOI/title deduplication and SQLite query caching.
5. **Gemini Service (`backend/app/services/gemini_service.py`)**: Official `google-genai` integration enforcing Pydantic-validated 13-section structured output.
6. **Persistence (`backend/app/database/`)**: SQLite database storing reference projects, cached embeddings, deduplicated publications, query caches, and analysis history.

## Technologies and Roles

- **Python, FastAPI & Pydantic**: REST API routing, schema validation, centralized error handling, and Swagger documentation.
- **Uvicorn**: ASGI server serving backend routes and frontend static assets.
- **Scikit-learn, Pandas & NumPy**: TF-IDF vectorization, cosine similarity, CSV validation, and hybrid score normalization.
- **Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`)**: Pretrained dense semantic embeddings.
- **Google GenAI SDK (`google-genai`)**: Structured 13-section qualitative research evaluation powered by Gemini.
- **HTTPX**: Asynchronous concurrent requests to OpenAlex, Crossref, and arXiv.
- **SQLite**: Local persistent storage for reference datasets, caches, and historical reports.
- **Pytest & FastAPI TestClient**: Automated unit and integration tests with mocked external APIs and Gemini responses.

## Analysis Workflow (12 Steps)

1. User submits project title and abstract.
2. Backend validates input bounds and structure.
3. NLP preprocessing normalizes text while preserving technical terms (`C++`, `C#`, `.NET`, `TF-IDF`, hyphenated tokens).
4. Local TF-IDF cosine similarity runs against the SQLite reference dataset.
5. Sentence Transformer semantic similarity compares dense embeddings (with SQLite caching and timeout fallback).
6. OpenAlex, Crossref, and arXiv are queried concurrently for related publications.
7. Strongest local, semantic, and external evidence is deduplicated and ranked.
8. Project context and retrieved evidence are sent to Google Gemini.
9. Gemini generates an evidence-based 13-section evaluation.
10. Backend validates the structured Gemini JSON output against Pydantic schemas.
11. The complete report is saved to SQLite `analysis_history`.
12. Measured scores, retrieved records, methodology statuses, and Gemini's qualitative report are returned to the frontend.

## Local Installation & Environment Setup

```bash
python -m venv .venv
```

Activate the virtual environment:
- Windows (PowerShell): `.\.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

Install dependencies:

```bash
pip install -r backend/requirements.txt
```

Create `.env` from `.env.example` and configure your Gemini key:

```ini
APP_ENV=development
GEMINI_API_KEY=your_google_gemini_api_key
GEMINI_MODEL=gemini-3.8-flash
GEMINI_FALLBACK_MODELS=gemini-3.5-flash,gemini-3.5-flash-lite
```

### Gemini reliability

- **Model fallback:** if `GEMINI_MODEL` is overloaded (503), rate limited (429), returns a server error, times out, is not found, or returns invalid JSON, the next model in `GEMINI_FALLBACK_MODELS` is tried. The report records the model that produced it and every model attempted.
- **Retries:** overload, rate-limit and server errors are retried `GEMINI_MAX_RETRIES_PER_MODEL` times per model with jittered exponential backoff (`GEMINI_RETRY_BASE_DELAY_SEC` to `GEMINI_RETRY_MAX_DELAY_SEC`). An invalid API key stops immediately.
- **Time limits:** `GEMINI_TIMEOUT_SEC` per attempt (enforced by the SDK HTTP client) and `GEMINI_TOTAL_TIMEOUT_SEC` for the whole report.
- **Cooldown:** an overloaded model is tried last for `GEMINI_MODEL_COOLDOWN_SEC` seconds so later requests do not wait on it.
- **Honest status:** `GET /api/gemini/status` reports the outcome of the last real generation and makes no API call. `?verify=true` (the dashboard "Verify Connections" button) runs a tiny live generation through the fallback chain.

Never commit `.env` or real API keys to Git.

## Running Frontend and Backend

```bash
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Web Console: `http://127.0.0.1:8000/`
- Swagger API Docs: `http://127.0.0.1:8000/docs`

## Testing

Run unit and integration tests from the project root:

```bash
pytest backend/tests -v
```

Automated tests mock Gemini and external research APIs so they run offline without consuming API quota.

## Render Deployment

The backend is structured to deploy directly on Render (`https://project-uniqueness-predictor.onrender.com`):

- **Build Command:** `pip install -r backend/requirements.txt`
- **Start Command:** `cd backend && uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- **Required Render Environment Variables:**
  - `APP_ENV=production`
  - `GEMINI_API_KEY=<your-gemini-api-key>`
  - `GEMINI_MODEL=gemini-3.8-flash`
  - `GEMINI_FALLBACK_MODELS=gemini-3.5-flash,gemini-3.5-flash-lite`
  - `SEMANTIC_ENABLED=true` (set to `false` if running on a 512 MB free instance where PyTorch memory is constrained)
  - `SEMANTIC_LOAD_TIMEOUT_SEC=15.0`
  - `EXTERNAL_RESEARCH_ENABLED=true`
  - `CORS_ORIGINS=https://project-uniqueness-predictor.onrender.com`
- **SQLite Persistence Note on Render:** Render's default container filesystem is ephemeral across redeploys and restarts. To persist SQLite data (`backend/storage/uniqueness_predictor.db`) across deployments on Render, attach a Render Persistent Disk and point `DATABASE_PATH` to a path on that mounted disk (e.g., `/var/data/uniqueness_predictor.db`).

## Limitations

- **Partial Coverage:** Comparisons reflect only the stored local reference dataset and sampled results from OpenAlex, Crossref, and arXiv—not all university projects, patents, or paywalled literature.
- **Not Proof of Originality or Plagiarism:** Neither similarity percentages nor Gemini evaluations legally or scientifically prove originality or plagiarism.
- **External Dependency & Memory Limits:** First-time loading of `all-MiniLM-L6-v2` downloads ~90 MB and requires sufficient RAM; if unavailable or timed out, local TF-IDF analysis continues functioning.
- **Gemini Availability:** Qualitative 13-section reports require a valid `GEMINI_API_KEY` and active API quota; when unavailable, quantitative analysis still completes cleanly.
