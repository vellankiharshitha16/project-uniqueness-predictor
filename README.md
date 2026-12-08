# Project Uniqueness Predictor

Project Uniqueness Predictor is a hybrid AI-powered project similarity and research discovery application that evaluates thematic overlap across academic and engineering domains by combining local NLP/TF-IDF matching, Sentence Transformer semantic embeddings, and external scholarly search.

## Why I Built This Project

Students and researchers often begin proposals without knowing whether closely related projects or published studies already exist across literature and past repositories. I built this system to provide a fast, transparent pre-screening tool that surfaces local reference matches, conceptual similarities, and scholarly publications before a proposal is finalized.

## Key Features

- **All-Domain Submission**: Accepts project titles and abstracts across any technical or academic domain (AI/ML, IoT, Healthcare, Agriculture, Cybersecurity, Robotics, Environmental Engineering, Education, Blockchain, and more).
- **Local TF-IDF Similarity**: Computes separate title and abstract TF-IDF cosine similarities against the SQLite reference dataset and highlights shared vocabulary.
- **Semantic Embeddings (`all-MiniLM-L6-v2`)**: Uses a pretrained Sentence Transformer model to detect meaning-based similarity beyond exact keyword overlap, with SQLite embedding caching and lazy initialization.
- **External Scholarly Discovery**: Queries **OpenAlex**, **Crossref**, and **arXiv** concurrently via official APIs, normalizes and deduplicates results by DOI/ID/title, and preserves original publication URLs.
- **Unified Hybrid Ranking**: Combines active local and external signals into a documented heuristic score while keeping keyword similarity, semantic similarity, external relevance, and supervised classification clearly separated.
- **Optional Supervised Classification**: Trains Logistic Regression or Calibrated Linear SVM strictly when valid `overlap_label` data is provided, reporting honest untrained status otherwise.
- **Day & Night Research Console**: Features Warm Porcelain (Day) and Midnight Graphite (Night) themes with `localStorage` persistence, responsive layout, analysis history, CSV dataset management, and Markdown/CSV exports.

## Technology Stack

- **Python, FastAPI & Pydantic**: Serves the modular REST API, input validation, centralized error handling, and Swagger documentation.
- **Uvicorn**: Runs the ASGI backend server and serves the frontend console.
- **Scikit-learn, Pandas & NumPy**: Powers TF-IDF feature extraction, cosine similarity, CSV validation, and optional supervised classification.
- **Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`)**: Generates domain-neutral dense semantic embeddings for conceptual similarity matching.
- **HTTPX**: Executes asynchronous, timeout-bounded concurrent requests to OpenAlex, Crossref, and arXiv.
- **SQLite**: Persists reference datasets, cached embeddings, deduplicated external publications, query caches, and analysis history.
- **HTML5, CSS3 & Vanilla JavaScript (Fetch API)**: Renders the dual-theme interface and theme-aware SVG charts without frontend frameworks.
- **Pytest & FastAPI TestClient**: Validates NLP preprocessing, mocked external API error handling, deduplication, hybrid ranking, database persistence, and graceful degradation.

## How Hybrid Analysis Works

1. **Local TF-IDF Analysis**: Preprocesses titles and abstracts (preserving technical symbols such as `C++`, `C#`, `.NET`, `TF-IDF`, and hyphenated terms) and ranks local dataset matches.
2. **Semantic Similarity**: Lazily loads `sentence-transformers/all-MiniLM-L6-v2`, caches reference embeddings in SQLite keyed by content hash, and computes cosine similarity against both local projects and discovered publications.
3. **External Scholarly Discovery**: Builds a domain-neutral query from the submission and queries OpenAlex, Crossref, and arXiv in parallel with caching, rate-limit handling, and DOI/title deduplication.
4. **Hybrid Ranking & Graceful Degradation**: Normalizes weights across whichever sources are active and computes `Uniqueness Indicator = 100 - Overall Heuristic Ranking`. If external APIs time out or the semantic model cannot load, local TF-IDF analysis continues functioning.

## External Research Sources

- **OpenAlex API (`https://api.openalex.org/works`)**: Retrieves scholarly works, authors, publication years, DOIs, and reconstructs abstracts from `abstract_inverted_index`.
- **Crossref REST API (`https://api.crossref.org/works`)**: Retrieves DOI-registered metadata, publication dates, authors, and cleaned abstracts.
- **arXiv API (`https://export.arxiv.org/api/query`)**: Retrieves open-access preprints across all arXiv subject categories via Atom 1.0 XML.

## How to Run

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
```

Activate the environment:

- Windows (PowerShell):
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- macOS / Linux:
  ```bash
  source .venv/bin/activate
  ```

Install packages:

```bash
pip install -r backend/requirements.txt
```

### 2. Configure environment variables (optional)

Copy `.env.example` to `.env` to customize semantic model settings, external API timeouts, `OPENALEX_API_KEY`, `RESEARCH_CONTACT_EMAIL`, or hybrid ranking weights.

### 3. Start the application

```bash
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000/` for the console or `http://127.0.0.1:8000/docs` for Swagger API docs.

### 4. Run tests

From the project root:

```bash
pytest backend/tests -v
```

## Limitations

- **Partial Coverage**: Results reflect only the stored SQLite corpus and sampled responses from OpenAlex, Crossref, and arXiv; they do not cover every university project, patent, or publication globally.
- **Heuristic Originality Indicator**: A high uniqueness indicator is not proof of originality, and a high similarity score is not proof of plagiarism.
- **First-Time Model Download**: Using `sentence-transformers/all-MiniLM-L6-v2` for the first time requires downloading the pretrained weights from Hugging Face; if offline, the system falls back to TF-IDF and external keyword matching.
- **Supervised Classifier Dependency**: Category classification stays inactive until valid labeled training data (`overlap_label`) is uploaded and trained.
