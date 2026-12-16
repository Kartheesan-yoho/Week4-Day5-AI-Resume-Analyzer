# AI Resume Analyzer

FastAPI service that extracts structured candidate profiles from `.pdf` and `.txt` resumes and scores role fit against a job description using Google Gemini (`gemini-3.5-flash-lite`) with Pydantic schema enforcement, retry/timeout resilience, token/cost telemetry, automated pytest coverage, and golden-set evaluation.

---

## Purpose

Recruiters and engineering leads spend significant time doing initial pass screening across unstructured resumes. This project automates first-pass resume parsing and job-description matching into a consistent, auditable JSON payload (`score`, `matched_skills`, `missing_skills`, `reasoning`, `resume_details`, `keyword_match_score`, `token_usage`, `estimated_cost_usd`) while surfacing explicit guardrails, limits, and evaluation metrics.

---

## Architecture

```mermaid
flowchart LR
    Client["Client (curl / Swagger / Batch)"] --> MW["Request-ID Middleware (task2.py)"]
    MW --> Val["Input & Token Validator (.pdf/.txt, <=2MB, <=4000 tokens)"]
    Val -->|Valid| Retry["Retry & Timeout Wrapper (asyncio.wait_for + backoff)"]
    Val -->|Invalid| Err4xx["400 / 413 / 415 HTTPException"]
    Retry --> Prompt["Prompt Builder (resume_details.py)"]
    Prompt --> Gemini["Gemini Structured Output (CombinedAnalysis JSON)"]
    Gemini --> Post["Pydantic Validation + Keyword Score + Cost"]
    Post --> Resp["200 AnalyzeResponse + X-Request-ID"]
    Retry -->|Timeout / 429 / Bad JSON| Err5xx["502 / 503 HTTPException"]
```

### Key Files
- `task2.py`: Production FastAPI app (`/health`, `/analyze`, `/analyze-batch`), request-ID logging middleware, token limit enforcement (`tiktoken`), retry/timeout error mapping (`502`/`503`), and concurrency-bounded batch endpoint (`asyncio.Semaphore`).
- `task1.py`: Initial Part 3 FastAPI app without retry/timeout/batch middleware (kept for backwards compatibility).
- `resume_details.py`: Shared Pydantic schemas (`ResumeData`, `CombinedAnalysis`, `AnalyzeResponse`), PDF/TXT extraction (`pypdf`), preset job descriptions (`Python Developer`, `Data Analyst`), Gemini client wrapper, and cost calculation.
- `tests/`: Pytest suite using `fastapi.testclient.TestClient` and mocked Gemini clients (`conftest.py`, `test_api.py`, `test_unit.py`).
- `eval/`: 8-resume golden set (`golden_set.json`), evaluation runner (`evaluate.py`), baseline vs. improved result snapshots (`results_baseline.json`, `results_improved.json`), and comparison script (`compare_runs.py`).
- `DEMO_AND_QA.md`: 5-minute live demo script and prepared answers for *"Can it be wrong?"* and *"How do you stop bias?"*.

---

## Setup

### 1. Prerequisites
- Python 3.11+ (tested on Python 3.13)
- A Google Gemini API key

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables (`.env.example`)
Copy `.env.example` to `.env` and fill in your `GEMINI_API_KEY`:
```bash
cp .env.example .env
```

Reference `.env.example`:
```dotenv
# Gemini API Configuration
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite

# Request & Token Limits
MAX_FILE_SIZE_BYTES=2097152
MAX_RESUME_TOKENS=4000

# Retry, Timeout & Batch Concurrency
LLM_TIMEOUT_SECONDS=15
LLM_MAX_RETRIES=3
RETRY_BASE_SECONDS=1.0
MAX_BATCH_CONCURRENCY=3

# Local Failure Simulation (keep false in production)
ENABLE_FAILURE_SIMULATION=false
```

---

## Run Steps

### Start the API Server
```bash
uvicorn task2:app --host 127.0.0.1 --port 8000 --reload
```
Interactive Swagger UI is available at `http://127.0.0.1:8000/docs`.

### Run Pytest Suite & Coverage
All API tests mock the Gemini client using `TestClient` and run offline in ~1 second:
```bash
pytest -v --cov=resume_details --cov=task2 --cov=task1 --cov-report=term-missing
```
Latest verified run: **20 passed**, **89% total coverage** (`resume_details.py`: 93%, `task2.py`: 91%, `task1.py`: 67%).

### Run Golden-Set Evaluation (Requires `GEMINI_API_KEY`)
```bash
python eval/evaluate.py --tag improved
python eval/compare_runs.py
```

---

## Example `curl` Commands

### Health Check
```bash
curl -s http://127.0.0.1:8000/health
```

### Analyze Uploaded Resume (`.pdf` or `.txt`)
```bash
curl -s -X POST http://127.0.0.1:8000/analyze \
  -F "file=@resumes/resume_05.txt" \
  -F "job_title=Python Developer"
```

### Analyze Plain-Text Resume with Custom Job Description
```bash
curl -s -X POST http://127.0.0.1:8000/analyze \
  -F "resume_text=Karthik S | Senior Python Developer (5 yrs) | Skills: Python, Django, Flask, REST API, PostgreSQL, Docker, Git" \
  -F "job_description=Looking for a Python Developer with Python, Django, Flask, REST API, SQL, and Git."
```

### Analyze Multiple Resumes in Batch
```bash
curl -s -X POST http://127.0.0.1:8000/analyze-batch \
  -F "files=@resumes/resume_01.pdf" \
  -F "files=@resumes/resume_05.txt" \
  -F "job_title=Python Developer" \
  -F "concurrency_limit=2"
```

### Failure Case Example (Unsupported `.docx` File -> `415`)
```bash
curl -i -X POST http://127.0.0.1:8000/analyze \
  -F "file=@test_inputs/bad.docx" \
  -F "job_title=Python Developer"
```

---

## Evaluation & Prompt Improvement Summary

Evaluated across an 8-resume golden set (`eval/golden_set.json`, `resumes/resume_01.pdf`–`resume_08.txt`) with 2 live runs per resume on `gemini-3.5-flash-lite`:

| Metric | Baseline (v1) | Improved (v2) | Delta |
| --- | ---: | ---: | ---: |
| Skill Precision (micro) | 1.0000 | 1.0000 | 0.0000 |
| Skill Recall (micro) | 0.8644 | 0.9492 | +0.0848 |
| Skill F1 (micro) | 0.9273 | 0.9739 | +0.0466 |
| Skill Precision (macro) | 1.0000 | 1.0000 | 0.0000 |
| Skill Recall (macro) | 0.8746 | 0.9531 | +0.0785 |
| Metadata Field Accuracy | 0.9583 | 1.0000 | +0.0417 |
| Avg Score Diff (2 runs) | 4.3750 | 2.6250 | -1.7500 |

### What Changed & Why
- **Diagnosed Weaknesses in v1:**
  1. The baseline prompt missed concrete skills written outside the `SKILLS` header (e.g., `MySQL` in `PROJECTS` and `REST API` in `EXPERIENCE` on `resume_01.pdf`, `Data Preprocessing` on `resume_03.pdf`, `Requirement Gathering` on `resume_06.txt`).
  2. It guessed `years_of_experience=1` on `resume_06.txt` even though duration was unstated.
  3. Without an explicit rubric or chain-of-thought ordering, 2-run score differences reached up to 20 points (`resume_03.pdf`).
- **Fixes in v2 (`resume_details.py`):**
  1. Instructed the model to scan all sections (`SKILLS`, `PROFESSIONAL SUMMARY`, `EXPERIENCE`, `PROJECTS`) while strictly prohibiting job-description leakage into `skills`.
  2. Required explicit numeric duration for `years_of_experience` (default `0`, no date guessing).
  3. Passed `required_skills` into the prompt with a fixed `70 + 20 + 10` rubric and ordered `reasoning` before `score` in `CombinedAnalysis` so arithmetic is computed before emitting the score.

---

## Limitations & Fairness Note

### Technical Limitations
- **No OCR for Scanned PDFs:** `pypdf` extracts selectable text only; image-only PDFs (e.g., `resumes/scanned.pdf`) are rejected with HTTP `400`.
- **Non-Zero LLM Variance:** Even at `temperature=0`, LLM scores can vary slightly across runs (reduced from 4.38 to 2.63 average points difference, not zero). Always inspect `matched_skills`, `missing_skills`, `reasoning`, and the deterministic `keyword_match_score` alongside `score`.
- **Token & Size Caps:** Files over `2 MB` or `4,000` estimated tokens return `413 Content Too Large`.
- **Word Documents Unsupported:** Only `.pdf` and `.txt` files are accepted (`.docx` returns `415`).

### Fairness & Responsible Use
- **Decision-Support Only:** This tool is **not** an automated hire/reject engine. Final screening decisions must be made by qualified human reviewers.
- **Bias Risks:** Large language models inherit societal and linguistic biases from pretraining data (e.g., name associations, school prestige, formatting style, or phrasing differences).
- **Current Mitigations:**
  - The schema omits protected/demographic fields (gender, age, ethnicity, photo).
  - The prompt explicitly instructs scoring solely on job-relevant skills, experience, and education while ignoring names, locations, and university prestige.
  - A deterministic `keyword_match_score` provides an objective cross-check against the LLM's score.
- **Recommended Production Hardening:** Redact PII (names, emails, addresses, institution names) prior to LLM inference and run periodic paired/counterfactual fairness audits across demographic proxies.

See [DEMO_AND_QA.md](DEMO_AND_QA.md) for the 5-minute demo script and trainer Q&A notes.
