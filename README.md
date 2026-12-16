# AI Resume Analyzer

FastAPI service that extracts structured candidate profiles from `.pdf` and `.txt` resumes and scores role fit against a job description using Google Gemini (`gemini-3.5-flash-lite`) with Pydantic schema enforcement, retry/timeout resilience, token/cost telemetry, automated pytest coverage, and golden-set evaluation.

---

## Purpose

Recruiters and engineering leads spend significant time doing initial-pass screening across unstructured resumes. This project automates first-pass resume parsing and job-description matching into a consistent, auditable JSON payload containing:

- `score`
- `matched_skills`
- `missing_skills`
- `reasoning`
- `resume_details`
- `keyword_match_score`
- `token_usage`
- `estimated_cost_usd`

The application also provides explicit input guardrails, operational limits, error handling, and evaluation metrics.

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
- `task1.py`: Initial Part 3 FastAPI app without retry/timeout/batch middleware, retained for backwards compatibility.
- `resume_details.py`: Shared Pydantic schemas (`ResumeData`, `CombinedAnalysis`, `AnalyzeResponse`), PDF/TXT extraction (`pypdf`), preset job descriptions (`Python Developer`, `Data Analyst`), Gemini client wrapper, and cost calculation.
- `tests/`: Pytest suite using `fastapi.testclient.TestClient` and mocked Gemini clients (`conftest.py`, `test_api.py`, `test_unit.py`).
- `eval/`: Eight-resume golden set (`golden_set.json`), evaluation runner (`evaluate.py`), baseline and improved result snapshots (`results_baseline.json`, `results_improved.json`), and comparison script (`compare_runs.py`).
- `DEMO_AND_QA.md`: Five-minute live demo script and prepared trainer Q&A.

---

## Setup

### 1. Prerequisites

- Python 3.11+ (tested on Python 3.13).
- A Google Gemini API key.

### 2. Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder with your actual `GEMINI_API_KEY`.

**Never commit `.env` or expose your API key.** The `.gitignore` file excludes `.env` and `.env.local`.

Reference configuration from `.env.example`:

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

```powershell
python -m uvicorn task2:app --host 127.0.0.1 --port 8000 --reload
```

Interactive Swagger UI:

`http://127.0.0.1:8000/docs`

Health endpoint:

`http://127.0.0.1:8000/health`

### Run Pytest Suite & Coverage

All API tests mock the Gemini client using `TestClient`, allowing the test suite to run without live Gemini API calls.

```powershell
python -m pytest tests/ -v --cov=resume_details --cov=task2 --cov=task1 --cov-report=term-missing
```

Latest verified run:

- **20 tests passed**
- **89% total coverage**
- `resume_details.py`: 93%
- `task2.py`: 91%
- `task1.py`: 67%

### Run Golden-Set Evaluation

A valid `GEMINI_API_KEY` is required because this evaluation makes live Gemini API calls.

```powershell
python eval/evaluate.py --tag improved
python eval/compare_runs.py
```

The evaluation compares the baseline and improved prompt results using the eight-resume golden set.

---

## Example API Commands

The following examples use `curl.exe`, which is available in Windows PowerShell.

### Health Check

```powershell
curl.exe -s http://127.0.0.1:8000/health
```

### Analyze Uploaded Resume (`.pdf` or `.txt`)

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/analyze -F "file=@resumes/resume_05.txt" -F "job_title=Python Developer"
```

### Analyze Plain-Text Resume with Custom Job Description

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/analyze -F "resume_text=Karthik S | Senior Python Developer (5 yrs) | Skills: Python, Django, Flask, REST API, PostgreSQL, Docker, Git" -F "job_description=Looking for a Python Developer with Python, Django, Flask, REST API, SQL, and Git."
```

### Analyze Multiple Resumes in Batch

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/analyze-batch -F "files=@resumes/resume_01.pdf" -F "files=@resumes/resume_05.txt" -F "job_title=Python Developer" -F "concurrency_limit=2"
```

### Failure Case Example (Unsupported `.docx` File → `415`)

```powershell
curl.exe -i -X POST http://127.0.0.1:8000/analyze -F "file=@test_inputs/bad.docx" -F "job_title=Python Developer"
```

---

## Evaluation & Prompt Improvement Summary

The evaluation was performed across an eight-resume golden set (`eval/golden_set.json`, `resumes/resume_01.pdf` to `resume_08.txt`) with two live runs per resume using `gemini-3.5-flash-lite`.

| Metric | Baseline Prompt | Improved Prompt | Delta |
| --- | ---: | ---: | ---: |
| Skill Precision (micro) | 1.0000 | 1.0000 | 0.0000 |
| Skill Recall (micro) | 0.8644 | 0.9492 | +0.0848 |
| Skill F1 (micro) | 0.9273 | 0.9739 | +0.0466 |
| Skill Precision (macro) | 1.0000 | 1.0000 | 0.0000 |
| Skill Recall (macro) | 0.8746 | 0.9531 | +0.0785 |
| Metadata Field Accuracy | 0.9583 | 1.0000 | +0.0417 |
| Average Score Difference (2 runs) | 4.3750 | 2.6250 | -1.7500 |

### What Changed & Why

**Diagnosed weaknesses in the baseline prompt:**

1. The baseline prompt missed concrete skills written outside the `SKILLS` header. Examples included `MySQL` in `PROJECTS`, `REST API` in `EXPERIENCE` on `resume_01.pdf`, `Data Preprocessing` on `resume_03.pdf`, and `Requirement Gathering` on `resume_06.txt`.
2. It predicted `years_of_experience=1` for `resume_06.txt`, even though the duration was not explicitly stated.
3. Without an explicit scoring rubric and consistent output ordering, two-run score differences reached up to 20 points on `resume_03.pdf`.

**Improvements in the current prompt (`resume_details.py`):**

1. Instructed the model to scan all relevant resume sections (`SKILLS`, `PROFESSIONAL SUMMARY`, `EXPERIENCE`, and `PROJECTS`) while prohibiting job-description information from being incorrectly copied into the extracted resume skills.
2. Required an explicitly stated numeric duration for `years_of_experience`, using `0` when the duration is not stated rather than estimating from dates.
3. Added `required_skills` to the prompt, introduced a fixed `70 + 20 + 10` scoring rubric, and organized the structured output so the reasoning field precedes the score field.

**Evaluation outcome:**

- Micro skill recall increased from `0.8644` to `0.9492`.
- Micro skill F1 increased from `0.9273` to `0.9739`.
- Metadata field accuracy increased from `0.9583` to `1.0000`.
- Average two-run score difference decreased from `4.3750` to `2.6250`.

The improved prompt maintained perfect measured micro precision on this golden set while recovering more expected skills. These results apply to the tested eight resumes and should not be interpreted as a guarantee of real-world performance.

---

## Limitations & Fairness Note

### Technical Limitations

- **No OCR for Scanned PDFs:** `pypdf` extracts selectable text only. Image-only PDFs, such as `resumes/scanned.pdf`, are rejected with HTTP `400`.
- **Non-Zero LLM Variance:** Even at `temperature=0`, LLM scores can vary slightly across runs. The average two-run score difference decreased from `4.3750` to `2.6250`, but did not reach zero. Inspect `matched_skills`, `missing_skills`, `reasoning`, and the deterministic `keyword_match_score` alongside `score`.
- **Token & Size Caps:** Files larger than `2 MB` or exceeding `4,000` estimated tokens return `413 Content Too Large`.
- **Word Documents Unsupported:** Only `.pdf` and `.txt` files are accepted. `.docx` files return `415 Unsupported Media Type`.
- **Limited Evaluation Set:** The golden-set evaluation contains eight resumes and is not sufficient to establish performance across all resume formats, industries, or candidate populations.

### Fairness & Responsible Use

- **Decision-Support Only:** This tool is not an automated hiring or rejection engine. Final screening decisions must be made by qualified human reviewers.
- **Bias Risks:** Large language models can reflect societal and linguistic biases in their training data, including associations with names, educational institutions, locations, formatting styles, or phrasing differences.
- **Current Mitigations:**
  - The extraction schema does not request protected or demographic fields such as gender, age, ethnicity, or photo data.
  - The prompt instructs the model to assess job-relevant skills, experience, and education while avoiding inferences from names, locations, and university prestige.
  - A deterministic `keyword_match_score` provides a separate cross-check against the LLM's holistic score.
- **Recommended Production Hardening:** Redact unnecessary personally identifiable information (PII), such as names, emails, and addresses, before LLM inference. Conduct periodic paired or counterfactual fairness audits and keep human reviewers responsible for all final hiring decisions.

---

See [DEMO_AND_QA.md](DEMO_AND_QA.md) for the five-minute demonstration script and trainer Q&A preparation.
