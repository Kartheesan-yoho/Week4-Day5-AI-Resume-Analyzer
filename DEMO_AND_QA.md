# 5-Minute Demo Script & Q&A Preparation

## 1. 5-Minute Live Demo Script

### Minute 0:00 – 0:45 | Purpose & Architecture Overview
- Explain the goal: automate first-pass resume screening by extracting structured candidate profiles (`ResumeData`) and scoring fit against a target job description (`AnalyzeResponse`), with strict validation, retry/timeout resilience, token/cost tracking, and golden-set evaluation.
- Briefly point to the API docs at `http://127.0.0.1:8000/docs` and verify service health:
  ```bash
  curl -s http://127.0.0.1:8000/health | python -m json.tool
  ```

### Minute 0:45 – 2:30 | Happy Path: Upload Resume & Inspect Structured Output
- Upload `resumes/resume_05.txt` (or `resumes/resume_01.pdf`) against the preset `Python Developer` role:
  ```bash
  curl -s -X POST http://127.0.0.1:8000/analyze \
    -F "file=@resumes/resume_05.txt" \
    -F "job_title=Python Developer" | python -m json.tool
  ```
- Walk through the key response fields live:
  1. **Structured extraction** (`resume_details`): `candidate_name`, `years_of_experience`, `skills`, `education`, `experience`.
  2. **Match score & skill gap** (`score`, `keyword_match_score`, `matched_skills`, `missing_skills`).
  3. **Reasoning** (`reasoning`): concise, evidence-backed explanation tied to the resume text.
  4. **Operational telemetry** (`token_usage`, `estimated_cost_usd`, and `X-Request-ID` response header).

### Minute 2:30 – 3:30 | Failure Case Demo
- Upload an unsupported file type (`test_inputs/bad.docx`) or an unselectable scanned PDF (`resumes/scanned.pdf`):
  ```bash
  curl -i -X POST http://127.0.0.1:8000/analyze \
    -F "file=@test_inputs/bad.docx" \
    -F "job_title=Python Developer"
  ```
- Point out:
  - Fails fast with HTTP `415 Unsupported Media Type` before calling the LLM (zero wasted tokens/cost).
  - Returns a clean, actionable error message and logs the `request_id` without leaking secrets.
- Mention other guarded failure modes verified by pytest (`400` empty/scanned PDF, `413` oversized or >4000 tokens, `502` persistent invalid JSON after retries, `503` timeout/rate-limit).

### Minute 3:30 – 5:00 | Tests, Evaluation & Prompt Improvement
- Show `pytest -v --cov=resume_details --cov=task2 --cov=task1` passing with mocked LLM.
- Show the golden-set before/after evaluation (`eval/evaluate.py`) demonstrating how improving the prompt fixed missed cross-section skills and improved precision/recall and run-to-run score stability.

---

## 2. Prepared Answers for Trainer Q&A

### Question 1: "Can it be wrong?"
**Short answer:** Yes — in three distinct ways, which is why this system is a **decision-support tool**, not an autonomous decision-maker:
1. **PDF / Text Parsing Errors:** `pypdf` only reads selectable text. Image-only scanned PDFs (`scanned.pdf`) yield empty text (rejected with `400`), and complex multi-column layouts can scramble reading order.
2. **LLM Extraction & Scoring Variance:** Even with `temperature=0` and a Pydantic `response_schema`, an LLM can miss skills written outside the `SKILLS` header (e.g., inside `PROJECTS` or `EXPERIENCE`), misinterpret synonyms (e.g., `REST APIs` vs `REST API`, `MySQL` vs `SQL`), or vary slightly in holistic `score` across runs. That is why we benchmark against a golden set, track 2-run score differences, and compute a deterministic `keyword_match_score` alongside the LLM score.
3. **Context & Soft-Skill Blind Spots:** Resumes often omit implicit skills (like `Debugging` or `Problem Solving`) or exaggerate buzzwords. A high or low score can never replace human verification in an interview.

### Question 2: "How do you stop bias?"
**Short answer:** We reduce bias through **data minimization, explicit rubric constraints, deterministic cross-checks, and human-in-the-loop review**, while being honest that LLMs can still reflect training-data biases:
1. **Evidence-Only Rubric:** The prompt explicitly instructs the model to score *only* against job-relevant skills, experience, and education explicitly stated in the resume — never infer attributes from candidate names, universities, locations, graduation years, or writing style.
2. **No Demographic Fields in Schema:** `ResumeData` and `CombinedAnalysis` do not extract or store gender, age, nationality, ethnicity, or photo data.
3. **Deterministic Cross-Check (`keyword_match_score`):** Alongside the LLM score, we compute an objective keyword-overlap percentage against the job's `required_skills` so large discrepancies between LLM score and skill overlap are immediately visible.
4. **Prompt & Golden-Set Auditing:** We test prompt changes on a multi-resume golden set and monitor both extraction accuracy and score consistency across runs.
5. **Human-in-the-Loop Policy:** In production, PII (name, email, school names) should be redacted before sending text to the LLM, disparate-impact audits should be run across anonymized/paired resumes, and **final hiring or rejection decisions must always be made by a human reviewer**.
