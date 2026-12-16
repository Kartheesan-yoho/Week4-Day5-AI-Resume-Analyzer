# 5-Minute Demo Script & Q&A Preparation

## 1. 5-Minute Live Demo Script

### Minute 0:00–0:45 | Purpose & Architecture Overview

- Explain the goal: automate first-pass resume screening by extracting structured candidate profiles (`ResumeData`) and scoring fit against a target job description (`AnalyzeResponse`).
- Highlight strict validation, retry/timeout resilience, token/cost tracking, and golden-set evaluation.
- Open the API documentation at `http://127.0.0.1:8000/docs`.
- Verify service health:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

### Minute 0:45–2:30 | Happy Path: Upload Resume & Inspect Structured Output

Upload `resumes/resume_05.txt` against the preset Python Developer role:

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/analyze -F "file=@resumes/resume_05.txt" -F "job_title=Python Developer"
```

Walk through the key response fields:

1. **Structured extraction:** `candidate_name`, `years_of_experience`, `skills`, `education`, and `experience`.
2. **Match score and skill gap:** `score`, `keyword_match_score`, `matched_skills`, and `missing_skills`.
3. **Reasoning:** concise, evidence-backed explanation tied to the resume text.
4. **Operational telemetry:** `token_usage`, `estimated_cost_usd`, and the `X-Request-ID` response header.

### Minute 2:30–3:30 | Failure Case Demo

Upload an unsupported file type:

```powershell
curl.exe -i -X POST http://127.0.0.1:8000/analyze -F "file=@test_inputs/bad.docx" -F "job_title=Python Developer"
```

Explain:

- Returns HTTP `415 Unsupported Media Type` before calling the LLM.
- Avoids unnecessary token usage and cost.
- Returns an actionable error and request ID without exposing secrets.
- Other tested failure modes include `400` for empty/scanned PDFs, `413` for oversized or over-limit inputs, `502` for persistent invalid LLM output, and `503` for service failures such as timeouts or rate limits.

### Minute 3:30–5:00 | Tests, Evaluation & Prompt Improvement

- Show the pytest suite passing with mocked LLM responses.
- Show the coverage report: **89% total coverage**.
- Run the golden-set evaluation comparison:

```powershell
python eval\compare_runs.py
```

Evaluation results across the eight-resume golden set:

| Metric | Baseline Prompt | Improved Prompt |
|---|---:|---:|
| Skill Precision (micro) | 1.0000 | 1.0000 |
| Skill Recall (micro) | 0.8644 | 0.9492 |
| Skill F1 (micro) | 0.9273 | 0.9739 |
| Metadata Field Accuracy | 0.9583 | 1.0000 |
| Average Score Difference (2 runs) | 4.3750 | 2.6250 |

Explain that the improved prompt increased skill recall by **8.48 percentage points** while maintaining perfect measured precision on this golden set.

---

## 2. Prepared Answers for Trainer Q&A

### Question 1: "Can it be wrong?"

**Short answer:** Yes. This is a decision-support tool, not an autonomous decision-maker.

1. **PDF/Text Parsing Errors:** `pypdf` reads selectable text. Image-only scanned PDFs yield no extractable text and are rejected. Complex multi-column layouts can also affect reading order.
2. **LLM Extraction and Scoring Variance:** An LLM can miss skills outside a dedicated Skills section, misunderstand synonyms, or vary slightly in holistic scores across runs. Golden-set evaluation and deterministic keyword scoring help measure and identify these weaknesses.
3. **Context and Soft-Skill Blind Spots:** Resumes may omit implicit skills or exaggerate experience. A high or low score must never replace human verification.

### Question 2: "How do you stop bias?"

**Short answer:** We reduce bias through data minimization, explicit rubric constraints, deterministic cross-checks, and human review. However, LLMs can still reflect biases in their training data.

1. **Evidence-Only Rubric:** The prompt instructs the model to assess job-relevant skills, experience, and education explicitly supported by the resume. It must not infer candidate suitability from names, locations, graduation years, or writing style.
2. **No Demographic Fields in Schema:** The extraction schema does not request gender, age, nationality, ethnicity, or photo data.
3. **Deterministic Cross-Check:** `keyword_match_score` provides a separate skill-overlap measure that can highlight differences from the LLM's holistic score.
4. **Prompt and Golden-Set Auditing:** Prompt changes are evaluated against the same golden set to monitor extraction accuracy and score consistency.
5. **Human-in-the-Loop Policy:** Before production use, consider redacting unnecessary personal information, conducting fairness audits, and requiring human reviewers to make all final hiring decisions.

### Question 3: "What are the current limitations?"

- Supports PDF and TXT inputs, not DOCX.
- Scanned PDFs requiring OCR are not supported.
- File-size and token limits restrict input length.
- LLM output can vary and may require retries.
- Evaluation uses a limited golden set of eight resumes and should not be treated as proof of real-world hiring fairness or accuracy.

### Question 4: "How would you improve it for production?"

- Add OCR for scanned documents.
- Expand and diversify the golden evaluation set.
- Add fairness and disparate-impact testing.
- Redact unnecessary personal information before LLM processing.
- Add authentication, monitoring, and secure deployment configuration.
- Keep a human reviewer responsible for every hiring decision.
