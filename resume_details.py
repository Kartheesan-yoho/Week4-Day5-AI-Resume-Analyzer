import io
import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
ALLOWED_EXTENSIONS = {".pdf", ".txt"}
MAX_FILE_SIZE_BYTES = int(os.getenv("MAX_FILE_SIZE_BYTES", str(2 * 1024 * 1024)))
INPUT_COST_PER_1M_USD = 0.10
OUTPUT_COST_PER_1M_USD = 0.40


class ResumeData(BaseModel):
    """Structured resume fields reused from Day 4 extraction schema."""

    candidate_name: str
    email: str = "Not provided"
    years_of_experience: int = Field(ge=0, le=50)
    skills: list[str] = Field(min_length=1)
    education: list[str] = Field(default_factory=list)
    experience: list[str] = Field(default_factory=list)


class MatchResult(BaseModel):
    """Structured job matching fields reused from Day 4 matching schema."""

    score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str


class CombinedAnalysis(BaseModel):
    """Combined structured output for resume extraction and job matching."""

    candidate_name: str
    email: str = "Not provided"
    years_of_experience: int = Field(ge=0, le=50)
    skills: list[str] = Field(min_length=1)
    education: list[str] = Field(default_factory=list)
    experience: list[str] = Field(default_factory=list)
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str
    score: int = Field(ge=0, le=100)


class TokenUsage(BaseModel):
    """Token counts returned by the LLM call."""

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class AnalyzeResponse(BaseModel):
    """API response payload for resume analysis."""

    candidate_name: str
    score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str
    resume_details: ResumeData
    keyword_match_score: float | None = None
    token_usage: TokenUsage
    estimated_cost_usd: float

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "candidate_name": "Karthik S",
                    "score": 88,
                    "matched_skills": ["Python", "Django", "Flask", "REST API", "Git"],
                    "missing_skills": ["Debugging", "Problem Solving"],
                    "reasoning": (
                        "5 years of senior Python backend experience with Django, Flask, "
                        "REST APIs, PostgreSQL, and Git aligns strongly with the role."
                    ),
                    "resume_details": {
                        "candidate_name": "Karthik S",
                        "email": "Not provided",
                        "years_of_experience": 5,
                        "skills": ["Python", "Django", "Flask", "REST API", "PostgreSQL", "Docker", "Git"],
                        "education": ["B.E Information Technology, 2020"],
                        "experience": [
                            "Senior Python Developer at Software Hub, February 2021 - Present: "
                            "Developed backend services and REST APIs."
                        ],
                    },
                    "keyword_match_score": 62.5,
                    "token_usage": {
                        "input_tokens": 410,
                        "output_tokens": 145,
                        "total_tokens": 555,
                    },
                    "estimated_cost_usd": 0.000099,
                }
            ]
        }
    )


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    task: str
    model: str
    api_key_configured: bool


job_descriptions: dict[str, dict[str, Any]] = {
    "Python Developer": {
        "description": (
            "We are looking for a Python Developer with experience in "
            "Python, Django, Flask, REST API, SQL, Git, debugging and "
            "problem solving. Software development and database "
            "integration experience are preferred."
        ),
        "required_skills": [
            "Python",
            "Django",
            "Flask",
            "REST API",
            "SQL",
            "Git",
            "Debugging",
            "Problem Solving",
        ],
    },
    "Data Analyst": {
        "description": (
            "We are looking for a Data Analyst with skills in Python, "
            "SQL, Excel, Power BI, Tableau, Pandas, NumPy, "
            "data visualization, statistics and data analysis."
        ),
        "required_skills": [
            "Python",
            "SQL",
            "Excel",
            "Power BI",
            "Tableau",
            "Pandas",
            "NumPy",
            "Data Visualization",
            "Statistics",
            "Data Analysis",
        ],
    },
}


def get_api_key() -> str | None:
    """Return configured Gemini API key from environment without logging or exposing it."""
    load_dotenv(dotenv_path=ENV_PATH)
    raw_key = os.getenv("GEMINI_API_KEY")
    if raw_key and raw_key.strip():
        return raw_key.strip()
    return None


def create_genai_client(timeout_seconds: float | None = None) -> genai.Client:
    """Create a Gemini client using the API key loaded from .env."""
    api_key = get_api_key()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured in .env or environment.")
    if timeout_seconds is not None and timeout_seconds > 0:
        http_options = types.HttpOptions(timeout=int(timeout_seconds * 1000))
        return genai.Client(api_key=api_key, http_options=http_options)
    return genai.Client(api_key=api_key)


def normalise_skill(skill: str) -> str:
    """Normalize skill string for keyword comparison."""
    return re.sub(r"[^a-z0-9+#.]", "", str(skill).lower())


def keyword_score(resume_skills: list[str], required_skills: list[str]) -> float | None:
    """Compute keyword overlap percentage against required job skills."""
    if not required_skills:
        return None
    resume_set = {normalise_skill(skill) for skill in resume_skills}
    required_set = {normalise_skill(skill) for skill in required_skills}
    matched = resume_set.intersection(required_set)
    return round(len(matched) / len(required_set) * 100, 2)


def normalize_resume(record: Any) -> dict[str, Any] | None:
    """Normalize extracted resume dictionary into validated ResumeData fields."""
    if isinstance(record, list):
        if len(record) == 1:
            return normalize_resume(record[0])
        return None
    if not isinstance(record, dict):
        return None
    for key in ["data", "resume_data", "extracted_data", "parsed_data", "result", "extraction"]:
        if isinstance(record.get(key), (dict, list)):
            nested = normalize_resume(record[key])
            if nested:
                return nested
    if "candidate_name" not in record or "skills" not in record:
        return None
    try:
        skills = record["skills"]
        if isinstance(skills, str):
            skills = [item.strip() for item in re.split(r"[,;\n]", skills) if item.strip()]
        education = record.get("education", [])
        experience = record.get("experience", [])
        if isinstance(education, str):
            education = [education] if education.strip() else []
        if isinstance(experience, str):
            experience = [experience] if experience.strip() else []
        if not skills:
            return None
        return ResumeData(
            candidate_name=str(record["candidate_name"]),
            email=str(record.get("email", "Not provided")),
            years_of_experience=int(record.get("years_of_experience", 0)),
            skills=skills,
            education=education,
            experience=experience,
        ).model_dump()
    except Exception:
        return None


def read_resume_bytes(filename: str, content: bytes) -> str:
    """Extract text content from uploaded .txt or .pdf file bytes."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".txt":
        return content.decode("utf-8", errors="ignore")
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return ""


def resolve_job_details(
    job_description: str | None,
    job_title: str | None,
) -> tuple[str, str, list[str]]:
    """Resolve job title, description text, and optional required skills list."""
    clean_title = (job_title or "").strip()
    clean_description = (job_description or "").strip()
    if clean_title in job_descriptions:
        preset = job_descriptions[clean_title]
        final_description = clean_description or preset["description"]
        return clean_title, final_description, preset["required_skills"]
    if not clean_description:
        raise ValueError(
            "Provide a non-empty job_description or a valid preset job_title "
            f"({', '.join(job_descriptions.keys())})."
        )
    return clean_title or "Custom Role", clean_description, []


def build_analysis_prompt(
    resume_text: str,
    job_title: str,
    job_description: str,
    required_skills: list[str] | None = None,
) -> str:
    """Build v3 structured extraction and deterministic-rubric matching prompt."""
    req_block = (
        ", ".join(required_skills)
        if required_skills
        else "Derive the concrete required skills directly from the JOB DESCRIPTION."
    )
    req_count = len(required_skills) if required_skills else "N"
    return f"""
You are an objective AI resume extraction and evaluation assistant.
Perform TWO separate steps carefully without mixing the Job Description into the Resume extraction:

STEP 1 — RESUME EXTRACTION (from RESUME text ONLY):
Extract:
- candidate_name: string (use "Not provided" if unavailable)
- email: string (use "Not provided" if unavailable)
- years_of_experience: integer 0-50 (use 0 if no numeric duration like "X years" is explicitly written; NEVER estimate from dates)
- skills: non-empty list of strings
- education: list of strings
- experience: list of strings

Skill Extraction Rules (STRICT):
- Scan ALL resume sections: SKILLS, PROFESSIONAL SUMMARY, EXPERIENCE, and PROJECTS.
- Extract EVERY concrete technical skill (languages, frameworks, libraries, databases, tools, APIs) AND explicit professional/domain competency (e.g., UI/UX Design, Usability Testing, Data Analysis, Data Preprocessing, Requirement Gathering, Documentation) explicitly mentioned in ANY section of the RESUME.
- NEVER copy skills from the JOB DESCRIPTION or REQUIRED SKILLS list into `skills` unless explicitly stated in the RESUME.
- Do NOT extract degree subjects (e.g. "Statistics", "Computer Science") or generic duty phrases/verbs (e.g. "reporting", "dashboard creation", "collaborated", "assisted", "monitored").
- Normalize plural forms (e.g., "REST APIs" -> "REST API", "requirements gathering" -> "Requirement Gathering") and deduplicate.

STEP 2 — JOB MATCHING & DETERMINISTIC SCORING:
Compare the extracted resume against the target role and REQUIRED SKILLS list:
Required Skills ({req_count} items): {req_block}

- matched_skills: list ONLY items from Required Skills that are explicitly stated (or a direct technical equivalent like PostgreSQL/MySQL for SQL) in the RESUME. Do NOT infer unstated soft skills (e.g., Debugging, Problem Solving, Communication) unless explicitly written in the resume.
- missing_skills: list the remaining items from Required Skills not supported by the resume.
- Compute `score` (0-100) using this exact formula:
  1. Skill Match (0-70 pts): round(70 * len(matched_skills) / max(total_required_skills, 1))
  2. Experience Alignment (0-20 pts): 20 if >=2 years directly in this role; 10 if <2 years, internship, or adjacent tech role; 0 if unrelated domain.
  3. Education & Project Alignment (0-10 pts): 10 if degree and projects directly match the role; 5 if partially related; 0 if unrelated.
  `score` = exact integer sum of (1) + (2) + (3).
- First write `reasoning` showing the exact addition (Skill + Experience + Education = Total), then output that exact integer sum as `score`.
- Ignore demographic or non-job-relevant cues (name, gender, location, age, university prestige).

JOB TITLE:
{job_title}

JOB DESCRIPTION:
{job_description}

RESUME:
{resume_text}
""".strip()


def calculate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost from input and output token counts."""
    cost = (input_tokens / 1_000_000) * INPUT_COST_PER_1M_USD + (
        output_tokens / 1_000_000
    ) * OUTPUT_COST_PER_1M_USD
    return round(cost, 8)


def extract_token_usage(usage_metadata: Any) -> tuple[TokenUsage, float]:
    """Extract token counts and estimated USD cost from Gemini response metadata."""
    input_tokens = getattr(usage_metadata, "prompt_token_count", 0) or 0
    output_tokens = getattr(usage_metadata, "candidates_token_count", 0) or 0
    total_tokens = getattr(usage_metadata, "total_token_count", 0) or (
        input_tokens + output_tokens
    )
    usage = TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )
    return usage, calculate_cost_usd(input_tokens, output_tokens)


def parse_analysis_json(raw_text: str) -> CombinedAnalysis:
    """Parse and validate Gemini JSON text against CombinedAnalysis schema."""
    data = json.loads(raw_text)
    if isinstance(data, list) and len(data) == 1:
        data = data[0]
    if not isinstance(data, dict):
        raise ValueError("LLM response JSON must be an object.")
    normalized = normalize_resume(data)
    if normalized:
        data = {**data, **normalized}
    return CombinedAnalysis.model_validate(data)


def analyze_with_gemini(
    resume_text: str,
    job_title: str,
    job_description: str,
    required_skills: list[str],
    timeout_seconds: float | None = None,
    client_override: Any = None,
) -> AnalyzeResponse:
    """Run Gemini structured analysis and return validated AnalyzeResponse."""
    client = client_override or create_genai_client(timeout_seconds=timeout_seconds)
    prompt = build_analysis_prompt(resume_text, job_title, job_description, required_skills)
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=CombinedAnalysis,
        ),
    )
    parsed = parse_analysis_json(response.text)
    usage, estimated_cost = extract_token_usage(getattr(response, "usage_metadata", None))
    resume_details = ResumeData(
        candidate_name=parsed.candidate_name,
        email=parsed.email,
        years_of_experience=parsed.years_of_experience,
        skills=parsed.skills,
        education=parsed.education,
        experience=parsed.experience,
    )
    kw_score = keyword_score(resume_details.skills, required_skills)
    return AnalyzeResponse(
        candidate_name=parsed.candidate_name,
        score=parsed.score,
        matched_skills=parsed.matched_skills,
        missing_skills=parsed.missing_skills,
        reasoning=parsed.reasoning,
        resume_details=resume_details,
        keyword_match_score=kw_score,
        token_usage=usage,
        estimated_cost_usd=estimated_cost,
    )
