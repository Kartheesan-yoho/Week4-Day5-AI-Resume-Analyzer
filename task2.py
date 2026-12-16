import asyncio
import contextvars
import json
import logging
import math
import os
import time
import uuid
from pathlib import Path
from typing import Annotated

import tiktoken
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from google.genai.errors import APIError
from pydantic import BaseModel, Field, ValidationError

from resume_details import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
    MODEL,
    AnalyzeResponse,
    HealthResponse,
    TokenUsage,
    analyze_with_gemini,
    calculate_cost_usd,
    get_api_key,
    read_resume_bytes,
    resolve_job_details,
)

MAX_RESUME_TOKENS = int(os.getenv("MAX_RESUME_TOKENS", "4000"))
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "15"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))
RETRY_BASE_SECONDS = float(os.getenv("RETRY_BASE_SECONDS", "1.0"))
MAX_BATCH_CONCURRENCY = int(os.getenv("MAX_BATCH_CONCURRENCY", "3"))
ENABLE_FAILURE_SIMULATION = os.getenv("ENABLE_FAILURE_SIMULATION", "false").lower() == "true"

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    """Attach the active request_id to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def configure_logger() -> logging.Logger:
    """Configure logger with request_id formatting."""
    log = logging.getLogger("task2_resume_analyzer")
    if not log.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | request_id=%(request_id)s | %(message)s"
        )
        handler.setFormatter(formatter)
        handler.addFilter(RequestIdFilter())
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    return log


logger = configure_logger()

try:
    TOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
except Exception:
    TOKEN_ENCODER = None


def estimate_token_count(text: str) -> int:
    """Estimate token count for a resume string."""
    if TOKEN_ENCODER is not None:
        return len(TOKEN_ENCODER.encode(text))
    return max(len(text.split()), math.ceil(len(text) / 4))


class BatchItemResult(BaseModel):
    """Result entry for one resume inside a batch request."""

    item_name: str
    status: str
    status_code: int
    result: AnalyzeResponse | None = None
    error: str | None = None


class BatchAnalyzeResponse(BaseModel):
    """Batch response payload for the Bonus Challenge endpoint."""

    total_resumes: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    failed: int = Field(ge=0)
    concurrency_limit: int = Field(ge=1)
    total_token_usage: TokenUsage
    total_estimated_cost_usd: float
    results: list[BatchItemResult]


app = FastAPI(
    title="AI Resume Analyzer - task2 and bonus",
    description=(
        "task2: Error handling, LLM timeouts, retries with 502/503 responses, "
        "token limit enforcement (413), and request-id logging. "
        "bonus: /analyze-batch endpoint with concurrency limit."
    ),
    version="2.0.0",
)


@app.middleware("http")
async def request_id_logging_middleware(request: Request, call_next):
    """Assign a request id per HTTP call and log start and completion."""
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    token = request_id_var.set(req_id)
    started = time.perf_counter()
    logger.info("Incoming request: %s %s", request.method, request.url.path)
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.exception("Unhandled error for %s %s after %sms", request.method, request.url.path, elapsed_ms)
        request_id_var.reset(token)
        raise
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    response.headers["X-Request-ID"] = req_id
    logger.info(
        "Completed request: %s %s status=%s duration_ms=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    request_id_var.reset(token)
    return response


async def extract_and_validate_resume_task2(
    file: UploadFile | None,
    resume_text: str | None,
) -> str:
    """Validate file type, file size, non-empty content, and token limit."""
    has_file = file is not None and bool((file.filename or "").strip())
    clean_text = (resume_text or "").strip()

    if has_file and clean_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either a resume file upload or resume_text, not both.",
        )
    if not has_file and not clean_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either a resume file (.pdf or .txt) or resume_text.",
        )

    if has_file and file is not None:
        filename = file.filename or ""
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            logger.warning("Rejected unsupported file type: %s", suffix or "unknown")
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=(
                    f"Unsupported file type '{suffix or 'unknown'}'. "
                    "Only .pdf and .txt files are allowed."
                ),
            )

        content = await file.read()
        if not content:
            logger.warning("Rejected empty file upload: %s", filename)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded resume file is empty.",
            )
        if len(content) > MAX_FILE_SIZE_BYTES:
            logger.warning("Rejected oversized file (%s bytes): %s", len(content), filename)
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"File size ({len(content)} bytes) exceeds the maximum allowed limit "
                    f"of {MAX_FILE_SIZE_BYTES} bytes."
                ),
            )

        try:
            extracted = read_resume_bytes(filename, content).strip()
        except Exception as exc:
            logger.warning("Failed to parse uploaded file %s", filename)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to read the uploaded file. Ensure it is a valid PDF or UTF-8 TXT file.",
            ) from exc

        if not extracted:
            logger.warning("No selectable text in uploaded file: %s", filename)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No selectable text found in the uploaded resume file.",
            )
        text = extracted
    else:
        if len(clean_text.encode("utf-8")) > MAX_FILE_SIZE_BYTES:
            logger.warning("Rejected oversized resume_text payload")
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"Resume text exceeds the maximum allowed size of "
                    f"{MAX_FILE_SIZE_BYTES} bytes."
                ),
            )
        text = clean_text

    token_count = estimate_token_count(text)
    if token_count > MAX_RESUME_TOKENS:
        logger.warning(
            "Rejected resume exceeding token limit: estimated=%s limit=%s",
            token_count,
            MAX_RESUME_TOKENS,
        )
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Resume exceeds the maximum token limit of {MAX_RESUME_TOKENS} tokens "
                f"(estimated {token_count} tokens)."
            ),
        )
    return text


def classify_llm_error(exc: Exception) -> tuple[int, str, str]:
    """Map an upstream LLM exception into (status_code, error_category, friendly_message)."""
    message_lower = str(exc).lower()
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or any(
        term in message_lower for term in ["timed out", "timeout", "deadline_exceeded"]
    ):
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "timeout",
            "The AI analysis service timed out. Please try again shortly.",
        )

    is_rate_limit = False
    if isinstance(exc, APIError) and getattr(exc, "code", None) == 429:
        is_rate_limit = True
    if any(term in message_lower for term in ["429", "rate limit", "resource_exhausted", "quota"]):
        is_rate_limit = True
    if is_rate_limit:
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "rate_limit",
            "The AI service is currently rate-limited. Please retry in a few moments.",
        )

    if isinstance(exc, (json.JSONDecodeError, ValidationError, ValueError)):
        return (
            status.HTTP_502_BAD_GATEWAY,
            "invalid_json",
            "The AI service returned an invalid response format. Please try again.",
        )

    return (
        status.HTTP_502_BAD_GATEWAY,
        "upstream_error",
        "Unable to complete analysis due to an upstream AI service error.",
    )


async def analyze_with_retry_and_timeout(
    resume_text: str,
    job_title: str,
    job_description: str,
    required_skills: list[str],
    failure_simulation: str | None = None,
) -> AnalyzeResponse:
    """Run Gemini analysis with a strict timeout and retries on transient or JSON errors."""
    if not get_api_key():
        logger.error("Gemini API key is missing from configuration")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gemini API key is not configured. Set GEMINI_API_KEY in .env.",
        )

    last_status = status.HTTP_502_BAD_GATEWAY
    last_message = "Unable to complete analysis due to an upstream AI service error."

    if failure_simulation:
        if not ENABLE_FAILURE_SIMULATION:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Failure simulation is disabled.",
            )

        if failure_simulation not in {"timeout", "rate_limit", "invalid_json"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid failure simulation option.",
            )

    for attempt in range(1, LLM_MAX_RETRIES + 1):
        try:
            if failure_simulation == "timeout":
                raise TimeoutError("Simulated LLM timeout")

            if failure_simulation == "rate_limit":
                raise ValueError("Simulated 429 rate limit")

            if failure_simulation == "invalid_json":
                raise json.JSONDecodeError(
                    "Simulated invalid JSON",
                    "invalid response",
                    0,
                )

            logger.info("LLM call attempt %s/%s started (timeout=%ss)", attempt, LLM_MAX_RETRIES, LLM_TIMEOUT_SECONDS)
            return await asyncio.wait_for(
                asyncio.to_thread(
                    analyze_with_gemini,
                    resume_text,
                    job_title,
                    job_description,
                    required_skills,
                    LLM_TIMEOUT_SECONDS,
                ),
                timeout=LLM_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            mapped_status, category, friendly_message = classify_llm_error(exc)
            last_status = mapped_status
            last_message = friendly_message
            logger.warning(
                "LLM attempt %s/%s failed (category=%s, status=%s)",
                attempt,
                LLM_MAX_RETRIES,
                category,
                mapped_status,
            )
            if attempt < LLM_MAX_RETRIES:
                delay = RETRY_BASE_SECONDS * attempt
                if delay > 0:
                    await asyncio.sleep(delay)

    raise HTTPException(status_code=last_status, detail=last_message)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["task2"],
    summary="task2 Health Check",
)
def health_check() -> HealthResponse:
    """Return service health status without exposing secrets."""
    return HealthResponse(
        status="ok",
        task="task2+bonus",
        model=MODEL,
        api_key_configured=bool(get_api_key()),
    )


@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    tags=["task2"],
    summary="task2 Analyze Resume with Timeouts, Retries, and Token Limit",
    responses={
        400: {"description": "Invalid or missing resume or job description"},
        413: {"description": "File size or resume token count exceeds limit"},
        415: {"description": "Unsupported file type"},
        502: {"description": "Invalid JSON or upstream AI service failure after retries"},
        503: {"description": "AI service timeout or rate limit after retries"},
    },
)
async def analyze_resume_task2(
    file: Annotated[
        UploadFile | None,
        File(description="Resume file upload (.pdf or .txt)."),
    ] = None,
    resume_text: Annotated[
        str | None,
        Form(
            description="Plain-text resume content when not uploading a file.",
            examples=[
                "Karthik S | Senior Python Developer (5 yrs) | Skills: Python, Django, Flask, REST API, PostgreSQL, Docker, Git"
            ],
        ),
    ] = None,
    job_description: Annotated[
        str | None,
        Form(
            description="Target job description text. Optional if job_title matches a preset role.",
            examples=[
                "We are looking for a Python Developer with experience in Python, Django, Flask, REST API, SQL, Git, debugging and problem solving."
            ],
        ),
    ] = None,
    job_title: Annotated[
        str | None,
        Form(
            description="Optional job title (presets: 'Python Developer', 'Data Analyst').",
            examples=["Python Developer"],
        ),
    ] = None,
    failure_simulation: Annotated[
        str | None,
        Form(
            description="Local testing only: timeout, rate_limit, or invalid_json.",
        ),
    ] = None,
) -> AnalyzeResponse:
    """Validate input and token limits, then run retry-protected LLM resume analysis."""
    extracted_text = await extract_and_validate_resume_task2(file, resume_text)

    try:
        resolved_title, resolved_description, required_skills = resolve_job_details(
            job_description,
            job_title,
        )
    except ValueError as exc:
        logger.warning("Rejected invalid job details")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return await analyze_with_retry_and_timeout(
        resume_text=extracted_text,
        job_title=resolved_title,
        job_description=resolved_description,
        required_skills=required_skills,
        failure_simulation=failure_simulation,
    )


def parse_batch_texts(raw_texts: list[str]) -> list[str]:
    """Normalize form-submitted resume texts, supporting single JSON array inputs."""
    parsed: list[str] = []
    for entry in raw_texts:
        stripped = entry.strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            try:
                loaded = json.loads(stripped)
                if isinstance(loaded, list):
                    for item in loaded:
                        item_str = str(item).strip()
                        if item_str:
                            parsed.append(item_str)
                    continue
            except json.JSONDecodeError:
                pass
        parsed.append(stripped)
    return parsed


@app.post(
    "/analyze-batch",
    response_model=BatchAnalyzeResponse,
    tags=["bonus"],
    summary="bonus Analyze Multiple Resumes with Concurrency Limit",
    responses={
        400: {"description": "No resumes provided or invalid job description"},
    },
)
async def analyze_batch(
    files: Annotated[
        list[UploadFile],
        File(description="One or more resume files (.pdf or .txt)."),
    ] = [],
    resume_texts: Annotated[
        list[str],
        Form(description="Optional list of plain-text resumes (or a JSON array string)."),
    ] = [],
    job_description: Annotated[
        str | None,
        Form(
            description="Target job description text. Optional if job_title matches a preset role.",
            examples=[
                "We are looking for a Python Developer with experience in Python, Django, Flask, REST API, SQL, Git."
            ],
        ),
    ] = None,
    job_title: Annotated[
        str | None,
        Form(
            description="Optional job title (presets: 'Python Developer', 'Data Analyst').",
            examples=["Python Developer"],
        ),
    ] = None,
    concurrency_limit: Annotated[
        int,
        Form(
            ge=1,
            le=10,
            description="Maximum concurrent LLM calls for this batch (capped by server limit).",
        ),
    ] = MAX_BATCH_CONCURRENCY,
) -> BatchAnalyzeResponse:
    """Analyze multiple resumes concurrently using an asyncio.Semaphore limit."""
    valid_files = [item for item in files if item is not None and (item.filename or "").strip()]
    valid_texts = parse_batch_texts(resume_texts)

    if not valid_files and not valid_texts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide at least one resume file or resume_texts entry.",
        )

    try:
        resolved_title, resolved_description, required_skills = resolve_job_details(
            job_description,
            job_title,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    effective_concurrency = max(1, min(concurrency_limit, MAX_BATCH_CONCURRENCY))
    semaphore = asyncio.Semaphore(effective_concurrency)
    logger.info(
        "Starting batch analysis: files=%s texts=%s concurrency_limit=%s",
        len(valid_files),
        len(valid_texts),
        effective_concurrency,
    )

    async def process_single_file(upload: UploadFile) -> BatchItemResult:
        item_name = upload.filename or "uploaded_file"
        async with semaphore:
            try:
                text = await extract_and_validate_resume_task2(upload, None)
                result = await analyze_with_retry_and_timeout(
                    resume_text=text,
                    job_title=resolved_title,
                    job_description=resolved_description,
                    required_skills=required_skills,
                )
                return BatchItemResult(
                    item_name=item_name,
                    status="success",
                    status_code=status.HTTP_200_OK,
                    result=result,
                )
            except HTTPException as exc:
                return BatchItemResult(
                    item_name=item_name,
                    status="failed",
                    status_code=exc.status_code,
                    error=str(exc.detail),
                )

    async def process_single_text(index: int, text_value: str) -> BatchItemResult:
        item_name = f"text_resume_{index + 1}"
        async with semaphore:
            try:
                text = await extract_and_validate_resume_task2(None, text_value)
                result = await analyze_with_retry_and_timeout(
                    resume_text=text,
                    job_title=resolved_title,
                    job_description=resolved_description,
                    required_skills=required_skills,
                )
                return BatchItemResult(
                    item_name=item_name,
                    status="success",
                    status_code=status.HTTP_200_OK,
                    result=result,
                )
            except HTTPException as exc:
                return BatchItemResult(
                    item_name=item_name,
                    status="failed",
                    status_code=exc.status_code,
                    error=str(exc.detail),
                )

    coroutines = [process_single_file(upload) for upload in valid_files] + [
        process_single_text(idx, txt) for idx, txt in enumerate(valid_texts)
    ]
    item_results = list(await asyncio.gather(*coroutines))

    succeeded = sum(1 for item in item_results if item.status == "success")
    failed = len(item_results) - succeeded
    total_input = sum(
        item.result.token_usage.input_tokens for item in item_results if item.result is not None
    )
    total_output = sum(
        item.result.token_usage.output_tokens for item in item_results if item.result is not None
    )
    total_tokens = sum(
        item.result.token_usage.total_tokens for item in item_results if item.result is not None
    )

    return BatchAnalyzeResponse(
        total_resumes=len(item_results),
        succeeded=succeeded,
        failed=failed,
        concurrency_limit=effective_concurrency,
        total_token_usage=TokenUsage(
            input_tokens=total_input,
            output_tokens=total_output,
            total_tokens=total_tokens,
        ),
        total_estimated_cost_usd=calculate_cost_usd(total_input, total_output),
        results=item_results,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
