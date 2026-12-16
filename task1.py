from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status

from resume_details import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
    MODEL,
    AnalyzeResponse,
    HealthResponse,
    analyze_with_gemini,
    get_api_key,
    read_resume_bytes,
    resolve_job_details,
)

app = FastAPI(
    title="AI Resume Analyzer - task1",
    description=(
        "task1: FastAPI endpoint accepting a resume upload (.pdf/.txt) or text "
        "plus a job description, validating file type and size, and returning "
        "structured candidate scoring, token usage, and estimated cost."
    ),
    version="1.0.0",
)


async def extract_validated_resume_text(
    file: UploadFile | None,
    resume_text: str | None,
    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> str:
    """Validate uploaded file or raw resume text and return non-empty text."""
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
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=(
                    f"Unsupported file type '{suffix or 'unknown'}'. "
                    "Only .pdf and .txt files are supported."
                ),
            )

        content = await file.read()
        if not content:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded resume file is empty.",
            )
        if len(content) > max_file_size_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"File size ({len(content)} bytes) exceeds the maximum allowed limit "
                    f"of {max_file_size_bytes} bytes."
                ),
            )

        try:
            extracted = read_resume_bytes(filename, content).strip()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to read the uploaded file. Ensure it is a valid PDF or UTF-8 TXT file.",
            ) from exc

        if not extracted:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No selectable text found in the uploaded resume file.",
            )
        return extracted

    if len(clean_text.encode("utf-8")) > max_file_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Resume text exceeds the maximum allowed size of "
                f"{max_file_size_bytes} bytes."
            ),
        )
    return clean_text


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["task1"],
    summary="task1 Health Check",
)
def health_check() -> HealthResponse:
    """Return service health status without exposing secrets."""
    return HealthResponse(
        status="ok",
        task="task1",
        model=MODEL,
        api_key_configured=bool(get_api_key()),
    )


@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    tags=["task1"],
    summary="task1 Analyze Resume",
    responses={
        400: {"description": "Invalid or missing resume or job description input"},
        413: {"description": "Uploaded file or resume text exceeds maximum allowed size"},
        415: {"description": "Unsupported file type (only .pdf and .txt are allowed)"},
    },
)
async def analyze_resume(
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
) -> AnalyzeResponse:
    """Analyze a resume upload or text against a job description and return structured match results."""
    extracted_text = await extract_validated_resume_text(file, resume_text)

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

    if not get_api_key():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gemini API key is not configured. Set GEMINI_API_KEY in .env.",
        )

    return analyze_with_gemini(
        resume_text=extracted_text,
        job_title=resolved_title,
        job_description=resolved_description,
        required_skills=required_skills,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
