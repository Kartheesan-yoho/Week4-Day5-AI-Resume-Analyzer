import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import task2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESUMES_DIR = PROJECT_ROOT / "resumes"
TEST_INPUTS_DIR = PROJECT_ROOT / "test_inputs"


def make_llm_response(
    candidate_name: str = "Karthik S",
    score: int = 88,
    skills: list[str] | None = None,
    matched_skills: list[str] | None = None,
    missing_skills: list[str] | None = None,
    reasoning: str = "Strong backend Python experience with Django, Flask, REST API, and Git.",
    input_tokens: int = 410,
    output_tokens: int = 140,
) -> SimpleNamespace:
    """Build a deterministic Gemini-like response object for mocked tests."""
    resolved_skills = skills or [
        "Python",
        "Django",
        "Flask",
        "REST API",
        "PostgreSQL",
        "Docker",
        "Git",
    ]
    payload = {
        "candidate_name": candidate_name,
        "email": "Not provided",
        "years_of_experience": 5,
        "skills": resolved_skills,
        "education": ["B.E Information Technology, 2020"],
        "experience": [
            "Senior Python Developer at Software Hub, February 2021 - Present: "
            "Developed backend services and REST APIs."
        ],
        "score": score,
        "matched_skills": matched_skills or ["Python", "Django", "Flask", "REST API", "Git"],
        "missing_skills": missing_skills or ["Debugging", "Problem Solving"],
        "reasoning": reasoning,
    }
    usage = SimpleNamespace(
        prompt_token_count=input_tokens,
        candidates_token_count=output_tokens,
        total_token_count=input_tokens + output_tokens,
    )
    return SimpleNamespace(text=json.dumps(payload), usage_metadata=usage)


class FakeGenAIClient:
    """Fake Gemini client returning scripted responses in sequence."""

    def __init__(self, responses: list[object]):
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._responses:
            raise RuntimeError("No more fake responses configured.")
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        if callable(next_item):
            return next_item(model, contents, config)
        return next_item


@pytest.fixture
def client() -> TestClient:
    """Return a FastAPI TestClient for the main task2 app."""
    return TestClient(task2.app)


@pytest.fixture
def fast_retry_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Speed up retry tests and configure a fake API key."""
    monkeypatch.setattr(task2, "get_api_key", lambda: "fake-test-key")
    monkeypatch.setattr(task2, "LLM_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(task2, "LLM_MAX_RETRIES", 3)
    monkeypatch.setattr(task2, "RETRY_BASE_SECONDS", 0.01)
