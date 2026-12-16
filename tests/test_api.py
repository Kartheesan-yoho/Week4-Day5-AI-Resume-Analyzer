import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import resume_details
import task1
import task2
from tests.conftest import (
    RESUMES_DIR,
    TEST_INPUTS_DIR,
    FakeGenAIClient,
    make_llm_response,
)


def test_health_endpoint(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(task2, "get_api_key", lambda: "secret-should-not-leak")
    resp = client.get("/health", headers={"X-Request-ID": "req-test-health"})
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "req-test-health"
    body = resp.json()
    assert body["status"] == "ok"
    assert body["api_key_configured"] is True
    assert "secret-should-not-leak" not in resp.text


def test_analyze_success_with_pdf_upload(
    client: TestClient,
    fast_retry_settings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = FakeGenAIClient(
        [
            make_llm_response(
                candidate_name="Arun Kumar",
                score=72,
                skills=["Python", "Java", "JavaScript", "React", "SQL", "HTML", "CSS", "Git"],
                matched_skills=["Python", "SQL", "Git"],
                missing_skills=["Django", "Flask", "REST API", "Debugging", "Problem Solving"],
            )
        ]
    )
    monkeypatch.setattr(resume_details, "create_genai_client", lambda timeout_seconds=None: fake_client)

    pdf_bytes = (RESUMES_DIR / "resume_01.pdf").read_bytes()
    resp = client.post(
        "/analyze",
        files={"file": ("resume_01.pdf", pdf_bytes, "application/pdf")},
        data={"job_title": "Python Developer"},
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["candidate_name"] == "Arun Kumar"
    assert body["score"] == 72
    assert "Python" in body["matched_skills"]
    assert body["resume_details"]["skills"] == [
        "Python",
        "Java",
        "JavaScript",
        "React",
        "SQL",
        "HTML",
        "CSS",
        "Git",
    ]
    assert body["token_usage"]["total_tokens"] == 550
    assert body["estimated_cost_usd"] > 0
    assert len(fake_client.calls) == 1


def test_analyze_success_with_resume_text(
    client: TestClient,
    fast_retry_settings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = FakeGenAIClient([make_llm_response(candidate_name="Karthik S", score=90)])
    monkeypatch.setattr(resume_details, "create_genai_client", lambda timeout_seconds=None: fake_client)

    resp = client.post(
        "/analyze",
        data={
            "resume_text": "Karthik S | Senior Python Developer | Skills: Python, Django, Flask, REST API, Git",
            "job_description": "Looking for Python Developer with Django, Flask, REST API, SQL, Git.",
        },
    )

    assert resp.status_code == 200
    assert resp.json()["candidate_name"] == "Karthik S"
    assert resp.json()["score"] == 90


def test_analyze_invalid_json_then_success(
    client: TestClient,
    fast_retry_settings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = FakeGenAIClient(
        [
            SimpleNamespace(text="{invalid-json-response", usage_metadata=None),
            make_llm_response(candidate_name="Karthik S", score=91),
        ]
    )
    monkeypatch.setattr(resume_details, "create_genai_client", lambda timeout_seconds=None: fake_client)

    resp = client.post(
        "/analyze",
        data={
            "resume_text": (RESUMES_DIR / "resume_05.txt").read_text(encoding="utf-8"),
            "job_title": "Python Developer",
        },
    )

    assert resp.status_code == 200, resp.text
    assert resp.json()["score"] == 91
    assert len(fake_client.calls) == 2


def test_analyze_empty_file_returns_400(client: TestClient) -> None:
    resp_zero = client.post(
        "/analyze",
        files={"file": ("empty.txt", b"", "text/plain")},
        data={"job_title": "Python Developer"},
    )
    assert resp_zero.status_code == 400
    assert "empty" in resp_zero.json()["detail"].lower()

    empty_bytes = (TEST_INPUTS_DIR / "empty.txt").read_bytes()
    resp_sample = client.post(
        "/analyze",
        files={"file": ("empty.txt", empty_bytes, "text/plain")},
        data={"job_title": "Python Developer"},
    )
    assert resp_sample.status_code == 400


def test_analyze_whitespace_or_scanned_pdf_returns_400(client: TestClient) -> None:
    resp_ws = client.post(
        "/analyze",
        files={"file": ("blank.txt", b"   \n\t  ", "text/plain")},
        data={"job_title": "Python Developer"},
    )
    assert resp_ws.status_code == 400
    assert "no selectable text" in resp_ws.json()["detail"].lower()

    scanned_bytes = (RESUMES_DIR / "scanned.pdf").read_bytes()
    resp_scanned = client.post(
        "/analyze",
        files={"file": ("scanned.pdf", scanned_bytes, "application/pdf")},
        data={"job_title": "Python Developer"},
    )
    assert resp_scanned.status_code == 400


def test_analyze_wrong_file_type_returns_415(client: TestClient) -> None:
    bad_bytes = (TEST_INPUTS_DIR / "bad.docx").read_bytes()
    resp = client.post(
        "/analyze",
        files={"file": ("bad.docx", bad_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"job_title": "Python Developer"},
    )
    assert resp.status_code == 415
    assert "only .pdf and .txt" in resp.json()["detail"].lower()


def test_analyze_input_validation_errors(client: TestClient) -> None:
    resp_missing = client.post("/analyze", data={"job_title": "Python Developer"})
    assert resp_missing.status_code == 400

    resp_both = client.post(
        "/analyze",
        files={"file": ("resume.txt", b"Python developer", "text/plain")},
        data={"resume_text": "Python developer", "job_title": "Python Developer"},
    )
    assert resp_both.status_code == 400

    resp_no_job = client.post("/analyze", data={"resume_text": "Python developer"})
    assert resp_no_job.status_code == 400

    resp_bad_pdf = client.post(
        "/analyze",
        files={"file": ("corrupt.pdf", b"not a real pdf", "application/pdf")},
        data={"job_title": "Python Developer"},
    )
    assert resp_bad_pdf.status_code == 400


def test_analyze_size_and_token_limits(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    oversized_bytes = b"x" * (task2.MAX_FILE_SIZE_BYTES + 1)
    resp_file_big = client.post(
        "/analyze",
        files={"file": ("big.txt", oversized_bytes, "text/plain")},
        data={"job_title": "Python Developer"},
    )
    assert resp_file_big.status_code == 413

    monkeypatch.setattr(task2, "MAX_RESUME_TOKENS", 20)
    resp_tokens = client.post(
        "/analyze",
        data={
            "resume_text": "Python Django Flask REST API SQL Git " * 15,
            "job_title": "Python Developer",
        },
    )
    assert resp_tokens.status_code == 413
    assert "token limit" in resp_tokens.json()["detail"].lower()


def test_analyze_persistent_invalid_json_returns_502(
    client: TestClient,
    fast_retry_settings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = FakeGenAIClient(
        [
            SimpleNamespace(text="not json 1", usage_metadata=None),
            SimpleNamespace(text="not json 2", usage_metadata=None),
            SimpleNamespace(text="not json 3", usage_metadata=None),
        ]
    )
    monkeypatch.setattr(resume_details, "create_genai_client", lambda timeout_seconds=None: fake_client)

    resp = client.post(
        "/analyze",
        data={"resume_text": "Karthik S Python Developer", "job_title": "Python Developer"},
    )
    assert resp.status_code == 502
    assert len(fake_client.calls) == 3


def test_analyze_timeout_and_rate_limit_return_503(
    client: TestClient,
    fast_retry_settings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(task2, "LLM_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(task2, "LLM_MAX_RETRIES", 2)

    def slow_call(*args, **kwargs):
        time.sleep(0.2)
        return make_llm_response()

    monkeypatch.setattr(task2, "analyze_with_gemini", slow_call)
    resp_timeout = client.post(
        "/analyze",
        data={"resume_text": "Karthik S Python Developer", "job_title": "Python Developer"},
    )
    assert resp_timeout.status_code == 503

    def rate_limit_call(*args, **kwargs):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(task2, "analyze_with_gemini", rate_limit_call)
    resp_rate = client.post(
        "/analyze",
        data={"resume_text": "Karthik S Python Developer", "job_title": "Python Developer"},
    )
    assert resp_rate.status_code == 503


def test_analyze_missing_api_key_returns_503(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(task2, "get_api_key", lambda: None)
    resp = client.post(
        "/analyze",
        data={"resume_text": "Karthik S Python Developer", "job_title": "Python Developer"},
    )
    assert resp.status_code == 503


def test_failure_simulation_controls(
    client: TestClient,
    fast_retry_settings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(task2, "ENABLE_FAILURE_SIMULATION", False)
    resp_disabled = client.post(
        "/analyze",
        data={
            "resume_text": "Karthik S Python Developer",
            "job_title": "Python Developer",
            "failure_simulation": "timeout",
        },
    )
    assert resp_disabled.status_code == 403

    monkeypatch.setattr(task2, "ENABLE_FAILURE_SIMULATION", True)
    resp_invalid = client.post(
        "/analyze",
        data={
            "resume_text": "Karthik S Python Developer",
            "job_title": "Python Developer",
            "failure_simulation": "unknown",
        },
    )
    assert resp_invalid.status_code == 400

    resp_json_sim = client.post(
        "/analyze",
        data={
            "resume_text": "Karthik S Python Developer",
            "job_title": "Python Developer",
            "failure_simulation": "invalid_json",
        },
    )
    assert resp_json_sim.status_code == 502


def test_analyze_batch_mixed_results(
    client: TestClient,
    fast_retry_settings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        task2,
        "analyze_with_gemini",
        lambda *args, **kwargs: resume_details.AnalyzeResponse(
            candidate_name="Batch Candidate",
            score=80,
            matched_skills=["Python"],
            missing_skills=["Django"],
            reasoning="Good Python match.",
            resume_details=resume_details.ResumeData(
                candidate_name="Batch Candidate",
                email="Not provided",
                years_of_experience=3,
                skills=["Python"],
            ),
            keyword_match_score=12.5,
            token_usage=resume_details.TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150),
            estimated_cost_usd=0.00003,
        ),
    )

    resp = client.post(
        "/analyze-batch",
        files=[
            ("files", ("resume_05.txt", (RESUMES_DIR / "resume_05.txt").read_bytes(), "text/plain")),
            ("files", ("bad.docx", b"docx", "application/octet-stream")),
        ],
        data={
            "resume_texts": json.dumps(["Python SQL Developer with 2 years experience"]),
            "job_title": "Python Developer",
            "concurrency_limit": "2",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_resumes"] == 3
    assert body["succeeded"] == 2
    assert body["failed"] == 1
    assert body["total_token_usage"]["total_tokens"] == 300

    resp_empty = client.post("/analyze-batch", data={"job_title": "Python Developer"})
    assert resp_empty.status_code == 400


def test_task1_app_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    t1_client = TestClient(task1.app)
    assert t1_client.get("/health").status_code == 200

    fake_client = FakeGenAIClient([make_llm_response(candidate_name="Karthik S", score=85)])
    monkeypatch.setattr(task1, "get_api_key", lambda: "fake-key")
    monkeypatch.setattr(resume_details, "get_api_key", lambda: "fake-key")
    monkeypatch.setattr(resume_details, "create_genai_client", lambda timeout_seconds=None: fake_client)

    resp_ok = t1_client.post(
        "/analyze",
        data={"resume_text": "Karthik S Python Developer", "job_title": "Python Developer"},
    )
    assert resp_ok.status_code == 200
    assert resp_ok.json()["score"] == 85

    assert (
        t1_client.post(
            "/analyze",
            files={"file": ("empty.txt", b"", "text/plain")},
            data={"job_title": "Python Developer"},
        ).status_code
        == 400
    )
    assert (
        t1_client.post(
            "/analyze",
            files={"file": ("bad.docx", b"docx", "application/octet-stream")},
            data={"job_title": "Python Developer"},
        ).status_code
        == 415
    )
