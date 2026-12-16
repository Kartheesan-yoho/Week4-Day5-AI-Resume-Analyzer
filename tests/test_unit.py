import json
from types import SimpleNamespace

import pytest

import resume_details
import task2


def test_normalise_and_keyword_score() -> None:
    assert resume_details.normalise_skill("C++") == "c++"
    assert resume_details.normalise_skill("Power BI") == "powerbi"
    assert resume_details.keyword_score(["Python", "Power BI", "SQL"], []) is None
    assert resume_details.keyword_score(["Python", "SQL"], ["Python", "Django", "SQL", "Git"]) == 50.0


def test_normalize_resume_variants() -> None:
    nested = {
        "result": [
            {
                "candidate_name": "Arun",
                "skills": "Python, SQL; Git",
                "years_of_experience": 3,
                "education": "B.Tech CS",
                "experience": "3 years dev",
            }
        ]
    }
    normalized = resume_details.normalize_resume(nested)
    assert normalized is not None
    assert normalized["skills"] == ["Python", "SQL", "Git"]
    assert normalized["education"] == ["B.Tech CS"]
    assert normalized["experience"] == ["3 years dev"]

    assert resume_details.normalize_resume("not-a-dict") is None
    assert resume_details.normalize_resume([{"a": 1}, {"b": 2}]) is None
    assert resume_details.normalize_resume({"candidate_name": "X", "skills": []}) is None


def test_parse_analysis_json_list_and_invalid() -> None:
    payload = [
        {
            "candidate_name": "Priya",
            "skills": ["Python", "SQL"],
            "years_of_experience": 2,
            "score": 80,
            "matched_skills": ["Python", "SQL"],
            "missing_skills": ["Tableau"],
            "reasoning": "Good match.",
        }
    ]
    parsed = resume_details.parse_analysis_json(json.dumps(payload))
    assert parsed.candidate_name == "Priya"
    assert parsed.score == 80

    with pytest.raises(ValueError):
        resume_details.parse_analysis_json('"just a string"')


def test_resolve_job_details_and_cost() -> None:
    title, desc, skills = resume_details.resolve_job_details(None, "Data Analyst")
    assert title == "Data Analyst"
    assert "Pandas" in skills
    assert "Data Analyst" in desc

    custom_title, custom_desc, custom_skills = resume_details.resolve_job_details(
        "Need ML engineer", None
    )
    assert custom_title == "Custom Role"
    assert custom_desc == "Need ML engineer"
    assert custom_skills == []

    with pytest.raises(ValueError):
        resume_details.resolve_job_details("", "Unknown Role")

    usage, cost = resume_details.extract_token_usage(
        SimpleNamespace(prompt_token_count=1000, candidates_token_count=500, total_token_count=1500)
    )
    assert usage.total_tokens == 1500
    assert cost == 0.0003


def test_parse_batch_texts_and_estimate_tokens() -> None:
    parsed = task2.parse_batch_texts(['["Resume A", "Resume B"]', "  ", "Resume C"])
    assert parsed == ["Resume A", "Resume B", "Resume C"]
    assert task2.estimate_token_count("Python Developer") > 0
