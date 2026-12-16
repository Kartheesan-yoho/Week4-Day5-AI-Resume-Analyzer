"""Golden-set skill extraction and 2-run score consistency evaluation."""

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import resume_details  # noqa: E402

GOLDEN_PATH = PROJECT_ROOT / "eval" / "golden_set.json"
RESUMES_DIR = PROJECT_ROOT / "resumes"


SKILL_ALIASES = {
    "restapis": "restapi",
    "restfulapis": "restapi",
    "restfulapi": "restapi",
    "uiux": "uiuxdesign",
    "uiuxdesigner": "uiuxdesign",
    "requirementsgathering": "requirementgathering",
    "classificationmodels": "classification",
}


def canonical_skill(skill: str) -> str:
    """Normalize a skill label for fair precision/recall comparison."""
    cleaned = re.sub(r"[^a-z0-9+#.]", "", skill.lower())
    return SKILL_ALIASES.get(cleaned, cleaned)


def compute_skill_metrics(
    predicted: list[str],
    expected: list[str],
) -> dict[str, Any]:
    """Compute precision, recall, F1, false positives, and false negatives."""
    pred_map = {canonical_skill(s): s for s in predicted if s.strip()}
    exp_map = {canonical_skill(s): s for s in expected if s.strip()}

    pred_keys = set(pred_map)
    exp_keys = set(exp_map)
    tp = len(pred_keys & exp_keys)

    precision = tp / len(pred_keys) if pred_keys else 0.0
    recall = tp / len(exp_keys) if exp_keys else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    extra = [pred_map[k] for k in sorted(pred_keys - exp_keys)]
    missed = [exp_map[k] for k in sorted(exp_keys - pred_keys)]
    return {
        "tp": tp,
        "pred_count": len(pred_keys),
        "exp_count": len(exp_keys),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "extra_skills": extra,
        "missed_skills": missed,
    }


def evaluate_golden_set(tag: str) -> dict[str, Any]:
    """Run two passes over the 8-resume golden set and compute metrics."""
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []

    total_tp = 0
    total_pred = 0
    total_exp = 0
    field_hits = 0
    total_fields = 0

    for item in golden:
        filename = item["filename"]
        resume_path = RESUMES_DIR / filename
        raw_bytes = resume_path.read_bytes()
        resume_text = resume_details.read_resume_bytes(filename, raw_bytes).strip()

        job_title, job_desc, req_skills = resume_details.resolve_job_details(
            None, item["target_job_title"]
        )

        def run_with_retry():
            for attempt in range(3):
                try:
                    return resume_details.analyze_with_gemini(
                        resume_text=resume_text,
                        job_title=job_title,
                        job_description=job_desc,
                        required_skills=req_skills,
                        timeout_seconds=30,
                    )
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(1.5 * (attempt + 1))

        run1 = run_with_retry()
        run2 = run_with_retry()

        skill_metrics = compute_skill_metrics(
            run1.resume_details.skills,
            item["expected_skills"],
        )
        total_tp += skill_metrics["tp"]
        total_pred += skill_metrics["pred_count"]
        total_exp += skill_metrics["exp_count"]

        name_ok = (
            run1.resume_details.candidate_name.strip().lower()
            == item["candidate_name"].strip().lower()
        )
        email_ok = (
            run1.resume_details.email.strip().lower()
            == item["email"].strip().lower()
        )
        yoe_ok = run1.resume_details.years_of_experience == item["years_of_experience"]
        field_hits += int(name_ok) + int(email_ok) + int(yoe_ok)
        total_fields += 3

        score_diff = abs(run1.score - run2.score)
        rows.append(
            {
                "filename": filename,
                "candidate_name": item["candidate_name"],
                "target_job_title": item["target_job_title"],
                "predicted_skills": run1.resume_details.skills,
                "expected_skills": item["expected_skills"],
                "precision": skill_metrics["precision"],
                "recall": skill_metrics["recall"],
                "f1": skill_metrics["f1"],
                "extra_skills": skill_metrics["extra_skills"],
                "missed_skills": skill_metrics["missed_skills"],
                "name_ok": name_ok,
                "email_ok": email_ok,
                "yoe_ok": yoe_ok,
                "predicted_yoe": run1.resume_details.years_of_experience,
                "expected_yoe": item["years_of_experience"],
                "score_run1": run1.score,
                "score_run2": run2.score,
                "score_diff": score_diff,
                "reasoning_run1": run1.reasoning,
            }
        )

    micro_precision = round(total_tp / total_pred, 4) if total_pred else 0.0
    micro_recall = round(total_tp / total_exp, 4) if total_exp else 0.0
    micro_f1 = (
        round(2 * micro_precision * micro_recall / (micro_precision + micro_recall), 4)
        if (micro_precision + micro_recall)
        else 0.0
    )
    macro_precision = round(sum(r["precision"] for r in rows) / len(rows), 4)
    macro_recall = round(sum(r["recall"] for r in rows) / len(rows), 4)
    field_accuracy = round(field_hits / total_fields, 4) if total_fields else 0.0
    avg_score_diff = round(sum(r["score_diff"] for r in rows) / len(rows), 4)

    summary = {
        "tag": tag,
        "model": resume_details.MODEL,
        "num_resumes": len(rows),
        "skill_precision_micro": micro_precision,
        "skill_recall_micro": micro_recall,
        "skill_f1_micro": micro_f1,
        "skill_precision_macro": macro_precision,
        "skill_recall_macro": macro_recall,
        "metadata_field_accuracy": field_accuracy,
        "avg_score_diff_2_runs": avg_score_diff,
        "results": rows,
    }

    out_path = PROJECT_ROOT / "eval" / f"results_{tag}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def print_report(summary: dict[str, Any]) -> None:
    """Print a concise tabular evaluation report."""
    print(f"\n=== Evaluation Report ({summary['tag']} | model={summary['model']}) ===")
    print(f"Resumes evaluated      : {summary['num_resumes']}")
    print(f"Skill Precision (micro): {summary['skill_precision_micro']:.4f}")
    print(f"Skill Recall    (micro): {summary['skill_recall_micro']:.4f}")
    print(f"Skill F1        (micro): {summary['skill_f1_micro']:.4f}")
    print(f"Skill Precision (macro): {summary['skill_precision_macro']:.4f}")
    print(f"Skill Recall    (macro): {summary['skill_recall_macro']:.4f}")
    print(f"Field Extraction Acc   : {summary['metadata_field_accuracy']:.4f}")
    print(f"Avg Score Diff (2 runs): {summary['avg_score_diff_2_runs']:.4f}\n")

    print(
        f"{'File':<15} {'Prec':>6} {'Rec':>6} {'S1':>4} {'S2':>4} {'Diff':>5}  Missed / Extra"
    )
    print("-" * 80)
    for row in summary["results"]:
        notes = []
        if row["missed_skills"]:
            notes.append(f"missed={row['missed_skills']}")
        if row["extra_skills"]:
            notes.append(f"extra={row['extra_skills']}")
        if not row["yoe_ok"]:
            notes.append(f"yoe={row['predicted_yoe']}!={row['expected_yoe']}")
        print(
            f"{row['filename']:<15} {row['precision']:>6.2f} {row['recall']:>6.2f} "
            f"{row['score_run1']:>4d} {row['score_run2']:>4d} {row['score_diff']:>5d}  "
            + ("; ".join(notes) if notes else "OK")
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AI Resume Analyzer on golden set.")
    parser.add_argument("--tag", default="current", help="Tag for saved results JSON.")
    args = parser.parse_args()
    summary = evaluate_golden_set(args.tag)
    print_report(summary)


if __name__ == "__main__":
    main()
