"""Compare baseline and improved evaluation result JSON files."""

import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent


def main() -> None:
    baseline = json.loads((EVAL_DIR / "results_baseline.json").read_text(encoding="utf-8"))
    improved = json.loads((EVAL_DIR / "results_improved.json").read_text(encoding="utf-8"))

    metrics = [
        ("Skill Precision (micro)", "skill_precision_micro"),
        ("Skill Recall (micro)", "skill_recall_micro"),
        ("Skill F1 (micro)", "skill_f1_micro"),
        ("Skill Precision (macro)", "skill_precision_macro"),
        ("Skill Recall (macro)", "skill_recall_macro"),
        ("Metadata Field Accuracy", "metadata_field_accuracy"),
        ("Avg Score Diff (2 runs)", "avg_score_diff_2_runs"),
    ]

    print("| Metric | Baseline (v1) | Improved (v2) | Delta |")
    print("| --- | ---: | ---: | ---: |")
    for label, key in metrics:
        b = baseline[key]
        i = improved[key]
        delta = i - b
        sign = "+" if delta > 0 else ""
        print(f"| {label} | {b:.4f} | {i:.4f} | {sign}{delta:.4f} |")


if __name__ == "__main__":
    main()
