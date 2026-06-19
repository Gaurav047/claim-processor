from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CODE_DIR = BASE_DIR / "code"
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_CSV = BASE_DIR / "output.csv"
EVALUATION_REPORT = Path(__file__).resolve().parent / "evaluation_report.md"

sys.path.insert(0, str(CODE_DIR))
import main as claim_main

EVALUATION_FIELDS = [
    "evidence_standard_met",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "severity",
]


def load_predictions() -> pd.DataFrame:
    return pd.read_csv(OUTPUT_CSV)


def load_expected() -> pd.DataFrame:
    return pd.read_csv(DATASET_DIR / "sample_claims.csv")


def load_user_history() -> pd.DataFrame:
    return pd.read_csv(DATASET_DIR / "user_history.csv")


def normalize_flags(flags: str) -> str:
    if pd.isna(flags) or not flags:
        return "none"
    flags_list = sorted(flag.strip() for flag in str(flags).split(";") if flag.strip())
    return ";".join(flags_list) if flags_list else "none"


def load_sample_inputs() -> pd.DataFrame:
    expected = load_expected()
    return expected[["user_id", "image_paths", "user_claim", "claim_object"]].copy()


def predict_sample() -> pd.DataFrame:
    sample_inputs = load_sample_inputs()
    user_history = load_user_history()
    predicted_rows = [
        claim_main.process_claim_row(row.to_dict(), user_history)
        for _, row in sample_inputs.iterrows()
    ]
    return pd.DataFrame(predicted_rows)


def count_image_paths(csv_path: Path) -> int:
    df = pd.read_csv(csv_path)
    return df["image_paths"].fillna("").apply(lambda value: len([p for p in str(value).split(";") if p.strip()])).sum()


def run_evaluation() -> dict[str, float]:
    expected = load_expected()
    predictions = predict_sample()
    merged = expected.merge(predictions, on=["user_id", "image_paths", "user_claim", "claim_object"], suffixes=("_expected", "_predicted"))

    compare_fields = [col for col in expected.columns if col not in ["user_id", "image_paths", "user_claim", "claim_object"]]
    exact_matches = 0
    for _, row in merged.iterrows():
        match = True
        for field in compare_fields:
            expected_value = normalize_flags(row[f"{field}_expected"]) if field == "risk_flags" else str(row[f"{field}_expected"]).lower()
            predicted_value = normalize_flags(row[f"{field}_predicted"]) if field == "risk_flags" else str(row[f"{field}_predicted"]).lower()
            if expected_value != predicted_value:
                match = False
                break
        if match:
            exact_matches += 1
    total = len(merged)

    metrics: dict[str, float] = {"exact_match_rate": exact_matches / total if total else 0.0}
    for field in EVALUATION_FIELDS:
        expected_field = merged[f"{field}_expected"].apply(normalize_flags if field == "risk_flags" else lambda value: str(value).lower())
        predicted_field = merged[f"{field}_predicted"].apply(normalize_flags if field == "risk_flags" else lambda value: str(value).lower())
        metrics[f"{field}_accuracy"] = (expected_field == predicted_field).mean() if total else 0.0
    metrics["samples_evaluated"] = total
    metrics["prediction_rows"] = len(predictions)
    metrics["sample_image_count"] = count_image_paths(DATASET_DIR / "sample_claims.csv")
    metrics["test_image_count"] = count_image_paths(DATASET_DIR / "claims.csv")
    return metrics


def write_report(metrics: dict[str, float]) -> None:
    with open(EVALUATION_REPORT, "w", encoding="utf-8") as handle:
        handle.write("# Evaluation Report\n\n")
        handle.write("## Summary\n\n")
        handle.write(f"- Sample rows evaluated: {metrics['samples_evaluated']}\n")
        handle.write(f"- Prediction rows: {metrics['prediction_rows']}\n")
        handle.write(f"- Exact match rate: {metrics['exact_match_rate']:.2%}\n")
        for field in EVALUATION_FIELDS:
            handle.write(f"- {field} accuracy: {metrics[f'{field}_accuracy']:.2%}\n")
        handle.write("\n## Operational analysis\n\n")
        handle.write("- Model calls: 0 (rule-based pipeline)\n")
        handle.write("- Token usage: 0 (no external LLM calls)\n")
        handle.write(f"- Sample image count: {metrics['sample_image_count']}\n")
        handle.write(f"- Test image count: {metrics['test_image_count']}\n")
        handle.write("- Cost: negligible, purely local CPU processing\n")
        handle.write("- Latency: sub-second per claim on modern hardware; full dataset should complete in under a few seconds.\n")
        handle.write("- TPM/RPM: not applicable for local rule-based processing.\n")
        handle.write("- Strategy: deterministic claim parsing, keyword extraction, and rule-based evaluation.\n")

    print(f"Wrote evaluation report to {EVALUATION_REPORT}")


if __name__ == "__main__":
    metrics = run_evaluation()
    write_report(metrics)
    print(metrics)
