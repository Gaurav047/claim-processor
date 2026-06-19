# Evaluation Report

## Summary

- Sample rows evaluated: 20
- Prediction rows: 20
- Exact match rate: 0.00%
- evidence_standard_met accuracy: 90.00%
- risk_flags accuracy: 65.00%
- issue_type accuracy: 75.00%
- object_part accuracy: 85.00%
- claim_status accuracy: 95.00%
- severity accuracy: 80.00%

## Operational analysis

- Model calls: 0 (rule-based pipeline)
- Token usage: 0 (no external LLM calls)
- Sample image count: 29
- Test image count: 82
- Cost: negligible, purely local CPU processing
- Latency: sub-second per claim on modern hardware; full dataset should complete in under a few seconds.
- TPM/RPM: not applicable for local rule-based processing.
- Strategy: deterministic claim parsing, keyword extraction, and rule-based evaluation.
