# Check accuracy losses and compression ratios against the BF16 baseline.
# Run with python -m pytest tests/importance_matrix/chat_evaluation/test_reports.py.

import pandas as pd
import pytest

from src.importance_matrix.chat_evaluation.reports import build_reports


def test_report_baseline_delta(tmp_path):
    frame = pd.DataFrame([
        {"model": "bf16", "size_mib": 2200, "gsm8k_strict": 80, "ifeval_strict": 70, "mmlu_generative": 60},
        {"model": "uniform-q4", "size_mib": 770, "gsm8k_strict": 70, "ifeval_strict": 65, "mmlu_generative": 50},
    ])

    build_reports(frame, tmp_path)

    saved = pd.read_csv(tmp_path / "accuracy_retention.csv")
    assert saved.loc[1, "gsm8k_strict_drop_pp"] == 10
    assert saved.loc[1, "compression_ratio"] == pytest.approx(2200 / 770)
    assert not (tmp_path / "benchmark_accuracy.png").exists()
