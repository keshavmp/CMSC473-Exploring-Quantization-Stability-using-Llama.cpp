# Check which models the quality-size report counts as non-dominated.
# Run with python -m pytest tests/importance_matrix/chat_evaluation/test_research.py.
import pandas as pd

from src.importance_matrix.chat_evaluation.research import compare


def test_comparison_report_counts_the_pareto_models(tmp_path):
    scores = tmp_path / "scores.csv"
    pd.DataFrame(
        [("bf16", 100, 90, 90, 90), ("uniform-q4", 40, 80, 80, 80),
         ("math-q4", 50, 70, 70, 70)],
        columns=["model", "size_mib", "gsm8k_strict", "ifeval_strict", "mmlu_generative"],
    ).to_csv(scores, index=False)

    compare(tmp_path, scores)

    saved = pd.read_csv(tmp_path / "quality_size_comparison.csv")
    assert saved.pareto.tolist() == [True, True, False]
    assert "non-dominated on quality/size: 2" in (tmp_path / "MODEL_COMPARISON.md").read_text(encoding="utf-8")
