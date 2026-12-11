# Check that the quantization manifest records calibrated and control runs.
# Run with python -m pytest tests/importance_matrix/chat_evaluation/test_quantize_runs.py.
import csv

from src.importance_matrix.chat_evaluation.quantize_runs import write_manifest


def test_manifest_keeps_the_matching_recipe_and_distinguishes_calibration(tmp_path):
    path = tmp_path / "runs.csv"
    write_manifest(path, [
        {"run": "uniform_q4", "calibration": "none", "precision": "Q4_K_M", "status": "ok"},
        {"run": "chat_q4_imatrix", "calibration": "chat", "precision": "Q4_K_M",
         "imatrix": "chat.imatrix.gguf", "status": "ok"},
    ])

    with path.open(encoding="utf-8", newline="") as stream:
        control, calibrated = csv.DictReader(stream)
    assert control["precision"] == calibrated["precision"] == "Q4_K_M"
    assert control["imatrix"] == ""
    assert calibrated["imatrix"] == "chat.imatrix.gguf"
