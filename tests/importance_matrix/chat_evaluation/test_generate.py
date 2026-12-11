# Check the calibration command uses the requested input and output paths.
# Run with python -m pytest tests/importance_matrix/chat_evaluation/test_generate.py.
import sys
from unittest.mock import Mock

from src.importance_matrix.chat_evaluation import generate


def test_generate_builds_calibration_command(monkeypatch, tmp_path):
    source, text, output = (tmp_path / name for name in ("model.gguf", "chat.txt", "matrix.gguf"))
    source.touch()
    text.touch()
    launch = Mock(side_effect=lambda *args, **kwargs: output.write_bytes(b"matrix"))
    monkeypatch.setattr(generate, "executable", lambda *args: tmp_path / "llama-imatrix")
    monkeypatch.setattr(generate.subprocess, "run", launch)
    monkeypatch.setattr(sys, "argv", [
        "generate", "--domain", "chat", "--source", str(source), "--input", str(text),
        "--output", str(output), "--threads", "2",
    ])

    generate.main()

    launch.assert_called_once_with([
        str(tmp_path / "llama-imatrix"), "-m", str(source), "-f", str(text),
        "-o", str(output), "--threads", "2", "--no-ppl",
    ], check=True)
