# Check that the chat runner removes its server process when evaluation fails.
# Run with python -m pytest tests/importance_matrix/chat_evaluation/test_chat_server.py.
from unittest.mock import Mock

import pytest

from src.importance_matrix.chat_evaluation import server


def test_managed_server_terminates_after_caller_error(monkeypatch, tmp_path):
    model, binary = tmp_path / "model.gguf", tmp_path / "llama-server"
    model.touch()
    binary.touch()
    process = Mock()
    process.poll.return_value = None
    healthy = Mock(ok=True)
    healthy.json.return_value = {"status": "ok"}
    monkeypatch.setattr(server.requests, "get", Mock(side_effect=[server.requests.ConnectionError(), healthy]))
    monkeypatch.setattr(server.subprocess, "Popen", Mock(return_value=process))

    with pytest.raises(ValueError, match="evaluation failed"):
        with server.managed_server(model, binary, 8081, 2, 4096, 0, tmp_path / "server.log") as url:
            assert url == "http://127.0.0.1:8081"
            raise ValueError("evaluation failed")

    process.terminate.assert_called_once_with()
    process.wait.assert_called_once_with(timeout=15)
