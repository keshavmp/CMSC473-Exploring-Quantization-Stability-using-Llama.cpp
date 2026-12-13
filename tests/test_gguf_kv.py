# Check generation, retry handling, and unsupported likelihood scoring.
# Run with python -m pytest tests/test_gguf_kv.py.

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from requests.exceptions import RequestException
from lm_eval.api import registry


@pytest.fixture
def model(monkeypatch):
    # Prevent duplicate GGUF model registration.
    monkeypatch.setattr(
        registry, "register_model", lambda *names: lambda cls: cls
    )

    path = Path(__file__).resolve().parents[1] / "src" / "gguf_kv.py"
    spec = importlib.util.spec_from_file_location("gguf_kv_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with module.GGUFLM(base_url="http://localhost:8080") as instance:
        yield instance


def test_generation_request_and_response(monkeypatch, model):
    post = Mock(return_value={"choices": [{"text": " Answer "}]})
    monkeypatch.setattr(model, "_post", post)

    result = model._generate_one(
        ("Question", {"until": ["END"], "max_gen_toks": 32})
    )

    assert result == "Answer"
    post.assert_called_once_with(
        "v1/completions",
        {
            "prompt": "Question",
            "temperature": 0.0,
            "max_tokens": 32,
            "stop": ["END"],
        },
    )


def test_invalid_response(monkeypatch, model):
    monkeypatch.setattr(
        model, "_post", Mock(return_value={"choices": []})
    )

    with pytest.raises(RuntimeError, match="Invalid completion response"):
        model._generate_one(("Question", {}))


def test_http_retry(monkeypatch, model):
    response = {"choices": [{"text": "Answer"}]}
    post = Mock(side_effect=[RequestException("Failure"), response])
    monkeypatch.setattr(model, "_post", post)

    assert model.gguf_completion("Question", delay=0) == response
    assert post.call_count == 2


def test_exhausted_retries(monkeypatch, model):
    post = Mock(side_effect=RequestException("Failure"))
    monkeypatch.setattr(model, "_post", post)

    with pytest.raises(RuntimeError, match="after 3 retries"):
        model.gguf_completion("Question", delay=0)

    assert post.call_count == 3


def test_loglikelihood_is_disabled(model):
    request = SimpleNamespace(args=("Question", "Answer"))

    with pytest.raises(RuntimeError, match="loglikelihood"):
        model.loglikelihood([request])


def test_continuation_scoring_is_disabled(model):
    with pytest.raises(NotImplementedError):
        model.score_continuation("Question", "Answer")