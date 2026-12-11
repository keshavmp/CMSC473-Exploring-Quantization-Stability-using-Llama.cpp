# Check prompt selection without downloading benchmark datasets.
# Run with python -m pytest tests/kv_layer_sensitivity/local_reconstruction/test_run_kv_layer_sensitivity.py.
from unittest.mock import Mock

from src.kv_layer_sensitivity.local_reconstruction import run_kv_layer_sensitivity as runner


def test_prompt_loader_prefers_test_split_and_limits_documents(monkeypatch):
    task = Mock()
    task.has_test_docs.return_value = True
    task.test_docs.return_value = ["first", "second"]
    task.doc_to_text.side_effect = lambda doc: f"Question: {doc}"
    monkeypatch.setattr(runner, "TaskManager", Mock())
    monkeypatch.setattr(runner, "get_task_dict", Mock(return_value={"arc_easy": task}))

    assert runner.load_prompts("arc_easy", 1) == ["Question: first"]
    task.validation_docs.assert_not_called()
    task.set_config.assert_called_once_with(key="num_fewshot", value=0)
