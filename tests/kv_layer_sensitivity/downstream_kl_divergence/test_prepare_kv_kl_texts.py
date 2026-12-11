# Check prompt order and validation when preparing the KL input text.
# Run with python -m pytest tests/kv_layer_sensitivity/downstream_kl_divergence/test_prepare_kv_kl_texts.py.
import pytest

from src.kv_layer_sensitivity.downstream_kl_divergence import prepare_kv_kl_texts as prepare


@pytest.fixture
def prompt_dirs(monkeypatch, tmp_path):
    workloads = tmp_path / "workloads"
    outputs = tmp_path / "texts"
    monkeypatch.setattr(prepare, "WORKLOAD_DIR", workloads)
    monkeypatch.setattr(prepare, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(prepare, "TASKS", ["arc"])
    monkeypatch.setattr(prepare, "EXPECTED_SAMPLES", 2)
    return workloads, outputs


def test_prompts_are_sorted_and_separated_by_blank_lines(prompt_dirs):
    workloads, outputs = prompt_dirs
    for sample, prompt in ((1, "second"), (0, " first ")):
        folder = workloads / "arc" / f"sample_{sample:03}"
        folder.mkdir(parents=True)
        (folder / "prompt.txt").write_text(prompt, encoding="utf-8")

    prepare.prepare_phase5a_texts()

    assert (outputs / "arc.txt").read_text(encoding="utf-8") == "first\n\nsecond\n"


def test_incomplete_workload_is_rejected(prompt_dirs):
    with pytest.raises(ValueError, match="expected 2 prompts"):
        prepare.prepare_phase5a_texts()
