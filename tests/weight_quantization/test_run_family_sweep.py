# Check family sweep plans and how interrupted sweeps resume.
# Run with python -m pytest tests/weight_quantization/test_run_family_sweep.py.

import pytest

import src.weight_quantization.run_family_sweep as sweep


@pytest.mark.parametrize("family", list(sweep.FAMILIES))
def test_family_configs_use_shared_directories(family):
    configs = sweep.family_configs(family)
    assert [config.name for config in configs] == [
        "BF16-pure-sweep", "pure-q2-sweep", "pure-q3-sweep", "pure-q4-sweep",
        "pure-q5-sweep", "pure-q6-sweep", "pure-q8-sweep",
    ]
    for config in configs:
        assert config.run_dir.is_relative_to(sweep.PROJECT_ROOT / "results")
        assert config.model_file.is_relative_to(sweep.PROJECT_ROOT / "models" / family)
        assert config.source_model == configs[0].model_file
        assert config.task_sample_caps == {"gsm8k": 100, "ifeval": 50, "hellaswag": 200}
        assert config.gpu_layers == "0"
        assert config.kl_enabled
    assert all(config.pure_quantization for config in configs[1:])
    assert configs[0].hf_repo == sweep.FAMILIES[family]["hf_repo"]
    model = sweep.FAMILIES[family]["model"]
    assert [config.model_file.name for config in configs[1:]] == [
        f"{model}-pure-{recipe}.gguf" for recipe in sweep.PURE_QUANT_TYPES.values()
    ]


def run_main(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["run_family_sweep", *argv])
    monkeypatch.setattr(sweep, "check_models", lambda families: None)
    runs = []
    monkeypatch.setattr(sweep, "run_experiments", lambda configs: runs.extend(configs) or [])
    sweep.main()
    return runs


def test_families_run_in_requested_order(monkeypatch):
    runs = run_main(monkeypatch, "--family", "gemma", "qwen")
    assert len(runs) == 14
    assert {config.experiment for config in runs[:7]} == {"Gemma_Pure_Sweep"}
    assert {config.experiment for config in runs[7:]} == {"Qwen_Pure_Sweep"}


def test_limit_uses_separate_folders_and_skips_kl(monkeypatch):
    runs = run_main(monkeypatch, "--family", "qwen", "--limit", "3")
    for config in runs:
        assert config.name.endswith("-limit3")
        assert config.experiment == "Qwen_Pure_Sweep-limit3"
        assert config.task_sample_caps == {"gsm8k": 3, "ifeval": 3, "hellaswag": 3}
        assert config.kl_enabled is False


def test_resume_skips_finished_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(sweep, "BASE", sweep.BASE.with_overrides(project_root=tmp_path))
    finished, partial = sweep.family_configs("qwen")[:2]
    for config in (finished, partial):
        config.run_dir.mkdir(parents=True)
        (config.run_dir / "metrics.json").write_text("{}")
    (finished.run_dir / "kl.json").write_text("{}")
    runs = run_main(monkeypatch, "--family", "qwen", "--resume")
    assert [config.name for config in runs][:1] == ["pure-q2-sweep"]
    assert len(runs) == 6


def test_missing_variant_points_to_quantize_family(monkeypatch, tmp_path):
    monkeypatch.setattr(sweep, "BASE", sweep.BASE.with_overrides(project_root=tmp_path))
    monkeypatch.setattr(sweep, "check_tools", lambda: None)
    source = sweep.family_configs("gemma")[0].model_file
    source.parent.mkdir(parents=True)
    source.touch()
    with pytest.raises(SystemExit, match="src.weight_quantization.quantize_family --family gemma"):
        sweep.check_models(["gemma"])
