# Check quantization uses the family source and skips variants already on disk.
# Run with python -m pytest tests/weight_quantization/test_quantize_family.py.

import src.weight_quantization.quantize_family as quantize
import src.weight_quantization.run_family_sweep as sweep


def test_quantize_family_uses_source_and_skips_existing(monkeypatch, tmp_path):
    monkeypatch.setattr(quantize, "family_configs",
                        lambda family: [config.with_overrides(project_root=tmp_path)
                                        for config in sweep.family_configs(family)])
    monkeypatch.setattr(sweep, "BASE", sweep.BASE.with_overrides(project_root=tmp_path))
    source, *variants = sweep.family_configs("llama")
    source.model_file.parent.mkdir(parents=True)
    source.model_file.touch()
    variants[0].model_file.touch()
    calls = []
    monkeypatch.setattr(quantize, "quantize_model", lambda *args, **kwargs: calls.append((args, kwargs)))
    quantize.quantize_family("llama")
    assert len(calls) == 5
    for (tool, src, out, recipe), kwargs in calls:
        assert src == source.model_file
        assert kwargs == {"pure": True}
    assert [args[3] for args, _ in calls] == ["Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
