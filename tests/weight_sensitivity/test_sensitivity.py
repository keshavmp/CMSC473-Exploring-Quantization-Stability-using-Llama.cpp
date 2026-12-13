import csv
import json
import re
from types import SimpleNamespace

import pytest

pytest.importorskip("gguf")  # sensitivity imports the GGUF reader at module level
from src.weight_sensitivity import sensitivity as sens
from src.config import Config

DOMAINS = ("chat", "math", "code")
ALL_NAMES = [f"blk.{b}.{t}.weight" for b in range(sens.BLOCKS) for t in sens.TENSOR_TYPES]


def job_args(**overrides):
    """The parsed command line build_jobs expects, with every pair, block and tensor type selected."""
    values = dict(sweep="both", backgrounds=None, levels=None, blocks=list(range(sens.BLOCKS)),
                  drill_blocks=[1], tensor_types=list(sens.TENSOR_TYPES))
    values.update(overrides)
    return SimpleNamespace(**values)


def matches(job):
    """The tensor names a job's first --tensor-type override selects (llama-quantize searches the name)."""
    pattern = job[5][0].split("=")[0]
    return [name for name in ALL_NAMES if re.search(pattern, name)]


class FakeTensor:
    """A GGUF tensor as the reader reports it: a name, a shape and a quantization type."""

    def __init__(self, name, shape, kind):
        self.name, self.shape, self.tensor_type = name, shape, SimpleNamespace(name=kind)


def fake_model(background, target, hit=lambda block, tensor_type: False, embedding=None):
    """Tensors of a 16-block model: `target` where hit(block, type) is true, `background` everywhere else."""
    tensors = [FakeTensor("token_embd.weight", (8, 8), embedding or sens.GGML_NAME[background]),
               FakeTensor("output_norm.weight", (8,), "F32")]
    for block in range(sens.BLOCKS):
        tensors.append(FakeTensor(f"blk.{block}.attn_norm.weight", (8,), "F32"))
        for tensor_type in sens.TENSOR_TYPES:
            kind = sens.GGML_NAME[target if hit(block, tensor_type) else background]
            tensors.append(FakeTensor(f"blk.{block}.{tensor_type}.weight", (8, 8), kind))
    return tensors


def install_reader(monkeypatch, tensors):
    monkeypatch.setattr(sens, "GGUFReader", lambda path: SimpleNamespace(tensors=tensors))


def use_config(monkeypatch, tmp_path):
    """Point the module's CFG at a temporary project folder."""
    config = Config(project_root=tmp_path, experiment="T", source_model=tmp_path / "Llama-BF16.gguf",
                    kl_enabled=True, kl_chunks=4)
    monkeypatch.setattr(sens, "CFG", config)
    return config


# --- build_jobs -------------------------------------------------------------------------------------------

def test_full_sweep_is_230_variants():
    assert len(list(sens.build_jobs(job_args()))) == 230


def test_block_tensor_and_drill_sweeps_are_separate():
    counts = {sweep: len(list(sens.build_jobs(job_args(sweep=sweep)))) for sweep in ("block", "tensor", "drill")}
    assert counts == {"block": 160, "tensor": 70, "drill": 70}
    kinds = {job[3] for job in sens.build_jobs(job_args(sweep="block"))}
    assert kinds == {"block"}


def test_job_names_are_unique():
    names = [job[0] for job in sens.build_jobs(job_args())]
    assert len(names) == len(set(names))


def test_pair_filters_select_background_and_target():
    jobs = list(sens.build_jobs(job_args(backgrounds=["q8_0"], levels=["q4_k"])))
    assert len(jobs) == 16 + 7
    assert {(job[1], job[2]) for job in jobs} == {("q8_0", "q4_k")}


@pytest.mark.parametrize("block", range(sens.BLOCKS))
def test_block_override_matches_only_its_own_block(block):
    job = next(sens.build_jobs(job_args(sweep="block", backgrounds=["q8_0"], levels=["q4_k"], blocks=[block])))
    assert matches(job) == [f"blk.{block}.{t}.weight" for t in sens.TENSOR_TYPES]  # blk.1 must not hit blk.10


@pytest.mark.parametrize("tensor_type", sens.TENSOR_TYPES)
def test_tensor_override_matches_one_type_in_every_block(tensor_type):
    job = next(sens.build_jobs(job_args(sweep="tensor", backgrounds=["q8_0"], levels=["q4_k"],
                                        tensor_types=[tensor_type])))
    assert matches(job) == [f"blk.{b}.{tensor_type}.weight" for b in range(sens.BLOCKS)]


def test_drill_override_matches_a_single_tensor():
    job = next(sens.build_jobs(job_args(sweep="drill", backgrounds=["q8_0"], levels=["q2_k"],
                                        drill_blocks=[1], tensor_types=["ffn_down"])))
    assert matches(job) == ["blk.1.ffn_down.weight"]
    assert job[4] == (1, "ffn_down")


def test_bf16_background_pins_other_weights_after_the_target():
    jobs = list(sens.build_jobs(job_args(backgrounds=["bf16"])))
    assert all(job[5][-1] == r"\.weight=BF16" for job in jobs)
    assert all(job[5][0].endswith(f"={sens.GGML_NAME[job[2]]}") for job in jobs)  # first match wins


def test_other_backgrounds_have_no_pin():
    jobs = list(sens.build_jobs(job_args(backgrounds=["q8_0", "q6_k", "q4_k", "q3_k"])))
    assert all(len(job[5]) == 1 for job in jobs)


def test_overrides_use_gguf_type_names():
    job = next(sens.build_jobs(job_args(backgrounds=["q6_k"], levels=["q4_k"])))
    assert job[5][0].endswith("=Q4_K")


def test_bf16_variants_use_the_q8_recipe_and_the_others_their_own():
    assert sens.VARIANT_RECIPE["bf16"] == "Q8_0"
    assert {k: v for k, v in sens.VARIANT_RECIPE.items() if k != "bf16"} == {k: v for k, v in sens.FTYPE.items() if k != "bf16"}


def test_every_pair_has_a_recipe_and_a_gguf_type_name():
    for background, target in sens.PAIRS:
        assert background in sens.FTYPE and background in sens.GGML_NAME
        assert target in sens.FTYPE and target in sens.GGML_NAME


# --- verify -----------------------------------------------------------------------------------------------

def test_verify_accepts_a_correct_block_variant(monkeypatch, tmp_path):
    install_reader(monkeypatch, fake_model("q8_0", "q4_k", hit=lambda b, t: b == 3))
    sens.verify(tmp_path / "m.gguf", "q8_0", "q4_k", "block", 3)


def test_verify_accepts_a_correct_tensor_variant(monkeypatch, tmp_path):
    install_reader(monkeypatch, fake_model("bf16", "q2_k", hit=lambda b, t: t == "attn_k"))
    sens.verify(tmp_path / "m.gguf", "bf16", "q2_k", "tensor", "attn_k")


def test_verify_accepts_a_correct_drill_variant(monkeypatch, tmp_path):
    install_reader(monkeypatch, fake_model("bf16", "q2_k", hit=lambda b, t: (b, t) == (1, "ffn_down")))
    sens.verify(tmp_path / "m.gguf", "bf16", "q2_k", "drill", (1, "ffn_down"))


def test_verify_rejects_a_tensor_changed_by_mistake(monkeypatch, tmp_path):
    install_reader(monkeypatch, fake_model("q8_0", "q4_k", hit=lambda b, t: b == 3 or (b, t) == (5, "attn_q")))
    with pytest.raises(RuntimeError, match="wrong type"):
        sens.verify(tmp_path / "m.gguf", "q8_0", "q4_k", "block", 3)


def test_verify_rejects_a_target_that_was_not_lowered(monkeypatch, tmp_path):
    install_reader(monkeypatch, fake_model("q8_0", "q4_k"))  # nothing lowered
    with pytest.raises(RuntimeError, match="wrong type"):
        sens.verify(tmp_path / "m.gguf", "q8_0", "q4_k", "block", 3)


def test_verify_rejects_a_selection_that_matches_nothing(monkeypatch, tmp_path):
    install_reader(monkeypatch, fake_model("q8_0", "q4_k"))
    with pytest.raises(RuntimeError, match="no tensors matched"):
        sens.verify(tmp_path / "m.gguf", "q8_0", "q4_k", "block", 99)


def test_verify_checks_the_embedding_table(monkeypatch, tmp_path):
    install_reader(monkeypatch, fake_model("q8_0", "q4_k", hit=lambda b, t: b == 3, embedding="Q6_K"))
    with pytest.raises(RuntimeError, match="token_embd"):
        sens.verify(tmp_path / "m.gguf", "q8_0", "q4_k", "block", 3)


def test_verify_ignores_one_dimensional_tensors(monkeypatch, tmp_path):
    tensors = fake_model("q8_0", "q4_k", hit=lambda b, t: b == 3)
    tensors.append(FakeTensor("blk.3.extra_norm.weight", (8,), "Q2_K"))  # a norm in an odd type is not a weight
    install_reader(monkeypatch, tensors)
    sens.verify(tmp_path / "m.gguf", "q8_0", "q4_k", "block", 3)


# --- delete and save --------------------------------------------------------------------------------------

def test_delete_removes_the_file(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    sens.delete(model)
    assert not model.exists()


def test_delete_reports_a_locked_file_instead_of_crashing(capsys):
    class Locked:
        name = "m.gguf"

        def unlink(self):
            raise PermissionError

    sens.delete(Locked())
    assert "Could not delete m.gguf" in capsys.readouterr().out


def row(run, **overrides):
    values = dict(run=run, background="q8_0", target="q4_k", sweep="block", changed=3, domain="chat",
                  kl_mean=0.01, kl_uncertainty=0.001, tokens=1020)
    values.update(overrides)
    return values


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_save_writes_a_new_csv(monkeypatch, tmp_path):
    config = use_config(monkeypatch, tmp_path)
    sens.save([row("a")], "block_sensitivity.csv")
    assert [r["run"] for r in read_rows(config.results_dir / "block_sensitivity.csv")] == ["a"]


def test_save_merges_batches_and_replaces_a_rerun(monkeypatch, tmp_path):
    config = use_config(monkeypatch, tmp_path)
    sens.save([row("a", kl_mean=0.01), row("b")], "block_sensitivity.csv")
    sens.save([row("a", kl_mean=0.5), row("c")], "block_sensitivity.csv")
    rows = {r["run"]: r for r in read_rows(config.results_dir / "block_sensitivity.csv")}
    assert set(rows) == {"a", "b", "c"}
    assert rows["a"]["kl_mean"] == "0.5"


def test_save_drops_rows_from_the_old_csv_layout(monkeypatch, tmp_path):
    config = use_config(monkeypatch, tmp_path)
    path = config.results_dir / "block_sensitivity.csv"
    path.parent.mkdir(parents=True)
    path.write_text("run,level,block,domain,kl_mean,kl_uncertainty,tokens\nold,q2_k,5,chat,0.1,0.01,100\n")
    sens.save([row("new")], "block_sensitivity.csv")
    assert [r["run"] for r in read_rows(path)] == ["new"]


def test_save_writes_nothing_without_rows(monkeypatch, tmp_path):
    config = use_config(monkeypatch, tmp_path)
    sens.save([], "block_sensitivity.csv")
    assert not (config.results_dir / "block_sensitivity.csv").exists()


# --- main, with quantization and scoring replaced by fakes ------------------------------------------------

class Fakes:
    """Records what main asked llama.cpp to build and score, and writes plausible results."""

    def __init__(self, monkeypatch):
        self.built, self.scored = [], []
        monkeypatch.setattr(sens, "quantize_model", self.quantize)
        monkeypatch.setattr(sens, "evaluate_kl", self.evaluate)
        monkeypatch.setattr(sens, "verify", lambda *args: None)

    def quantize(self, tool, source, output, recipe, pure, tensor_types):
        self.built.append((output.name, recipe, tensor_types))
        output.write_bytes(b"gguf")

    def evaluate(self, run):
        self.scored.append(run.name)
        run.run_dir.mkdir(parents=True, exist_ok=True)
        domains = {d: dict(mean=0.01, uncertainty=0.001, tokens=1020) for d in DOMAINS}
        (run.run_dir / "kl.json").write_text(json.dumps({"domains": domains}))


def run_main(monkeypatch, *arguments):
    monkeypatch.setattr("sys.argv", ["sensitivity.py", *arguments])
    sens.main()


def test_main_builds_scores_and_records_the_requested_variant(monkeypatch, tmp_path):
    config = use_config(monkeypatch, tmp_path)
    fakes = Fakes(monkeypatch)
    run_main(monkeypatch, "--sweep", "block", "--backgrounds", "q8_0", "--levels", "q4_k", "--blocks", "3",
             "--skip-baselines")
    assert fakes.built == [("q8_0-to-q4_k_blk03.gguf", "Q8_0", [r"blk\.3\.=Q4_K"])]
    rows = read_rows(config.results_dir / "block_sensitivity.csv")
    assert {r["domain"] for r in rows} == set(DOMAINS) and all(r["changed"] == "3" for r in rows)
    assert not (config.models_dir / "q8_0-to-q4_k_blk03.gguf").exists()  # the variant file is deleted after scoring


def test_main_keeps_variant_files_with_keep(monkeypatch, tmp_path):
    config = use_config(monkeypatch, tmp_path)
    Fakes(monkeypatch)
    run_main(monkeypatch, "--sweep", "block", "--backgrounds", "q8_0", "--levels", "q4_k", "--blocks", "3",
             "--skip-baselines", "--keep")
    assert (config.models_dir / "q8_0-to-q4_k_blk03.gguf").exists()


def test_main_skips_variants_that_are_already_scored(monkeypatch, tmp_path):
    use_config(monkeypatch, tmp_path)
    fakes = Fakes(monkeypatch)
    arguments = ("--sweep", "block", "--backgrounds", "q8_0", "--levels", "q4_k", "--blocks", "3", "--skip-baselines")
    run_main(monkeypatch, *arguments)
    run_main(monkeypatch, *arguments)
    assert len(fakes.built) == 1 and len(fakes.scored) == 1


def test_main_scores_the_bf16_source_without_copying_or_deleting_it(monkeypatch, tmp_path):
    config = use_config(monkeypatch, tmp_path)
    config.source_model.write_bytes(b"source")
    fakes = Fakes(monkeypatch)
    run_main(monkeypatch, "--sweep", "block", "--backgrounds", "q8_0", "--levels", "q6_k", "--blocks", "0")
    built = [name for name, *_ in fakes.built]
    assert "pure-bf16.gguf" not in built and "pure-q2.gguf" in built  # the source is scored in place
    assert "pure-bf16" in fakes.scored
    assert config.source_model.exists()
    baselines = {r["background"] for r in read_rows(config.results_dir / "pure_baselines.csv")}
    assert {"bf16", "q2_k", "q8_0"} <= baselines


def test_main_writes_drill_rows_with_the_block_and_tensor_in_changed(monkeypatch, tmp_path):
    config = use_config(monkeypatch, tmp_path)
    Fakes(monkeypatch)
    run_main(monkeypatch, "--sweep", "drill", "--drill-blocks", "1", "--backgrounds", "bf16", "--levels", "q2_k",
             "--tensor-types", "ffn_down", "--skip-baselines")
    rows = read_rows(config.results_dir / "drill_sensitivity.csv")
    assert {r["changed"] for r in rows} == {"blk01_ffn_down"}