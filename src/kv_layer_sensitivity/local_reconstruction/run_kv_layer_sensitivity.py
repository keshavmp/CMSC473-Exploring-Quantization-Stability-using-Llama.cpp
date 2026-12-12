"""Run workload-based per-layer KV-cache reconstruction experiments.

For each prompt from ARC Easy, MathQA, or MMLU College Computer Science:
    1. Capture original F16 K/V tensors using capture_kv.
    2. Independently quantize and reconstruct them using quantize_kv.
    3. Calculate MSE, NMSE, and maximum absolute error using the analysis script.

Usage:
    python -m src.kv_layer_sensitivity.local_reconstruction.run_kv_layer_sensitivity --help
    python -m src.kv_layer_sensitivity.local_reconstruction.run_kv_layer_sensitivity --task arc_easy --limit 50

Requires the compiled capture and quantization tools and the patched llama.cpp.
Each sample produces 32 F16 files, 64 reconstructed F32 files, prompt.txt,
and a CSV with 64 reconstruction measurements. No benchmark accuracy is measured.
"""

from pathlib import Path
import argparse
import platform
import subprocess
import sys
import time

from lm_eval.tasks import TaskManager, get_task_dict

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# The llama.cpp checkout is located alongside this repository.
LLAMA_CPP_ROOT = PROJECT_ROOT.parent / "llama.cpp"

# Hold model weight quantization fixed at Q2_K.
MODEL_PATH = (
    PROJECT_ROOT / "models" / "Llama-3.2-1B-Instruct-Q2_K.gguf"
)

SCRIPT_DIR = Path(__file__).resolve().parent

# Compile both C++ tools before running the experiment.
CAPTURE = SCRIPT_DIR / "capture_kv"
QUANTIZE = SCRIPT_DIR / "quantize_kv"
ANALYZE = SCRIPT_DIR / "analyze_kv_layer_sensitivity.py"

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "kv_layer_sensitivity"
    / "task31_kv_layer_sensitivity"
    / "workloads"
)

# These settings are logged only; capture_kv.cpp controls actual inference.
CONTEXT_SIZE = 4096
GPU_LAYERS = 99


def parse_args():
    """Parse the workload and positive sample limit."""

    parser = argparse.ArgumentParser(
        description="Run layer-wise KV-cache sensitivity experiments"
    )

    parser.add_argument(
        "--task",
        default="arc_easy",
        choices=[
            "arc_easy",
            "mathqa",
            "mmlu_college_computer_science",
        ],
        help="Benchmark workload",
    )

    # Use smaller limits for smoke tests.
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of workload samples",
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1")

    return args


def check_environment():
    """Report settings and check required paths before running experiments."""

    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"llama.cpp root: {LLAMA_CPP_ROOT}")
    print(f"Model: {MODEL_PATH}")

    # Requested GPU settings do not independently verify Metal execution.
    print(f"Context size: {CONTEXT_SIZE}")
    print(f"GPU layers requested: {GPU_LAYERS}")
    print("Inference backend: Metal requested")

    required_paths = [
        MODEL_PATH,
        LLAMA_CPP_ROOT,
        CAPTURE,
        QUANTIZE,
        ANALYZE,
    ]

    # Check path existence, not executable permissions or patch compatibility.
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required path not found: {path}"
            )

    print("\nEnvironment checks passed.")


def load_prompts(task_name, limit):
    """Extract nonempty benchmark prompts without running benchmark evaluation."""

    print(f"\nLoading workload: {task_name}")

    task_manager = TaskManager()

    task_dict = get_task_dict(
        [task_name],
        task_manager=task_manager,
    )

    task = task_dict[task_name]

    # Match the workload-based KV-cache experiment's zero-shot setting.
    # Extract prompt text directly without constructing few-shot examples.
    task.set_config(
        key="num_fewshot",
        value=0,
    )

    # Prefer test documents, falling back to validation; never use training data.
    if task.has_test_docs():
        docs = task.test_docs()
    elif task.has_validation_docs():
        docs = task.validation_docs()
    else:
        raise RuntimeError(
            f"No evaluation documents found for {task_name}"
        )

    prompts = []

    # Take the first documents in dataset order without shuffling.
    for index, doc in enumerate(docs):
        if index >= limit:
            break

        # Extract task-formatted text, not answer continuations or scoring requests.
        prompt = task.doc_to_text(doc)

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                f"Invalid prompt for sample {index}"
            )

        prompts.append(prompt)

    if not prompts:
        raise RuntimeError("No prompts were loaded")

    print(f"Loaded {len(prompts)} prompts")

    return prompts


def process_sample(prompt, sample_dir):
    """Capture, reconstruct, and analyze one prompt in its own directory."""

    sample_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the exact prompt for reproducibility and downstream KL experiments.
    prompt_path = sample_dir / "prompt.txt"

    prompt_path.write_text(
        prompt,
        encoding="utf-8",
    )

    # Stage 1: Capture F16 tensors.

    print("Capturing F16 KV tensors...")

    # Run from PROJECT_ROOT so the relative model path resolves.
    # A failed subprocess stops the pipeline.
    subprocess.run(
        [
            str(CAPTURE),
            prompt,
            str(sample_dir),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )

    # Stage 2: Offline Q8_0 and Q4_0 reconstruction.

    print("Quantizing KV tensors...")

    # Use GGML reference routines without modifying the live cache.
    subprocess.run(
        [
            str(QUANTIZE),
            str(sample_dir),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )

    # Stage 3: Calculate reconstruction errors.

    print("Analyzing reconstruction errors...")

    # Use the same Python environment and override the default pilot directory.
    subprocess.run(
        [
            sys.executable,
            str(ANALYZE),
            "--results-dir",
            str(sample_dir),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )

    print(f"Sample results saved to: {sample_dir}")


def main():
    """Process one workload sequentially and report sample and total durations."""

    args = parse_args()

    check_environment()

    prompts = load_prompts(
        args.task,
        args.limit,
    )

    task_dir = RESULTS_DIR / args.task

    task_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Exclude environment checks and dataset loading from the workload timer.
    experiment_start = time.perf_counter()

    # Each capture subprocess loads the model into a fresh context; no cache is shared.
    for index, prompt in enumerate(prompts):

        print("\n" + "=" * 60)
        print(f"Task: {args.task}")
        print(f"Sample: {index + 1}/{len(prompts)}")
        print("=" * 60)

        # Zero-pad sample directories for deterministic sorting during aggregation.
        sample_dir = task_dir / f"sample_{index:03d}"

        sample_start = time.perf_counter()

        process_sample(
            prompt,
            sample_dir,
        )

        # Sample timing includes model loading, all three stages, and file operations.
        sample_elapsed = (
            time.perf_counter() - sample_start
        )

        print(
            f"Sample elapsed time: "
            f"{sample_elapsed:.2f} seconds"
        )

    experiment_elapsed = (
        time.perf_counter() - experiment_start
    )

    print("\n" + "=" * 60)
    print("WORKLOAD EXPERIMENT COMPLETE")
    print("=" * 60)

    # A complete 50-sample workload produces 3,200 reconstruction measurements.
    print(f"Task: {args.task}")
    print(f"Samples processed: {len(prompts)}")
    print(f"GPU layers requested: {GPU_LAYERS}")
    print(f"Elapsed time: {experiment_elapsed:.2f} seconds")
    print(f"Results directory: {task_dir}")


if __name__ == "__main__":
    main()