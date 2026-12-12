"""Measure downstream per-layer KV-cache quantization sensitivity.

Use the modified llama.cpp implementation to quantize one key or
value cache tensor in one transformer layer while retaining F16
precision for all other cache tensors.

Evaluate two experimental workload groups:

    Phase 5A — Local reconstruction sensitivity comparison:
        - ARC Easy
        - MathQA
        - MMLU College Computer Science

    Phase 5B — Weight quantization sensitivity comparison:
        - Chat (UltraChat)
        - Math (GSM8K)
        - Code (MBPP)

Generate one F16 KV-cache reference per workload and compare
mixed-precision output distributions against that reference
using KL divergence. Model weight quantization remains Q2_K.

Experimental coverage:
    16 layers x 2 tensor types x 2 quantization formats
    = 64 configurations per workload
    = 192 configurations per phase
    = 384 configurations across both phases

Usage:
    python -m src.kv_layer_sensitivity.downstream_kl_divergence.run_kv_layer_kl --help
    python -m src.kv_layer_sensitivity.downstream_kl_divergence.run_kv_layer_kl --phase phase5a --task arc_easy --sweep
    python -m src.kv_layer_sensitivity.downstream_kl_divergence.run_kv_layer_kl --phase phase5b --sweep

Output:
    Baseline reference files, diagnostic logs, and configuration-specific
    JSON files containing KL statistics and experimental metadata.

This experiment measures output distribution divergence, not
benchmark accuracy or local tensor reconstruction error.
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from src.config import Config
from src.kl import parse_kl, reference_tokens


# ============================================================
# 1. EXPERIMENTAL CONFIGURATION
# ============================================================

# Resolve the project root from the nested script directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Separate llama.cpp build supporting single-layer KV precision
# overrides. The llama.cpp repository is located alongside this project.
LLAMA_PERPLEXITY = (
    PROJECT_ROOT.parent
    / "llama.cpp"
    / "build-task31-phase4"
    / "bin"
    / "llama-perplexity"
)

# Hold model weight precision fixed to isolate KV-cache sensitivity.
MODEL = (
    PROJECT_ROOT
    / "models"
    / "Llama-3.2-1B-Instruct-Q2_K.gguf"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "kv_layer_sensitivity"
    / "task31_kv_layer_sensitivity"
    / "kl"
)

# Phase 5A reuses prompts from the local reconstruction experiments.
# Phase 5B shares workload domains with the weight sensitivity experiments.
TASKS = {
    "phase5a": [
        "arc_easy",
        "mathqa",
        "mmlu_college_computer_science",
    ],
    "phase5b": [
        "chat",
        "math",
        "code",
    ],
}

# Request full supported GPU layer offloading (Metal on Apple Silicon).
GPU_LAYERS = 99

CONTEXT_SIZE = 512

# Each complete 512-token chunk contributes 255 scored positions
# under the llama-perplexity scoring protocol used here.
# Two complete chunks therefore contribute 510 scored positions.
CHUNKS = 2

# Llama-3.2-1B contains 16 transformer layers.
NUM_LAYERS = 16


# ============================================================
# 2. CONFIGURE SINGLE-LAYER KV PRECISION OVERRIDES
# ============================================================

def build_environment(layer=None, tensor=None, precision=None):
    """Construct the environment for baseline or mixed-precision inference.

    Without a target layer, use the F16/F16 baseline.
    Otherwise, configure the custom llama.cpp patch to quantize
    the selected cache tensor in the selected layer.

    Disable attention rotation consistently in both configurations.
    """

    env = os.environ.copy()

    # Remove inherited overrides to prevent accidental quantization
    # of baseline references or contamination between evaluations.
    for key in [
        "LLAMA_KV_OVERRIDE_LAYER",
        "LLAMA_KV_OVERRIDE_TENSOR",
        "LLAMA_KV_OVERRIDE_TYPE",
    ]:
        env.pop(key, None)

    # Attention rotation in this llama.cpp version depends on global
    # cache precision settings rather than individual layer overrides.
    # Disable it for both baseline and mixed-precision configurations.
    env["LLAMA_ATTN_ROT_DISABLE"] = "1"

    # The custom patch reads these variables during cache construction.
    # Only the selected tensor changes precision; all others remain F16.
    if layer is not None:
        env["LLAMA_KV_OVERRIDE_LAYER"] = str(layer)
        env["LLAMA_KV_OVERRIDE_TENSOR"] = tensor
        env["LLAMA_KV_OVERRIDE_TYPE"] = precision

    return env


# ============================================================
# 3. CONSTRUCT COMMON LLAMA-PERPLEXITY ARGUMENTS
# ============================================================

def common_command():
    """Construct arguments shared by reference generation and evaluation.

    Keep model, context size, batch size, chunk count, GPU offloading,
    default cache precision, and Flash Attention settings consistent.
    Single-layer overrides are supplied through environment variables.
    """

    return [
        str(LLAMA_PERPLEXITY),
        "--model", str(MODEL),
        "--ctx-size", str(CONTEXT_SIZE),
        "--batch-size", str(CONTEXT_SIZE),
        "--chunks", str(CHUNKS),
        "--n-gpu-layers", str(GPU_LAYERS),
        "--cache-type-k", "f16",
        "--cache-type-v", "f16",
        "--flash-attn", "on",
        "--verbosity", "4",
    ]


# ============================================================
# 4. EXECUTE LLAMA-PERPLEXITY
# ============================================================

def run_perplexity(command, log_file, env):
    """Execute llama-perplexity and return its log text and elapsed time.

    Combine standard output and standard error in a diagnostic log.
    Raise an exception if the subprocess exits unsuccessfully.
    """

    start = time.perf_counter()

    # Rerunning a configuration replaces its previous diagnostic log.
    with log_file.open("w", encoding="utf-8") as log:

        subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
        )

    # Wall-clock runtime includes model loading, context initialization,
    # inference, and reference processing, not inference alone.
    elapsed = time.perf_counter() - start

    text = log_file.read_text(
        encoding="utf-8",
        errors="replace",
    )

    return text, elapsed


# ============================================================
# 5. GENERATE THE F16 KV-CACHE REFERENCE
# ============================================================

def generate_reference(phase, task):
    """Generate and validate an F16 KV-cache reference for one workload.

    Save reference data using llama-perplexity's --save-all-logits
    functionality. Validate the temporary reference before promoting
    it to its final filename.

    Reuse the reference across all mixed-precision configurations
    belonging to the workload.
    """

    phase_dir = RESULTS_DIR / phase

    # Phase 5A texts are generated by prepare_kv_kl_texts.py.
    # Phase 5B texts originate from the weight sensitivity infrastructure.
    text_file = phase_dir / "texts" / f"{task}.txt"

    if not text_file.exists():
        raise FileNotFoundError(text_file)

    reference_dir = phase_dir / "references" / task
    reference_dir.mkdir(parents=True, exist_ok=True)

    # Generate under a temporary filename so interrupted or invalid
    # generation does not replace an existing valid reference.
    reference = reference_dir / "reference.kld"
    partial = reference_dir / "reference.partial"
    log_file = reference_dir / "reference.log"

    # Reuse the project's existing reference validation infrastructure.
    config = Config(
        source_model=MODEL,
        llama_perplexity=LLAMA_PERPLEXITY,
        kl_context_size=CONTEXT_SIZE,
        kl_chunks=CHUNKS,
        gpu_layers=str(GPU_LAYERS),
    )

    print(f"Generating F16/F16 reference: {task}")

    # Remove temporary data from an earlier interrupted generation.
    partial.unlink(missing_ok=True)

    command = common_command() + [
        "--file", str(text_file),
        "--save-all-logits", str(partial),
    ]

    # No layer override is supplied for the F16/F16 reference.
    _, elapsed = run_perplexity(
        command,
        log_file,
        build_environment(),
    )

    # Validate the reference format and obtain the scored-token count.
    tokens = reference_tokens(partial, config)

    # Replace the final reference only after successful validation.
    partial.replace(reference)

    print(f"Scored tokens: {tokens}")
    print(f"Elapsed seconds: {elapsed:.2f}")
    print(f"Reference: {reference}")

    return reference


# ============================================================
# 6. EVALUATE ONE MIXED-PRECISION CONFIGURATION
# ============================================================

def evaluate_configuration(
    phase, task, layer, tensor, precision, reference
):
    """Evaluate downstream KL divergence for one cache tensor override.

    Quantize the selected K or V tensor while keeping all other
    cache tensors in F16. Compare the resulting output distributions
    against the workload's F16 KV-cache reference.

    Save KL statistics and experimental metadata in a JSON file.
    """

    # Zero-padded layer indices preserve numerical directory ordering.
    output_dir = (
        RESULTS_DIR
        / phase
        / "evaluations"
        / task
        / f"layer_{layer:02d}_{tensor}_{precision}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / "perplexity.log"
    output_file = output_dir / "kl.json"

    # Prevent a failed rerun from leaving a stale JSON result that
    # could be mistaken for a successful new evaluation.
    output_file.unlink(missing_ok=True)

    # The reference contains evaluation token data and baseline
    # distribution information, so the text file is not needed again.
    command = common_command() + [
        "--kl-divergence-base", str(reference),
        "--kl-divergence",
    ]

    env = build_environment(layer, tensor, precision)

    print(
        f"Evaluating {task}: "
        f"layer {layer}, {tensor}, {precision}"
    )

    text, elapsed = run_perplexity(
        command,
        log_file,
        env,
    )

    # Reuse the weight quantization pipeline's KL parser.
    # Extract mean, median, p95, and reported mean KL uncertainty.
    metrics = parse_kl(text)

    # Preserve configuration metadata for subsequent validation
    # and aggregation of experimental results.
    result = {
        "phase": phase,
        "task": task,

        "model": str(MODEL),
        "weight_quantization": "Q2_K",

        "baseline_k": "f16",
        "baseline_v": "f16",

        "layer": layer,
        "tensor": tensor,
        "quantization": precision,

        "context_size": CONTEXT_SIZE,
        "chunks": CHUNKS,
        "gpu_layers": GPU_LAYERS,
        "flash_attention": True,
        "attention_rotation_disabled": True,

        # D_KL(P_F16 || P_mixed), where only the selected cache
        # tensor changes precision and model weights remain Q2_K.
        "direction": "F16 KV || mixed KV",

        # Natural logarithms express KL divergence in nats.
        "units": "nats",

        "elapsed_seconds": elapsed,
        "kl": metrics,
    }

    # These JSON files are consumed by aggregate_kv_layer_kl.py.
    output_file.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result, indent=2))

    return result


# ============================================================
# 7. COMMAND-LINE ARGUMENTS AND EXPERIMENTAL SWEEP
# ============================================================

def main():
    """Run a complete sensitivity sweep or one diagnostic evaluation.

    Sweep mode evaluates every layer/tensor/precision combination
    for the selected workload or experimental phase.

    Single-configuration mode generates a reference and evaluates
    one explicitly selected mixed-precision configuration.
    """

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--phase",
        choices=["phase5a", "phase5b"],
        default="phase5a"
    )

    # Omitting the workload in sweep mode evaluates the entire phase.
    parser.add_argument("--task")

    # Layer 11 is the default because local reconstruction experiments
    # identified it as particularly sensitive to key-cache quantization.
    parser.add_argument(
        "--layer", type=int,
        choices=range(NUM_LAYERS), default=11
    )

    parser.add_argument(
        "--tensor", choices=["k", "v"], default="k"
    )

    parser.add_argument(
        "--precision",
        choices=["q4_0", "q8_0"],
        default="q4_0"
    )

    parser.add_argument("--sweep", action="store_true")

    args = parser.parse_args()

    # Prevent workloads from being evaluated under the wrong phase.
    if args.task and args.task not in TASKS[args.phase]:
        parser.error("Task does not belong to selected phase")

    # --------------------------------------------------------
    # Sweep mode
    # --------------------------------------------------------

    if args.sweep:

        tasks = [args.task] if args.task else TASKS[args.phase]

        # Count mixed-precision evaluations only, excluding reference
        # generation: 64 per workload or 192 per complete phase.
        total = len(tasks) * NUM_LAYERS * 2 * 2

        completed = 0
        start = time.perf_counter()

        for task in tasks:

            # Generate one reference per workload and reuse it
            # across all 64 mixed-precision configurations.
            reference = generate_reference(args.phase, task)

            for layer in range(NUM_LAYERS):

                for tensor in ["k", "v"]:

                    for precision in ["q4_0", "q8_0"]:

                        print(
                            f"\n[{completed + 1}/{total}] "
                            f"{task}: layer {layer}, "
                            f"{tensor}, {precision}",
                            flush=True
                        )

                        evaluate_configuration(
                            args.phase,
                            task,
                            layer,
                            tensor,
                            precision,
                            reference
                        )

                        # Count only successfully completed evaluations.
                        completed += 1

        # Total runtime includes reference generation and evaluations.
        elapsed = time.perf_counter() - start

        print(f"\nCompleted {completed}/{total} evaluations")
        print(f"Total runtime: {elapsed / 60:.2f} minutes")

    # --------------------------------------------------------
    # Single-configuration mode
    # --------------------------------------------------------

    else:

        if not args.task:
            parser.error("--task is required without --sweep")

        # Diagnostic mode also regenerates the workload reference
        # rather than automatically reusing an existing file.
        reference = generate_reference(args.phase, args.task)

        evaluate_configuration(
            args.phase,
            args.task,
            args.layer,
            args.tensor,
            args.precision,
            reference
        )


# ============================================================
# 8. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()