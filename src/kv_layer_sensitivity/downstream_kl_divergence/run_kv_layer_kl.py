# Run python -m src.kv_layer_sensitivity.downstream_kl_divergence.run_kv_layer_kl --help
"""
Task 31: Layer-wise KV-cache sensitivity — Phase 5

Measure downstream model sensitivity to single-layer KV-cache
quantization using KL divergence between baseline and
mixed-precision output probability distributions.

Use the modified llama.cpp implementation developed in Phase 4
to quantize one key or value cache tensor in one transformer
layer while retaining F16 precision for all other cache tensors.

Conduct experiments across two groups of workloads:

    Phase 5A:
        - ARC Easy
        - MathQA
        - MMLU College Computer Science

        Reuse the benchmark prompts collected during Phase 3
        to compare local reconstruction sensitivity against
        downstream KL divergence sensitivity.

    Phase 5B:
        - Chat (UltraChat)
        - Math (GSM8K)
        - Code (MBPP)

        Use the workload domains from the weight sensitivity
        experiments to support the Task 35 comparison between
        weight sensitivity and KV-cache sensitivity.

For each workload:

    1. Generate a reference using an entirely F16 KV cache.
    2. Quantize one K or V cache tensor in one transformer layer.
    3. Compare the resulting output probability distributions
       against the F16 KV-cache reference using KL divergence.
    4. Save the KL metrics and experimental configuration.
    5. Repeat across all layers, tensor types, and precisions.

Keep model weight quantization fixed at Q2_K throughout.

Experimental configurations:

    16 transformer layers
    2 cache tensor types (K and V)
    2 quantization formats (Q4_0 and Q8_0)

    64 mixed-precision configurations per workload
    192 configurations per phase
    384 configurations across Phase 5A and Phase 5B

The script reuses the existing Config, parse_kl(), and
reference_tokens() functionality from the project's weight
quantization evaluation infrastructure.

This experiment measures changes in model output distributions,
not benchmark task accuracy or local tensor reconstruction error.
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

# Resolve the project root relative to this script's location.
# parents[3] accounts for the downstream_kl_divergence subdirectory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Path to the llama-perplexity executable compiled using the
# modified llama.cpp implementation developed during Phase 4.
#
# This separate build contains support for single-layer
# KV-cache precision overrides and preserves the existing
# llama.cpp builds used by other experiments.
#
# The llama.cpp source repository is located alongside the
# CMSC473 project repository.
LLAMA_PERPLEXITY = (
    PROJECT_ROOT.parent
    / "llama.cpp"
    / "build-task31-phase4"
    / "bin"
    / "llama-perplexity"
)

# Use the same Q2_K weight-quantized Llama-3.2-1B model
# used throughout the KV-cache sensitivity experiments.
#
# Holding model weights constant isolates the effect of
# changing the precision of individual KV-cache tensors.
MODEL = (
    PROJECT_ROOT
    / "models"
    / "Llama-3.2-1B-Instruct-Q2_K.gguf"
)

# Root directory for all downstream KL divergence experiments.
#
# Contains separate directories for Phase 5A and Phase 5B,
# including their input texts, baseline references, evaluation
# logs, and experimental results.
RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "kv_layer_sensitivity"
    / "task31_kv_layer_sensitivity"
    / "kl"
)

# Define the workloads associated with each experimental phase.
#
# Phase 5A uses the same source prompts as the Phase 3
# local reconstruction experiments.
#
# Phase 5B uses the workload domains from the weight
# sensitivity experiments to support cross-comparison in Task 35.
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

# Request full supported GPU layer offloading.
#
# On the experimental Apple Silicon system, this uses
# the Metal backend.
GPU_LAYERS = 99

# Number of tokens in each context-sized evaluation chunk.
CONTEXT_SIZE = 512

# Number of text chunks requested for each KL evaluation.
#
# Under the llama-perplexity scoring protocol used here,
# each 512-token chunk contributes 255 scored token positions.
#
# Two complete chunks therefore contribute 510 scored positions.
CHUNKS = 2

# Number of transformer layers in Llama-3.2-1B.
#
# Each layer contains a key cache tensor and a value cache tensor.
NUM_LAYERS = 16


# ============================================================
# 2. CONFIGURE THE SINGLE-LAYER KV PRECISION OVERRIDE
# ============================================================

def build_environment(layer=None, tensor=None, precision=None):
    """
    Construct the environment variables supplied to the
    modified llama-perplexity executable.

    If no target layer is supplied, use the F16/F16 baseline
    without any single-layer precision override.

    Otherwise, configure the llama.cpp patch to quantize
    the selected cache tensor in the selected transformer layer.

    Disable attention rotation for both baseline and
    mixed-precision configurations to maintain consistent
    experimental conditions.
    """

    # Copy the current process environment so that existing
    # system variables remain available to llama-perplexity.
    #
    # Modify only this copied environment rather than changing
    # the environment of the Python process itself.
    env = os.environ.copy()

    # Remove any inherited single-layer override variables.
    #
    # This prevents environment variables left over from
    # previous diagnostic runs or shell commands from
    # accidentally quantizing a baseline reference.
    #
    # It also ensures that every mixed-precision evaluation
    # begins with a clean override configuration.
    for key in [
        "LLAMA_KV_OVERRIDE_LAYER",
        "LLAMA_KV_OVERRIDE_TENSOR",
        "LLAMA_KV_OVERRIDE_TYPE",
    ]:
        env.pop(key, None)

    # Disable attention rotation in both the reference and
    # mixed-precision inference configurations.
    #
    # The attention rotation logic in the llama.cpp version
    # used for these experiments depends on global cache
    # precision settings rather than independently handling
    # every layer's overridden cache tensor type.
    #
    # Disabling rotation consistently avoids introducing
    # this additional complication into the comparison.
    env["LLAMA_ATTN_ROT_DISABLE"] = "1"

    # Configure a single-layer precision override only when
    # a target transformer layer is supplied.
    #
    # The Phase 4 llama.cpp patch reads these variables during
    # KV-cache construction and changes the storage precision
    # of the selected tensor.
    #
    # Example:
    #
    #   LLAMA_KV_OVERRIDE_LAYER=11
    #   LLAMA_KV_OVERRIDE_TENSOR=k
    #   LLAMA_KV_OVERRIDE_TYPE=q4_0
    #
    # This quantizes only layer 11's key cache to Q4_0.
    # Every other key and value cache tensor remains F16.
    if layer is not None:
        env["LLAMA_KV_OVERRIDE_LAYER"] = str(layer)
        env["LLAMA_KV_OVERRIDE_TENSOR"] = tensor
        env["LLAMA_KV_OVERRIDE_TYPE"] = precision

    # Return the environment to be supplied to the subprocess.
    return env


# ============================================================
# 3. CONSTRUCT COMMON LLAMA-PERPLEXITY COMMAND ARGUMENTS
# ============================================================

def common_command():
    """
    Construct the command-line arguments shared by baseline
    reference generation and mixed-precision KL evaluation.

    Keep model selection, context size, batch size, chunk count,
    GPU offloading, default cache precision, and Flash Attention
    consistent across experimental configurations.

    Single-layer precision overrides are supplied separately
    through environment variables.
    """

    # Construct the base command as a list of arguments
    # suitable for subprocess.run().
    #
    # --model:
    #     Use the fixed Q2_K weight-quantized model.
    #
    # --ctx-size:
    #     Set the evaluation context size to 512 tokens.
    #
    # --batch-size:
    #     Set the logical batch size equal to the context size.
    #
    # --chunks:
    #     Request two evaluation chunks.
    #
    # --n-gpu-layers:
    #     Request full supported GPU layer offloading.
    #
    # --cache-type-k / --cache-type-v:
    #     Set the global default KV-cache precision to F16.
    #
    #     The modified llama.cpp implementation overrides
    #     only the selected tensor when the appropriate
    #     environment variables are supplied.
    #
    # --flash-attn:
    #     Enable Flash Attention for the tested cache formats.
    #
    # --verbosity:
    #     Configure logging verbosity for diagnostic output
    #     and subsequent extraction of KL divergence metrics.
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
# 4. EXECUTE LLAMA-PERPLEXITY AND CAPTURE ITS OUTPUT
# ============================================================

def run_perplexity(command, log_file, env):
    """
    Execute a llama-perplexity command using the supplied
    environment configuration.

    Redirect standard output and standard error to a log file,
    measure elapsed wall-clock time, and return the complete
    log text for subsequent metric extraction.
    """

    # Record the starting time using a high-resolution
    # monotonic performance counter.
    start = time.perf_counter()

    # Open the destination log file in write mode.
    #
    # Rerunning the same configuration replaces its previous
    # diagnostic log rather than appending to it.
    with log_file.open("w", encoding="utf-8") as log:

        # Execute llama-perplexity as a separate process.
        #
        # stdout=log:
        #     Redirect normal program output to the log file.
        #
        # stderr=subprocess.STDOUT:
        #     Combine diagnostic and error messages with
        #     standard output in the same log file.
        #
        # env=env:
        #     Supply the baseline or mixed-precision
        #     environment configuration.
        #
        # check=True:
        #     Raise an exception if llama-perplexity exits
        #     with a nonzero return code, preventing a failed
        #     experiment from being treated as successful.
        subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
        )

    # Calculate the elapsed wall-clock time for the subprocess
    # execution, including model loading, context initialization,
    # inference, and any reference file processing.
    #
    # This is not an isolated inference throughput measurement.
    elapsed = time.perf_counter() - start

    # Read the completed log file for metric extraction.
    #
    # Replace invalid UTF-8 sequences rather than failing
    # because of unexpected characters in diagnostic output.
    text = log_file.read_text(
        encoding="utf-8",
        errors="replace",
    )

    # Return both the diagnostic output and elapsed runtime.
    return text, elapsed


# ============================================================
# 5. GENERATE THE F16 KV-CACHE REFERENCE
# ============================================================

def generate_reference(phase, task):
    """
    Generate the baseline reference for a particular workload.

    Run the fixed Q2_K model with an entirely F16 KV cache
    and save the reference data using llama-perplexity's
    existing --save-all-logits functionality.

    Validate the generated reference using the project's
    existing reference_tokens() helper before promoting
    the temporary reference file to its final filename.

    The same reference is reused for every mixed-precision
    configuration belonging to this workload.
    """

    # Locate the directory associated with the selected
    # experimental phase.
    phase_dir = RESULTS_DIR / phase

    # Locate the combined text input for the selected workload.
    #
    # Phase 5A texts are generated by prepare_kv_kl_texts.py.
    # Phase 5B texts originate from the existing weight
    # sensitivity text preparation infrastructure.
    text_file = phase_dir / "texts" / f"{task}.txt"

    # Ensure the workload text has been prepared before
    # attempting reference generation.
    if not text_file.exists():
        raise FileNotFoundError(text_file)

    # Create a dedicated reference directory for this workload.
    reference_dir = phase_dir / "references" / task
    reference_dir.mkdir(parents=True, exist_ok=True)

    # Define the final reference file, temporary reference
    # file, and diagnostic log file.
    #
    # Generate the reference under a temporary filename first
    # so an interrupted or invalid generation does not replace
    # the final reference with an incomplete file.
    reference = reference_dir / "reference.kld"
    partial = reference_dir / "reference.partial"
    log_file = reference_dir / "reference.log"

    # Construct a Config object compatible with the existing
    # reference validation functionality in src/kl.py.
    #
    # Explicitly provide the model, executable, context size,
    # chunk count, and GPU configuration used by this experiment.
    config = Config(
        source_model=MODEL,
        llama_perplexity=LLAMA_PERPLEXITY,
        kl_context_size=CONTEXT_SIZE,
        kl_chunks=CHUNKS,
        gpu_layers=str(GPU_LAYERS),
    )

    print(f"Generating F16/F16 reference: {task}")

    # Remove any temporary reference remaining from an
    # earlier interrupted or unsuccessful generation.
    #
    # missing_ok=True allows execution to continue when
    # no temporary reference exists.
    partial.unlink(missing_ok=True)

    # Extend the shared llama-perplexity command with
    # reference generation arguments.
    #
    # --file:
    #     Supply the combined workload text.
    #
    # --save-all-logits:
    #     Save the reference data required for subsequent
    #     KL divergence evaluations.
    #
    # The reference is written to the temporary file first.
    command = common_command() + [
        "--file", str(text_file),
        "--save-all-logits", str(partial),
    ]

    # Execute reference generation without any single-layer
    # precision override.
    #
    # build_environment() removes inherited overrides and
    # disables attention rotation, ensuring that the
    # reference uses F16 for all key and value cache tensors.
    #
    # Only the elapsed runtime is needed here; the complete
    # diagnostic output remains available in reference.log.
    _, elapsed = run_perplexity(
        command,
        log_file,
        build_environment(),
    )

    # Validate the generated reference file using the
    # existing helper from src/kl.py.
    #
    # The helper checks the reference format and expected
    # configuration and returns the number of scored
    # token positions represented by the reference.
    tokens = reference_tokens(partial, config)

    # Promote the validated temporary reference to its final
    # filename, replacing any previous reference for this task.
    #
    # This occurs only after successful reference generation
    # and validation.
    partial.replace(reference)

    # Report the number of scored token positions, reference
    # generation runtime, and final reference location.
    print(f"Scored tokens: {tokens}")
    print(f"Elapsed seconds: {elapsed:.2f}")
    print(f"Reference: {reference}")

    # Return the reference path for use by every subsequent
    # mixed-precision evaluation of this workload.
    return reference


# ============================================================
# 6. EVALUATE ONE MIXED-PRECISION CONFIGURATION
# ============================================================

def evaluate_configuration(
    phase, task, layer, tensor, precision, reference
):
    """
    Measure downstream KL divergence for one single-layer
    KV-cache quantization configuration.

    Quantize the selected key or value cache tensor while
    keeping all other cache tensors in F16 precision.

    Compare the resulting model output distributions against
    the previously generated F16 KV-cache reference.

    Save the extracted KL divergence metrics together with
    the complete experimental configuration in a JSON file.
    """

    # Create a unique output directory identifying the
    # experimental phase, workload, target layer, tensor type,
    # and quantization format.
    #
    # Example:
    #
    #   kl/phase5a/evaluations/arc_easy/layer_11_k_q4_0/
    #
    # Zero-pad layer indices so directory names sort in
    # numerical layer order.
    output_dir = (
        RESULTS_DIR
        / phase
        / "evaluations"
        / task
        / f"layer_{layer:02d}_{tensor}_{precision}"
    )

    # Create the configuration-specific output directory.
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define the diagnostic log and structured result file.
    #
    # perplexity.log contains the complete llama-perplexity
    # output, including inference diagnostics and KL statistics.
    #
    # kl.json contains the extracted metrics and configuration
    # metadata required for subsequent aggregation and analysis.
    log_file = output_dir / "perplexity.log"
    output_file = output_dir / "kl.json"

    # Remove any previous structured result before starting
    # a new evaluation of the same configuration.
    #
    # This prevents a failed rerun from leaving an old
    # kl.json file that could be mistaken for a new result.
    output_file.unlink(missing_ok=True)

    # Extend the shared command with KL divergence arguments.
    #
    # --kl-divergence-base:
    #     Supply the previously generated F16 KV-cache reference.
    #
    # --kl-divergence:
    #     Enable KL divergence evaluation against that reference.
    #
    # The reference file provides the evaluation token data
    # and baseline distribution information needed by
    # llama-perplexity, so the original text file does not
    # need to be supplied again here.
    command = common_command() + [
        "--kl-divergence-base", str(reference),
        "--kl-divergence",
    ]

    # Configure the environment to quantize exactly one
    # cache tensor in the selected transformer layer.
    #
    # Attention rotation remains disabled, consistent with
    # the baseline reference configuration.
    env = build_environment(layer, tensor, precision)

    # Report the configuration currently being evaluated.
    print(
        f"Evaluating {task}: "
        f"layer {layer}, {tensor}, {precision}"
    )

    # Execute the mixed-precision inference evaluation.
    #
    # Capture the complete diagnostic output and measure
    # the elapsed wall-clock runtime.
    text, elapsed = run_perplexity(
        command,
        log_file,
        env,
    )

    # Extract KL divergence statistics from the
    # llama-perplexity output using the existing helper
    # implemented in src/kl.py.
    #
    # Reusing this helper maintains consistency with the
    # project's weight quantization KL evaluation pipeline.
    #
    # Extracted statistics include mean KL divergence,
    # median KL divergence, the 95th percentile, and
    # the reported uncertainty associated with mean KL.
    metrics = parse_kl(text)

    # Construct a structured experimental result containing
    # both the extracted metrics and configuration metadata.
    #
    # Recording these settings makes it possible to verify
    # experimental consistency during subsequent aggregation.
    result = {
        # Identify the experimental phase and workload.
        "phase": phase,
        "task": task,

        # Record the model and fixed model weight precision.
        "model": str(MODEL),
        "weight_quantization": "Q2_K",

        # Record the default KV-cache reference precision.
        "baseline_k": "f16",
        "baseline_v": "f16",

        # Identify the single cache tensor receiving the
        # mixed-precision override.
        "layer": layer,
        "tensor": tensor,
        "quantization": precision,

        # Record the inference and evaluation settings.
        "context_size": CONTEXT_SIZE,
        "chunks": CHUNKS,
        "gpu_layers": GPU_LAYERS,
        "flash_attention": True,
        "attention_rotation_disabled": True,

        # Record the direction of the KL divergence:
        #
        #   D_KL(P_F16 || P_mixed)
        #
        # P_F16 represents the output probability distribution
        # produced using an entirely F16 KV cache.
        #
        # P_mixed represents the distribution produced when
        # one cache tensor uses reduced precision.
        #
        # Both configurations use Q2_K model weights.
        "direction": "F16 KV || mixed KV",

        # KL divergence is measured using natural logarithms
        # and is therefore expressed in nats.
        "units": "nats",

        # Record total elapsed evaluation time in seconds.
        "elapsed_seconds": elapsed,

        # Store the KL divergence statistics extracted from
        # the llama-perplexity diagnostic output.
        "kl": metrics,
    }

    # Serialize the experimental result as a human-readable
    # JSON file with two-space indentation.
    #
    # aggregate_kv_layer_kl.py subsequently reads these
    # configuration-specific JSON files to construct the
    # complete downstream sensitivity dataset.
    output_file.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    # Display the structured result in the terminal for
    # immediate inspection of the completed evaluation.
    print(json.dumps(result, indent=2))

    # Return the experimental result to the calling function.
    return result


# ============================================================
# 7. COMMAND-LINE ARGUMENTS AND EXPERIMENTAL SWEEP
# ============================================================

def main():
    """
    Execute either a complete mixed-precision sensitivity
    sweep or a single diagnostic KL divergence evaluation.

    Sweep mode:
        Evaluate every combination of transformer layer,
        cache tensor type, and quantization format for
        the selected workload or experimental phase.

    Single-configuration mode:
        Generate a workload reference and evaluate one
        explicitly selected mixed-precision configuration.
    """

    # Initialize the command-line argument parser.
    parser = argparse.ArgumentParser()

    # Select which experimental phase to evaluate.
    #
    # Phase 5A is used by default.
    parser.add_argument(
        "--phase",
        choices=["phase5a", "phase5b"],
        default="phase5a"
    )

    # Optionally restrict the experiment to one workload.
    #
    # When omitted in sweep mode, evaluate every workload
    # associated with the selected phase.
    parser.add_argument("--task")

    # Select a transformer layer for single-configuration mode.
    #
    # Restrict valid indices to the model's 16 transformer
    # layers (0 through 15).
    #
    # Layer 11 is the default because it was identified as
    # particularly sensitive for key cache reconstruction
    # during Phase 3.
    parser.add_argument(
        "--layer", type=int,
        choices=range(NUM_LAYERS), default=11
    )

    # Select whether to quantize the key or value cache tensor
    # in single-configuration mode.
    parser.add_argument(
        "--tensor", choices=["k", "v"], default="k"
    )

    # Select the quantization format used by the targeted
    # cache tensor in single-configuration mode.
    parser.add_argument(
        "--precision",
        choices=["q4_0", "q8_0"],
        default="q4_0"
    )

    # Enable the complete layer-wise sensitivity sweep.
    #
    # Without this flag, evaluate only one configuration.
    parser.add_argument("--sweep", action="store_true")

    # Parse the supplied command-line arguments.
    args = parser.parse_args()

    # Ensure that an explicitly requested workload belongs
    # to the selected experimental phase.
    #
    # This prevents accidentally evaluating a Phase 5A
    # workload using the Phase 5B directory structure,
    # or vice versa.
    if args.task and args.task not in TASKS[args.phase]:
        parser.error("Task does not belong to selected phase")

    # --------------------------------------------------------
    # Sweep mode: evaluate all layer/tensor/precision combinations
    # --------------------------------------------------------

    if args.sweep:

        # Evaluate either the explicitly requested workload
        # or every workload belonging to the selected phase.
        tasks = [args.task] if args.task else TASKS[args.phase]

        # Calculate the total number of mixed-precision
        # evaluations required by the sweep.
        #
        # Per workload:
        #
        #   16 layers × 2 tensors × 2 precisions = 64
        #
        # Per complete phase:
        #
        #   3 workloads × 64 configurations = 192
        #
        # Reference generation runs are not included in
        # this evaluation count.
        total = len(tasks) * NUM_LAYERS * 2 * 2

        # Initialize the progress counter and record the
        # starting time of the complete sweep.
        completed = 0
        start = time.perf_counter()

        # Process each selected workload independently.
        for task in tasks:

            # Generate one F16 KV-cache reference for the
            # current workload.
            #
            # Reuse this same reference across all 64
            # mixed-precision configurations, avoiding
            # redundant baseline inference for every layer.
            reference = generate_reference(args.phase, task)

            # Iterate through every transformer layer.
            for layer in range(NUM_LAYERS):

                # Independently investigate the key and
                # value cache tensors in the current layer.
                for tensor in ["k", "v"]:

                    # Evaluate both supported reduced-precision
                    # cache formats for the selected tensor.
                    #
                    # Each evaluation modifies exactly one
                    # tensor while all other tensors remain F16.
                    for precision in ["q4_0", "q8_0"]:

                        # Display progress through the complete
                        # experimental sweep.
                        #
                        # flush=True ensures that progress
                        # messages appear immediately before
                        # starting potentially lengthy inference.
                        print(
                            f"\n[{completed + 1}/{total}] "
                            f"{task}: layer {layer}, "
                            f"{tensor}, {precision}",
                            flush=True
                        )

                        # Execute the selected mixed-precision
                        # configuration and save its results.
                        evaluate_configuration(
                            args.phase,
                            task,
                            layer,
                            tensor,
                            precision,
                            reference
                        )

                        # Increment the progress counter only
                        # after the evaluation completes
                        # successfully.
                        completed += 1

        # Calculate the total elapsed runtime of the sweep,
        # including baseline reference generation and all
        # mixed-precision evaluations.
        elapsed = time.perf_counter() - start

        # Report the number of successfully completed
        # configurations and total runtime in minutes.
        print(f"\nCompleted {completed}/{total} evaluations")
        print(f"Total runtime: {elapsed / 60:.2f} minutes")

    # --------------------------------------------------------
    # Single-configuration mode
    # --------------------------------------------------------

    else:

        # Require an explicit workload when evaluating only
        # one mixed-precision configuration.
        if not args.task:
            parser.error("--task is required without --sweep")

        # Generate the F16 KV-cache reference for the
        # requested workload.
        #
        # This mode also regenerates the reference rather
        # than automatically reusing an existing file.
        reference = generate_reference(args.phase, args.task)

        # Evaluate only the requested layer, tensor type,
        # and quantization format.
        #
        # This mode is useful for pilot experiments,
        # debugging, and investigating individual layers
        # without running a complete sensitivity sweep.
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

# Execute the command-line experimental runner when this
# module is invoked directly.
if __name__ == "__main__":
    main()