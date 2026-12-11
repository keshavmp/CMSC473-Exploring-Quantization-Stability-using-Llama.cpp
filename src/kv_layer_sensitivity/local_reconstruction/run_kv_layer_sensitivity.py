# Run python -m src.kv_layer_sensitivity.local_reconstruction.run_kv_layer_sensitivity --help
"""
Task 31: Layer-wise KV-cache sensitivity — Local reconstruction

Orchestrate the full workload-based KV-cache reconstruction experiment
using benchmark prompts from the LM Evaluation Harness.

For each workload sample, execute three stages:

    1. capture_kv.cpp:
       Process the prompt and extract original F16 K/V tensors
       from every transformer layer.

    2. quantize_kv.cpp:
       Independently quantize and reconstruct each tensor using
       Q8_0 and Q4_0 through GGML's reference routines.

    3. analyze_kv_layer_sensitivity.py:
       Calculate MSE, NMSE, and maximum absolute reconstruction
       error for every layer, tensor type, and quantization format.

The experiment evaluates three benchmark workloads:
    - ARC Easy
    - MathQA
    - MMLU College Computer Science

By default, 50 prompts are processed per workload, producing
64 reconstruction error measurements per prompt.

The purpose is to investigate whether local KV-cache quantization
sensitivity varies across transformer layers, K/V tensor types,
quantization formats, and workloads.

This experiment does not measure benchmark accuracy or downstream
changes in model output distributions.
"""

from pathlib import Path
import argparse
import platform
import subprocess
import sys
import time

# LM Evaluation Harness utilities for loading benchmark datasets
# and accessing their task-specific prompt formatting functions.
from lm_eval.tasks import TaskManager, get_task_dict


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Resolve the project root relative to this script's location.
#
# Directory structure:
#   PROJECT_ROOT/
#       src/
#           kv_layer_sensitivity/
#               local_reconstruction/
#                   run_kv_layer_sensitivity.py
#
# parents[3] accounts for the additional local_reconstruction
# directory introduced during source code reorganization.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# The llama.cpp source checkout is located alongside the
# experiment project repository.
LLAMA_CPP_ROOT = PROJECT_ROOT.parent / "llama.cpp"

# Keep model weight quantization fixed at Q2_K throughout
# the experiment to isolate local KV-cache quantization error.
MODEL_PATH = (
    PROJECT_ROOT / "models" / "Llama-3.2-1B-Instruct-Q2_K.gguf"
)

# Locate the directory containing this runner and its associated
# capture, quantization, and analysis tools.
SCRIPT_DIR = Path(__file__).resolve().parent

# Paths to the compiled C++ executables and Python analysis script.
#
# capture_kv and quantize_kv must be compiled before running
# the workload experiment.
CAPTURE = SCRIPT_DIR / "capture_kv"
QUANTIZE = SCRIPT_DIR / "quantize_kv"
ANALYZE = SCRIPT_DIR / "analyze_kv_layer_sensitivity.py"

# Store workload results separately from the initial pilot results.
# Each workload receives its own directory containing individual
# sample directories.
RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "kv_layer_sensitivity"
    / "task31_kv_layer_sensitivity"
    / "workloads"
)

# These constants reflect the inference settings hardcoded in
# capture_kv.cpp.
#
# CONTEXT_SIZE: Maximum allocated context capacity in tokens.
# GPU_LAYERS: Number of model layers requested for GPU offloading.
#
# These values are used for informational logging in this runner.
# Changing them here does not modify the C++ executable's settings.
CONTEXT_SIZE = 4096
GPU_LAYERS = 99


def parse_args():
    """
    Parse and validate command-line arguments specifying the
    benchmark workload and maximum number of samples to process.
    """

    parser = argparse.ArgumentParser(
        description="Run layer-wise KV-cache sensitivity experiments"
    )

    # Select one of the three benchmark workloads used in
    # the local reconstruction experiment.
    #
    # These workloads provide prompts from different subject areas,
    # allowing us to investigate whether layer-wise sensitivity
    # patterns remain consistent across different input distributions.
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

    # Limit the number of benchmark documents processed.
    #
    # The default of 50 samples per workload provides multiple
    # observations for each layer/tensor/quantization configuration.
    #
    # Smaller limits can be used for smoke tests before launching
    # the complete workload experiment.
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of workload samples",
    )

    args = parser.parse_args()

    # Require at least one sample to ensure that the experiment
    # produces reconstruction error measurements.
    if args.limit < 1:
        parser.error("--limit must be at least 1")

    return args


# ============================================================
# 2. ENVIRONMENT CHECKS
# ============================================================

def check_environment():
    """
    Report the experiment environment and verify that the required
    model, llama.cpp checkout, executables, and analysis script exist.

    These checks detect missing dependencies before beginning
    the potentially time-consuming workload experiment.
    """

    # Report software, platform, and filesystem information
    # to assist with experiment reproducibility and debugging.
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"llama.cpp root: {LLAMA_CPP_ROOT}")
    print(f"Model: {MODEL_PATH}")

    # Report the expected inference configuration.
    #
    # These settings describe the requested backend configuration;
    # they do not independently verify actual GPU execution.
    print(f"Context size: {CONTEXT_SIZE}")
    print(f"GPU layers requested: {GPU_LAYERS}")
    print("Inference backend: Metal requested")

    # Identify the filesystem dependencies required to execute
    # all three stages of the reconstruction pipeline.
    required_paths = [
        MODEL_PATH,
        LLAMA_CPP_ROOT,
        CAPTURE,
        QUANTIZE,
        ANALYZE,
    ]

    # Stop immediately if any required path is missing.
    #
    # This checks path existence, but does not verify executable
    # permissions, library compatibility, or the applied llama.cpp
    # patch version.
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required path not found: {path}"
            )

    print("\nEnvironment checks passed.")


# ============================================================
# 3. LOAD WORKLOAD PROMPTS
# ============================================================

def load_prompts(task_name, limit):
    """
    Load benchmark documents through the LM Evaluation Harness
    and extract their task-specific prompt text.

    Parameters:
        task_name: Name of the benchmark workload.
        limit: Maximum number of documents to process.

    Returns:
        A list of nonempty prompt strings.

    The experiment uses benchmark documents as input workloads
    for populating the KV cache. It does not perform the full
    LM Evaluation Harness benchmark evaluation procedure.
    """

    print(f"\nLoading workload: {task_name}")

    # Initialize the task manager responsible for discovering
    # and loading supported LM Evaluation Harness tasks.
    task_manager = TaskManager()

    # Load the requested benchmark task and its associated
    # dataset and task configuration.
    task_dict = get_task_dict(
        [task_name],
        task_manager=task_manager,
    )

    # Retrieve the specific task object from the task dictionary.
    task = task_dict[task_name]

    # Match Task 21's configured zero-shot setting.
    #
    # No few-shot examples are explicitly constructed or appended
    # by this runner. Prompt text is extracted directly through
    # the task's doc_to_text() function.
    task.set_config(
        key="num_fewshot",
        value=0,
    )

    # Select the benchmark's evaluation split.
    #
    # Prefer the test split when available; otherwise use
    # the validation split.
    #
    # Training documents are not used in this experiment.
    if task.has_test_docs():
        docs = task.test_docs()
    elif task.has_validation_docs():
        docs = task.validation_docs()
    else:
        raise RuntimeError(
            f"No evaluation documents found for {task_name}"
        )

    # Store the extracted workload prompts.
    prompts = []

    # Process the first 'limit' documents in the selected split.
    #
    # No random sampling or shuffling is performed here.
    # The selected documents therefore depend on the ordering
    # provided by the loaded benchmark dataset.
    for index, doc in enumerate(docs):
        if index >= limit:
            break

        # Convert the benchmark document into its task-specific
        # input text using the LM Evaluation Harness formatter.
        #
        # This extracts the document's prompt rather than running
        # the complete benchmark evaluation procedure.
        #
        # Answer continuations, candidate scoring requests, and
        # other evaluation-specific inputs are not separately
        # constructed by this runner.
        prompt = task.doc_to_text(doc)

        # Ensure that each extracted prompt is a valid,
        # nonempty string before passing it to capture_kv.
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                f"Invalid prompt for sample {index}"
            )

        prompts.append(prompt)

    # Prevent the experiment from proceeding with an empty workload.
    if not prompts:
        raise RuntimeError("No prompts were loaded")

    # Report the actual number of prompts loaded, which may be
    # smaller than the requested limit if the split is exhausted.
    print(f"Loaded {len(prompts)} prompts")

    return prompts


# ============================================================
# 4. PROCESS INDIVIDUAL SAMPLE
# ============================================================

def process_sample(prompt, sample_dir):
    """
    Execute the complete local reconstruction pipeline for
    one benchmark prompt.

    Parameters:
        prompt: Input text extracted from the benchmark document.
        sample_dir: Directory for storing this sample's tensors,
                    prompt text, and reconstruction error results.

    A successful execution produces:
        - 1 original prompt text file
        - 32 original F16 tensor files
        - 64 reconstructed F32 tensor files
        - 1 reconstruction error CSV containing 64 measurements
    """

    # Create a dedicated directory for the current sample.
    #
    # Separate directories prevent different workload prompts
    # from overwriting one another's tensor files and results.
    sample_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the exact input prompt for experiment reproducibility.
    #
    # These saved prompts can also be reused in subsequent
    # downstream KL divergence experiments.
    prompt_path = sample_dir / "prompt.txt"

    prompt_path.write_text(
        prompt,
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Stage 1: Capture original F16 K/V tensors using Metal
    # --------------------------------------------------------

    print("Capturing F16 KV tensors...")

    # Execute the compiled capture_kv program.
    #
    # Command-line arguments:
    #   1. Benchmark prompt to process.
    #   2. Directory in which to save the original tensors.
    #
    # The executable loads the fixed Q2_K model, processes the
    # prompt using an F16 KV cache, and extracts the populated
    # K and V tensors from every transformer layer.
    #
    # Expected output:
    #   16 layers * 2 tensor types = 32 F16 binary files.
    #
    # Running from PROJECT_ROOT allows the C++ program's relative
    # model path to resolve correctly.
    #
    # check=True raises an exception if the executable returns
    # a nonzero exit status, preventing subsequent stages from
    # operating on an unsuccessfully captured cache.
    subprocess.run(
        [
            str(CAPTURE),
            prompt,
            str(sample_dir),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )

    # --------------------------------------------------------
    # Stage 2: Quantize and reconstruct using Q8_0 and Q4_0
    # --------------------------------------------------------

    print("Quantizing KV tensors...")

    # Execute the compiled quantize_kv program using the directory
    # containing the original F16 cache tensors.
    #
    # For each original tensor, the program:
    #   1. Converts the F16 values to F32.
    #   2. Quantizes them independently to Q8_0 and Q4_0.
    #   3. Dequantizes both representations back to F32.
    #   4. Saves the reconstructed values.
    #
    # This is offline quantization using GGML's reference routines.
    # It does not modify the live KV cache or perform another
    # model forward pass.
    #
    # Expected output:
    #   16 layers * 2 tensors * 2 formats = 64 F32 binary files.
    subprocess.run(
        [
            str(QUANTIZE),
            str(sample_dir),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )

    # --------------------------------------------------------
    # Stage 3: Calculate layer-wise reconstruction errors
    # --------------------------------------------------------

    print("Analyzing reconstruction errors...")

    # Execute the Python reconstruction analysis script.
    #
    # sys.executable ensures that the analysis uses the same
    # Python interpreter and virtual environment as this runner.
    #
    # The --results-dir argument overrides the analysis script's
    # default pilot directory with the current workload sample.
    #
    # For every layer/tensor/quantization configuration, the
    # analysis compares the reconstructed F32 values against
    # the corresponding original F16 values.
    #
    # Metrics calculated:
    #   - Mean Squared Error (MSE)
    #   - Normalized Mean Squared Error (NMSE percentage)
    #   - Maximum Absolute Error
    #
    # Expected output:
    #   layer_reconstruction_errors.csv containing 64 rows.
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

    # Reaching this point indicates that all three subprocesses
    # completed successfully for the current sample.
    print(f"Sample results saved to: {sample_dir}")


# ============================================================
# 5. RUN WORKLOAD EXPERIMENT
# ============================================================

def main():
    """
    Run the complete local reconstruction experiment for one
    selected benchmark workload.

    Load the requested prompts, process each sample sequentially,
    and report individual sample and total experiment durations.
    """

    # Parse the selected workload and requested sample limit.
    args = parse_args()

    # Verify that the required experiment dependencies exist
    # before loading benchmark documents or processing prompts.
    check_environment()

    # Load the task-specific benchmark prompts.
    prompts = load_prompts(
        args.task,
        args.limit,
    )

    # Create a workload-specific results directory.
    #
    # Example:
    #   results/kv_layer_sensitivity/task31_kv_layer_sensitivity/workloads/arc_easy/
    task_dir = RESULTS_DIR / args.task

    task_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Start measuring the workload processing duration.
    #
    # This timer begins after environment validation, dataset
    # loading, and workload directory creation.
    experiment_start = time.perf_counter()

    # Process each benchmark prompt sequentially.
    #
    # Each invocation of capture_kv starts a separate process
    # that loads the model and creates a fresh inference context.
    # Consequently, KV-cache state is not shared across samples.
    for index, prompt in enumerate(prompts):

        # Display workload and sample progress in the terminal.
        print("\n" + "=" * 60)
        print(f"Task: {args.task}")
        print(f"Sample: {index + 1}/{len(prompts)}")
        print("=" * 60)

        # Assign a zero-padded directory name to each sample.
        #
        # For a 50-sample experiment:
        #   sample_000
        #   sample_001
        #   ...
        #   sample_049
        #
        # Zero padding maintains consistent ordering when
        # directories are sorted during subsequent aggregation.
        sample_dir = task_dir / f"sample_{index:03d}"

        # Start measuring the complete processing time for
        # the current sample.
        sample_start = time.perf_counter()

        # Run capture, quantization, and reconstruction analysis.
        #
        # Samples are processed independently using the same
        # model, context configuration, and quantization formats.
        process_sample(
            prompt,
            sample_dir,
        )

        # Calculate the total elapsed time for all three stages
        # of the current sample's reconstruction pipeline.
        #
        # This includes model loading, prompt processing,
        # tensor extraction, offline quantization, analysis,
        # subprocess overhead, and file operations.
        sample_elapsed = (
            time.perf_counter() - sample_start
        )

        print(
            f"Sample elapsed time: "
            f"{sample_elapsed:.2f} seconds"
        )

    # Calculate the elapsed time for processing the complete
    # workload, excluding the earlier dataset loading and
    # environment validation stages.
    experiment_elapsed = (
        time.perf_counter() - experiment_start
    )

    # --------------------------------------------------------
    # Report experiment completion
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("WORKLOAD EXPERIMENT COMPLETE")
    print("=" * 60)

    # Report the workload, number of successfully processed
    # samples, requested GPU configuration, elapsed time,
    # and location of the generated results.
    #
    # For a 50-sample workload, the individual CSV files
    # collectively contain:
    #   50 samples * 16 layers * 2 tensors * 2 formats
    #   = 3,200 reconstruction error measurements.
    print(f"Task: {args.task}")
    print(f"Samples processed: {len(prompts)}")
    print(f"GPU layers requested: {GPU_LAYERS}")
    print(f"Elapsed time: {experiment_elapsed:.2f} seconds")
    print(f"Results directory: {task_dir}")


# ============================================================
# 6. PROGRAM ENTRY POINT
# ============================================================

# Execute the workload experiment when this script is run
# directly rather than imported as a Python module.
if __name__ == "__main__":
    main()