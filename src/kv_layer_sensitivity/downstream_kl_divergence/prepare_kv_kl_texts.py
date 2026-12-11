# Run python -m src.kv_layer_sensitivity.downstream_kl_divergence.prepare_kv_kl_texts
"""
Task 31: Layer-wise KV-cache sensitivity — Phase 5A

Prepare text inputs for downstream KL divergence experiments
using the same benchmark prompts collected during Phase 3
(local reconstruction sensitivity).

Reuse 50 prompts from each of the three benchmark workloads:

    - ARC Easy
    - MathQA
    - MMLU College Computer Science

Combine the 50 prompts belonging to each workload into a
single text file, separating individual prompts with blank lines.

Generate three workload-specific text files that can be supplied
to llama-perplexity for reference logit generation and
mixed-precision KL divergence evaluation.

Reusing the Phase 3 prompts provides a common source of input
data for comparing local reconstruction sensitivity against
downstream KL divergence sensitivity.

This script only prepares text inputs. It does not perform
tokenization, inference, quantization, or KL divergence
calculations.
"""

from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Resolve the project root relative to this script's location.
# parents[3] accounts for the downstream_kl_divergence subdirectory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Root directory containing Task 31 experimental results.
RESULTS_DIR = (
    PROJECT_ROOT / "results" / "kv_layer_sensitivity" / "task31_kv_layer_sensitivity"
)

# Source directory containing the individual Phase 3 workload
# samples and their original prompt.txt files.
WORKLOAD_DIR = RESULTS_DIR / "workloads"

# Destination directory for the combined Phase 5A text inputs.
#
# Keep downstream KL divergence inputs separate from the
# original Phase 3 reconstruction results.
OUTPUT_DIR = RESULTS_DIR / "kl" / "phase5a" / "texts"

# Reuse the same three benchmark workloads evaluated during
# the Phase 3 local reconstruction experiments.
TASKS = [
    "arc_easy",
    "mathqa",
    "mmlu_college_computer_science",
]

# Each Phase 3 workload contains 50 individual prompt samples.
#
# Across all three workloads, reuse a total of 150 prompts.
EXPECTED_SAMPLES = 50


# ============================================================
# 2. PREPARE PHASE 5A WORKLOAD TEXTS
# ============================================================

def prepare_phase5a_texts():
    """
    Combine the individual Phase 3 prompts into one text file
    per benchmark workload.

    Validate that each workload contains exactly 50 nonempty
    prompt files before constructing its combined text input.

    The resulting files are used by run_kv_layer_kl.py for
    baseline reference generation and mixed-precision
    KL divergence evaluation.
    """

    # Create the Phase 5A text output directory and any
    # missing parent directories.
    #
    # exist_ok=True allows the script to be rerun without
    # failing if the directory already exists.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Prepare a separate combined text file for each workload.
    for task in TASKS:

        # Locate the original prompt.txt file within every
        # Phase 3 sample directory belonging to this workload.
        #
        # Expected directory structure:
        #
        #   workloads/<task>/sample_000/prompt.txt
        #   workloads/<task>/sample_001/prompt.txt
        #   ...
        #   workloads/<task>/sample_049/prompt.txt
        #
        # Sort the file paths to preserve the original sample
        # ordering and ensure deterministic text construction.
        prompt_files = sorted(
            (WORKLOAD_DIR / task).glob("sample_*/prompt.txt")
        )

        # Verify that the expected number of Phase 3 prompt
        # files is available for the current workload.
        #
        # Abort if any prompts are missing or if additional
        # prompt files are unexpectedly present.
        if len(prompt_files) != EXPECTED_SAMPLES:
            raise ValueError(
                f"{task}: expected {EXPECTED_SAMPLES} prompts, "
                f"found {len(prompt_files)}"
            )

        # Read each original prompt using UTF-8 encoding.
        #
        # strip() removes leading and trailing whitespace
        # while preserving the internal content of each prompt.
        #
        # Reuse the saved Phase 3 prompts rather than loading
        # or sampling the benchmark datasets again.
        prompts = [
            path.read_text(encoding="utf-8").strip()
            for path in prompt_files
        ]

        # Reject empty or whitespace-only prompts before
        # constructing the combined workload text.
        if any(not prompt for prompt in prompts):
            raise ValueError(f"{task}: empty prompt detected")

        # Construct a workload-specific output filename.
        #
        # For example:
        #   arc_easy.txt
        #   mathqa.txt
        #   mmlu_college_computer_science.txt
        output_file = OUTPUT_DIR / f"{task}.txt"

        # Combine all 50 prompts into one continuous text file.
        #
        # Separate consecutive prompts using two newline
        # characters, creating a blank line between prompts.
        #
        # Append a final newline at the end of the file.
        #
        # llama-perplexity subsequently tokenizes this combined
        # text and processes it in context-sized chunks.
        #
        # The blank lines provide textual separation but do not
        # force independent inference contexts for each prompt.
        #
        # Rerunning this script overwrites the existing
        # workload-specific text file.
        output_file.write_text(
            "\n\n".join(prompts) + "\n",
            encoding="utf-8",
        )

        # Report the workload name, number of included prompts,
        # approximate whitespace-separated word count, and
        # destination of the generated text file.
        #
        # The word count is a diagnostic measurement only.
        # It is not the number of model tokenizer tokens or
        # the number of token positions scored during KL
        # divergence evaluation.
        print(f"Task: {task}")
        print(f"Prompts: {len(prompts)}")
        print(f"Words: {sum(len(p.split()) for p in prompts)}")
        print(f"Output: {output_file}")
        print()


# ============================================================
# 3. PROGRAM ENTRY POINT
# ============================================================

# Prepare all three Phase 5A workload text files when this
# script is executed directly.
if __name__ == "__main__":
    prepare_phase5a_texts()