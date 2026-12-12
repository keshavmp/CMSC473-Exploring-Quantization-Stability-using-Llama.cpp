"""Prepare workload inputs for downstream KV-cache KL divergence experiments.

Reuse the 50 prompts from each benchmark workload evaluated during
the local reconstruction sensitivity experiments:

    - ARC Easy
    - MathQA
    - MMLU College Computer Science

Reusing these prompts provides a common input source for comparing
local reconstruction sensitivity against downstream KL divergence.

Usage:
    python -m src.kv_layer_sensitivity.downstream_kl_divergence.prepare_kv_kl_texts

Output:
    One combined text file per workload for llama-perplexity.

This script only prepares text inputs; it does not perform
tokenization, inference, quantization, or KL divergence calculations.
"""

from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Resolve the project root from the nested script directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Root directory containing per-layer KV-cache sensitivity results.
RESULTS_DIR = (
    PROJECT_ROOT / "results" / "kv_layer_sensitivity" / "task31_kv_layer_sensitivity"
)

# Original prompts from the local reconstruction experiments.
WORKLOAD_DIR = RESULTS_DIR / "workloads"

# Keep downstream KL inputs separate from reconstruction results.
OUTPUT_DIR = RESULTS_DIR / "kl" / "phase5a" / "texts"

TASKS = [
    "arc_easy",
    "mathqa",
    "mmlu_college_computer_science",
]

# Reuse 50 prompts per workload, for a total of 150 prompts.
EXPECTED_SAMPLES = 50


# ============================================================
# 2. PREPARE WORKLOAD TEXTS
# ============================================================

def prepare_phase5a_texts():
    """Combine saved reconstruction prompts into one text file per workload.

    Validate that each workload contains exactly 50 nonempty prompts.
    The resulting files are used by run_kv_layer_kl.py for baseline
    reference generation and mixed-precision KL divergence evaluation.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for task in TASKS:

        # Sort the saved prompt paths to ensure deterministic ordering.
        # Expected structure: workloads/<task>/sample_000/prompt.txt
        prompt_files = sorted(
            (WORKLOAD_DIR / task).glob("sample_*/prompt.txt")
        )

        # Reject incomplete or unexpectedly sized workload datasets.
        if len(prompt_files) != EXPECTED_SAMPLES:
            raise ValueError(
                f"{task}: expected {EXPECTED_SAMPLES} prompts, "
                f"found {len(prompt_files)}"
            )

        # Reuse existing prompts rather than resampling the benchmarks.
        prompts = [
            path.read_text(encoding="utf-8").strip()
            for path in prompt_files
        ]

        if any(not prompt for prompt in prompts):
            raise ValueError(f"{task}: empty prompt detected")

        output_file = OUTPUT_DIR / f"{task}.txt"

        # Separate prompts with blank lines. llama-perplexity tokenizes
        # the combined text and processes it in context-sized chunks.
        # Blank lines do not force independent inference contexts.
        # Rerunning this script overwrites the existing text files.
        output_file.write_text(
            "\n\n".join(prompts) + "\n",
            encoding="utf-8",
        )

        # Word count is diagnostic only, not the model token count
        # or the number of token positions scored during KL evaluation.
        print(f"Task: {task}")
        print(f"Prompts: {len(prompts)}")
        print(f"Words: {sum(len(p.split()) for p in prompts)}")
        print(f"Output: {output_file}")
        print()


# ============================================================
# 3. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    prepare_phase5a_texts()