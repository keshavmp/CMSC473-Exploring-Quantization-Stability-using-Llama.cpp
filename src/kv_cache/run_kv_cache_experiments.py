"""Run workload-based KV-cache quantization experiments.

Evaluate benchmark quality, prompt processing throughput, and server
memory usage across different key and value cache precisions using
Llama-3.2-1B-Instruct with Q2_K weight quantization.

Each invocation evaluates one benchmark with a configurable context
capacity, sample limit, and inference backend.

Usage:
    python -m src.kv_cache.run_kv_cache_experiments --help
    python -m src.kv_cache.run_kv_cache_experiments --task arc_easy --k-type q8_0 --v-type q8_0 --context 4096 --limit 50

Output:
    JSON results organized by backend and benchmark task, containing
    quality scores, performance metrics, memory measurements, and
    sample verification metadata.
"""

import json
import socket
import subprocess
import time
import threading
import lm_eval
import psutil
import requests
import argparse
from pathlib import Path

try:
    from src.config import Config
except ModuleNotFoundError:
    from config import Config


STARTUP_TIMEOUT_SECONDS = 120


# ============================================================
# 1. CONFIGURATION
# ============================================================

def parse_args():
    """Parse and validate workload experiment parameters."""
    parser = argparse.ArgumentParser(
        description="Run a llama.cpp KV-cache quantization experiment"
    )

    # Key and value cache precisions are independent variables.
    parser.add_argument(
        "--k-type",
        default="f16",
        choices=["f16", "q8_0", "q4_0"],
        help="KV-cache key precision",
    )

    parser.add_argument(
        "--v-type",
        default="f16",
        choices=["f16", "q8_0", "q4_0"],
        help="KV-cache value precision",
    )

    # Context capacity is held fixed when studying task type.
    parser.add_argument(
        "--context",
        type=int,
        default=4096,
        choices=[4096, 8192, 16384],
        help="Configured context capacity",
    )

    # Select exactly one benchmark task per invocation.
    parser.add_argument(
        "--task",
        default="arc_easy",
        choices=[
            "arc_easy",
            "gsm8k",
            "ifeval",
            "mmlu_college_computer_science",
            "mathqa",
        ],
        help="lm-eval task to run",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of evaluation samples",
    )

    # Select CPU or Metal GPU execution.
    parser.add_argument(
        "--backend",
        default="cpu",
        choices=["cpu", "metal"],
        help="Inference backend",
    )

    # Optional custom output directory.
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Optional custom experiment results directory",
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1")

    return args


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def get_metric(metrics_text, metric_name):
    """Return a metric value, or None if it is missing."""
    prefix = metric_name + " "

    # Find the line beginning with the requested metric name.
    for line in metrics_text.splitlines():
        if line.startswith(prefix):
            try:
                return float(line.split()[-1])
            except (ValueError, IndexError):
                return None

    # A missing or malformed metric should not crash parsing.
    return None


def read_metrics(base_url):
    """Fetch Prometheus metrics from llama-server."""

    response = requests.get(
        f"{base_url}/metrics",
        timeout=5,
    )

    response.raise_for_status()

    return response.text


def metric_delta(before_text, after_text, metric_name):
    """Calculate the difference between two cumulative metrics."""

    before = get_metric(before_text, metric_name)
    after = get_metric(after_text, metric_name)

    if before is None or after is None:
        return None

    delta = after - before

    # Avoid returning a negative difference.
    return delta if delta >= 0 else None


def build_server_command(
    server_binary, model, *, port, context_size, gpu_layers, k_type, v_type,
):
    """Build the llama-server arguments for this cache configuration."""
    return [
        server_binary,
        "-m", model,
        "--port", str(port),
        "--ctx-size", str(context_size),
        "--n-gpu-layers", str(gpu_layers),
        "--cache-type-k", k_type,
        "--cache-type-v", v_type,
        "--metrics",
    ]


def build_performance(before_text, after_text, evaluation_wall_seconds):
    """Summarize performance metrics for the evaluation window.

    Differences between cumulative server counters isolate token
    counts and processing time associated with the evaluation.
    """
    # --------------------------------------------------------
    # Prompt-processing metrics
    # --------------------------------------------------------

    prompt_tokens = metric_delta(
        before_text,
        after_text,
        "llamacpp:prompt_tokens_total",
    )

    prompt_seconds = metric_delta(
        before_text,
        after_text,
        "llamacpp:prompt_seconds_total",
    )

    if (
        prompt_tokens is not None
        and prompt_seconds is not None
        and prompt_seconds > 0
    ):
        prompt_tokens_per_second = (
            prompt_tokens / prompt_seconds
        )
    else:
        prompt_tokens_per_second = None

    # Maximum sequence length observed by llama-server.
    max_observed_sequence_length = get_metric(
        after_text,
        "llamacpp:n_tokens_max",
    )

    # --------------------------------------------------------
    # Generation metrics
    # --------------------------------------------------------

    # The server's generation-time metric has produced implausible
    # values in previous runs. Keep token counts for diagnostics,
    # but do not report throughput until timing is validated.

    generation_tokens = metric_delta(
        before_text,
        after_text,
        "llamacpp:tokens_predicted_total",
    )

    # Diagnostic only: server timing has not been validated.
    generation_seconds_raw = metric_delta(
        before_text,
        after_text,
        "llamacpp:tokens_predicted_seconds_total",
    )

    generation_tokens_per_second = None

    return {
        "prompt_tokens": prompt_tokens,
        "generation_tokens": generation_tokens,
        "prompt_seconds": prompt_seconds,
        "generation_seconds_raw_unvalidated": generation_seconds_raw,
        "prompt_tokens_per_second": prompt_tokens_per_second,
        "generation_tokens_per_second": generation_tokens_per_second,
        "max_observed_sequence_length": max_observed_sequence_length,
        "evaluation_wall_seconds": evaluation_wall_seconds,
    }


def main() -> None:
    """Launch llama-server, evaluate a benchmark, collect metrics,
    save experiment results, and clean up server resources.
    """
    args = parse_args()
    cfg = Config(results_group="kv_cache")

    # Resolve model, server executable, API address, and port
    # from the shared project configuration.

    model = str(
        cfg.models_dir / "Llama-3.2-1B-Instruct-Q2_K.gguf"
    )

    server_binary = str(cfg.llama_server)
    base_url = cfg.base_url
    port = int(cfg.port)

    k_type = args.k_type
    v_type = args.v_type
    context_limit = args.context

    task_name = args.task
    tasks = [task_name]

    # Configure GPU offloading based on the selected backend.
    # The layer count requests offloading rather than confirming it.
    backend = args.backend
    gpu_layers = 0 if backend == "cpu" else 99

    sample_limit = args.limit

    # ============================================================
    # 3. VALIDATE SETUP
    # ============================================================

    # Fail early if the configured model or server binary is missing.
    if not Path(model).is_file():
        raise FileNotFoundError(f"Model file not found: {model}")

    if not Path(server_binary).is_file():
        raise FileNotFoundError(
            f"llama-server binary not found: {server_binary}"
        )


    print("Experiment configuration")
    print(f"Model: {model}")
    print(f"K cache: {k_type}")
    print(f"V cache: {v_type}")
    print(f"Context limit: {context_limit}")
    print(f"Tasks: {tasks}")
    print(f"Backend: {backend}")
    print(f"GPU layers requested: {gpu_layers}")
    print(f"Sample limit: {sample_limit}")


    # Refuse to use a port that already has a server running.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(
                f"Port {port} is already in use. "
                "Identify and stop the existing server first."
            )


    # ============================================================
    # 4. SERVER SETUP
    # ============================================================

    # Launch llama-server as a separate operating-system process.
    # Each run gets the selected backend, K/V precision,
    # and context capacity.

    server_command = build_server_command(
        server_binary, model, port=port, context_size=context_limit,
        gpu_layers=gpu_layers, k_type=k_type, v_type=v_type,
    )

    server = None
    server_process = None
    memory_thread = None

    baseline_rss_mb = None
    peak_memory_mb = 0.0
    stop_memory_monitor = threading.Event()


    def monitor_memory():
        """Track peak observed server RSS during the evaluation."""
        nonlocal peak_memory_mb

        # Sample the llama-server process's resident memory while it
        # is running, keeping track of the largest observed value.
        while (
            server.poll() is None
            and not stop_memory_monitor.is_set()
        ):
            try:
                memory_mb = (
                    server_process.memory_info().rss
                    / (1024 * 1024)
                )

                peak_memory_mb = max(
                    peak_memory_mb,
                    memory_mb,
                )

            except psutil.NoSuchProcess:
                break

            # Sample approximately every 100 milliseconds.
            stop_memory_monitor.wait(0.1)


    # ============================================================
    # 5. RUN EXPERIMENT
    # ============================================================

    try:
        print("\nStarting server...")

        server = subprocess.Popen(server_command)
        server_process = psutil.Process(server.pid)

        # Wait for the server to become ready, with a timeout.
        print("Waiting for server...")

        startup_deadline = (
            time.monotonic() + STARTUP_TIMEOUT_SECONDS
        )

        while True:
            if server.poll() is not None:
                raise RuntimeError(
                    "llama-server exited before becoming ready. "
                    "Check the server path, model path, and port."
                )

            if time.monotonic() >= startup_deadline:
                raise TimeoutError(
                    "llama-server did not become ready within "
                    f"{STARTUP_TIMEOUT_SECONDS} seconds."
                )

            try:
                # A successful response confirms the API is available.
                response = requests.get(
                    f"{base_url}/v1/models",
                    timeout=2,
                )

                if response.status_code == 200:
                    break

            except requests.exceptions.RequestException:
                # The server may still be starting up; try again.
                pass

            time.sleep(1)

        print("Server is ready!")

        # Measure baseline RSS after model loading so the memory
        # increase reflects additional observed memory during evaluation.
        baseline_rss_mb = (
            server_process.memory_info().rss
            / (1024 * 1024)
        )

        peak_memory_mb = baseline_rss_mb

        # Start memory monitoring.
        memory_thread = threading.Thread(
            target=monitor_memory,
            daemon=True,
        )

        memory_thread.start()

        # Metrics before evaluation.
        before_experiment_metrics = read_metrics(base_url)

        # --------------------------------------------------------
        # Run evaluation
        # --------------------------------------------------------

        print("Running evaluation...")

        evaluation_start = time.perf_counter()

        # Evaluate the selected task through the running llama-server.
        # Use zero few-shot examples, a fixed sample limit, batch size 1,
        # and a fixed random seed for reproducibility where applicable.

        model_args = (
            f"base_url={base_url},timeout=600"
        )

        # Preserve workload-specific generation settings.
        if task_name == "gsm8k":
            model_args += ",max_gen_toks=512"

        elif task_name == "ifeval":
            model_args += ",parallel=1"

        results = lm_eval.simple_evaluate(
            model="gguf",
            model_args=model_args,
            tasks=tasks,
            num_fewshot=0,
            limit=sample_limit,
            batch_size=1,
            torch_random_seed=0,
            log_samples=True,
        )

        evaluation_wall_seconds = (
            time.perf_counter() - evaluation_start
        )

        print("Evaluation complete!")

        # Metrics after evaluation.
        after_experiment_metrics = read_metrics(base_url)

        performance = build_performance(
            before_experiment_metrics, after_experiment_metrics, evaluation_wall_seconds,
        )

        # --------------------------------------------------------
        # Memory results
        # --------------------------------------------------------

        memory = {
            "baseline_rss_mb": baseline_rss_mb,
            "peak_rss_mb": peak_memory_mb,
            "peak_rss_delta_mb": (
                peak_memory_mb - baseline_rss_mb
            ),
            "measurement_note": (
                "RSS measures llama-server process resident memory, "
                "not KV-cache-only memory or total GPU memory usage."
            ),
        }

        # --------------------------------------------------------
        # Sample verification
        # --------------------------------------------------------

        # Record actual sample counts and document IDs to support
        # consistent benchmark comparisons across cache configurations.
        evaluated_samples = results.get("samples", {}).get(task_name)

        if evaluated_samples is not None:
            actual_sample_count = len(evaluated_samples)

            sample_ids = [
                sample.get("doc_id")
                for sample in evaluated_samples
            ]

            if actual_sample_count != sample_limit:
                print(
                    f"WARNING: Requested {sample_limit} samples, "
                    f"but evaluated {actual_sample_count}."
                )

            if any(sample_id is None for sample_id in sample_ids):
                print("WARNING: Some sample IDs are missing.")

        else:
            actual_sample_count = None
            sample_ids = []

            print(
                "WARNING: lm_eval returned no sample logs "
                f"for {task_name}."
            )

        # --------------------------------------------------------
        # Combine results
        # --------------------------------------------------------

        result = {
            "model": model,
            "weight_quant": "Q2_K",
            "k_type": k_type,
            "v_type": v_type,
            "context_limit": context_limit,
            "tasks": tasks,
            "backend": backend,
            "gpu_layers_requested": gpu_layers,
            "sample_limit": sample_limit,
            "actual_sample_count": actual_sample_count,
            "sample_ids": sample_ids,
            "quality": results["results"],
            "performance": performance,
            "memory": memory,
        }

        # --------------------------------------------------------
        # Save results
        # --------------------------------------------------------

        # Use a custom results root if provided.
        # Otherwise preserve the existing workload experiment
        # directory structure for compatibility with reporting scripts.

        results_root = (
            Path(args.results_dir)
            if args.results_dir is not None
            else cfg.results_dir / "task21_kv_workloads"
        )

        results_dir = results_root / backend / task_name

        results_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Optional sample-level debugging.
        # if "samples" in results:
        #     sample_path = (
        #         results_dir
        #         / (
        #             f"{k_type}_{v_type}_{task_name}_"
        #             f"{context_limit}_n{sample_limit}_samples.json"
        #         )
        #     )
        #     with open(sample_path, "w", encoding="utf-8") as f:
        #         json.dump(results["samples"], f, indent=2)
        #     print(f"Saved evaluation samples to: {sample_path}")
        # else:
        #     print("WARNING: lm_eval returned no logged samples.")

        # Include the sample limit so that smoke tests with smaller
        # sample limits do not overwrite full evaluation results.

        filename = (
            results_dir
            / (
                f"{k_type}_{v_type}_{task_name}_"
                f"{context_limit}_n{sample_limit}.json"
            )
        )

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        # --------------------------------------------------------
        # Print results
        # --------------------------------------------------------

        print("\n" + "=" * 60)
        print("EXPERIMENT RESULTS")
        print("=" * 60)

        print(f"Backend: {backend}")
        print(f"GPU layers requested: {gpu_layers}")
        print(f"Sample limit: {sample_limit}")
        print(f"Actual sample count: {actual_sample_count}")

        print(f"Quality: {results['results']}")
        print(f"Prompt tok/s: {performance['prompt_tokens_per_second']}")
        print("Generation tok/s: not measured reliably")

        print(
            f"Evaluation wall time: "
            f"{evaluation_wall_seconds:.2f} seconds"
        )

        print(
            f"Max observed sequence length: "
            f"{performance['max_observed_sequence_length']}"
        )

        print(f"Baseline RSS: {baseline_rss_mb:.2f} MB")
        print(f"Peak RSS: {peak_memory_mb:.2f} MB")

        print(
            f"Peak RSS delta: "
            f"{peak_memory_mb - baseline_rss_mb:.2f} MB"
        )

        print(f"Saved results to: {filename}")
        print("=" * 60)

    finally:
        # Clean up resources even if evaluation or result saving fails.
        stop_memory_monitor.set()

        if memory_thread is not None:
            memory_thread.join(timeout=2)

        # Stop the server started by this runner.
        if server is not None and server.poll() is None:
            print("\nStopping server...")

            server.terminate()

            try:
                server.wait(timeout=10)

            except subprocess.TimeoutExpired:
                print("Server did not terminate; killing it.")
                server.kill()
                server.wait()

        print("Experiment cleanup complete.")


if __name__ == "__main__":
    main()