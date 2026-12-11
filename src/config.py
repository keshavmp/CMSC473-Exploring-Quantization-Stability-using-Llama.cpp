"""Settings for a single evaluation run.

Each Config instance describes one experiment: which model to serve, which
tasks to evaluate, and where results are written. Build as many as you need
and pass the list to src.experiment.run_experiments().
"""

from dataclasses import dataclass, field, replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_GROUPS = (
    "weight_quantization", "weight_sensitivity", "importance_matrix",
    "kv_cache", "kv_layer_sensitivity", "analysis",
)


# Default to the Windows Release build or a sibling llama.cpp checkout.
if __import__("platform").system() == "Windows":
    LLAMA_BUILD_DIR = Path(r"C:\llama.cpp\build\bin\Release")
    LLAMA_SERVER_NAME = "llama-server.exe"
else:
    LLAMA_BUILD_DIR = PROJECT_ROOT.parent / "llama.cpp" / "build" / "bin"
    LLAMA_SERVER_NAME = "llama-server"


@dataclass
class Config:
    """All settings for one evaluation run."""

    # --- Identity ---------------------------------------------------------
    # Each name gets its own results folder; use unique names for new settings.
    # The served model defaults to models/<name>.gguf (see resolve_model_file).
    name: str = "uniform-q4"
    experiment: str | None = None  # optional parent folder for a complete sweep

    # --- Repo layout ------------------------------------------------------
    project_root: Path = PROJECT_ROOT

    # --- llama.cpp binaries ----------------------------------------------
    llama_server: Path = LLAMA_BUILD_DIR / LLAMA_SERVER_NAME   # CUDA build (GPU)
    llama_imatrix: Path = LLAMA_BUILD_DIR / "llama-imatrix.exe"
    quantize_tool: Path = LLAMA_BUILD_DIR / "llama-quantize.exe"

    # --- Server -----------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8080
    context_size: int = 2048
    gpu_layers: str = 0
    server_start_timeout: int = 1200    # seconds to wait for /health
    request_workers: int = 1          # concurrent questions and server slots
    request_timeout: float = 1200      # read timeout, including queued generation
    server_log_verbosity: int = 3      # info; omits debug prompt-cache dumps

    # --- Model ------------------------------------------------------------
    # None -> models/<name>.gguf
    model_file: Path | None = None
    # BF16 checkpoint that every quantized variant is generated from.
    source_model: Path = PROJECT_ROOT / "models" / "Llama-3.2-1B-Instruct-BF16.gguf"
    # Used only when the GGUF does not already exist locally.
    hf_repo: str | None = None        # Example: "your-huggingface-org/your-gguf-repository"
    hf_filename: str | None = None    # Example: "Llama-3.2-1B-Instruct-f16.gguf"

    # --- Evaluation -------------------------------------------------------
    tasks: list[str] = field(
        default_factory=lambda: [
            "gsm8k",
            "ifeval",
            "mmlu_college_computer_science_generative",
        ]
    )
    num_examples: int | None = 300   # None evaluates all available examples
    task_sample_caps: dict[str, int | None] = field(default_factory=dict)
    quantization_type: str | None = None
    pure_quantization: bool = False
    num_fewshot: int = 0
    batch_size: int = 1

    # --- KL divergence (optional, evaluated after the server stops) --------
    kl_enabled: bool = False
    llama_perplexity: Path = LLAMA_BUILD_DIR / "llama-perplexity.exe"
    kl_text_dir: Path | None = None  # None -> held-out chat/math/code text
    kl_context_size: int = 512
    kl_chunks: int = 2              # bounded reference size per domain
    results_group: str | None = None  # study folder under results/

    def __post_init__(self) -> None:
        if self.results_group is not None and self.results_group not in RESULT_GROUPS:
            raise ValueError(f"Unknown results group: {self.results_group}")
        if self.request_workers < 1:
            raise ValueError("request_workers must be positive")
        if self.request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
        if not self.name or self.name in (".", "..") or any(char in self.name for char in "/\\:"):
            raise ValueError("Config name must be a single folder name")
        if self.experiment is not None:
            if (not self.experiment.strip() or self.experiment in (".", "..")
                    or any(char in self.experiment for char in '/\\:<>"|?*')
                    or self.experiment.endswith((".", " "))):
                raise ValueError("Experiment must be a single folder name")

    # --- Derived paths ----------------------------------------------------
    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @property
    def results_dir(self) -> Path:
        root = self.project_root / "results"
        if self.results_group is not None:
            root /= self.results_group
        return root / self.experiment if self.experiment is not None else root

    @property
    def run_dir(self) -> Path:
        return self.results_dir / self.name

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def log_file(self) -> Path:
        return self.run_dir / "server.log"

    @property
    def results_file(self) -> Path:
        return self.run_dir / "metrics.json"

    @property
    def samples_file(self) -> Path:
        return self.run_dir / "samples.json"

    # --- Helpers ----------------------------------------------------------
    def resolve_model_file(self) -> Path:
        """The GGUF to serve: explicit model_file, else models/<name>.gguf."""
        if self.model_file is not None:
            return self.model_file
        return self.models_dir / f"{self.name}.gguf"

    def with_overrides(self, **kwargs) -> "Config":
        """Return a copy of this config with some fields replaced."""
        return replace(self, **kwargs)
