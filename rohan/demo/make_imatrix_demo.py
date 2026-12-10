"""Build the files for the imatrix-recovery demo video.

    python -m rohan.demo.make_imatrix_demo

1. Math calibration text: the same 300 GSM8K *train* examples (seed 42) and
   Llama-3 chat format as the team's imatrix study (src/imatrix.py).
2. A math importance matrix from the BF16 model, with the same llama-imatrix
   flags as src/imatrix.make_imatrix.
3. Two standard (not --pure) Q3_K_M files from BF16: one plain, one with the
   imatrix. Their tensor types are identical, so the files are the same size.
"""
import subprocess

from rohan.run_family_sweep import BASE, tool
from src.imatrix import get_math_examples

MODELS = BASE.models_dir / "llama"
BF16 = MODELS / "Llama-3.2-1B-Instruct-BF16.gguf"
CALIBRATION = BASE.project_root / "data" / "calibration" / "math.txt"
IMATRIX = MODELS / "imatrix" / "math.imatrix.gguf"
Q3 = MODELS / "Llama-3.2-1B-Instruct-Q3_K_M.gguf"
Q3_IMATRIX = MODELS / "Llama-3.2-1B-Instruct-Q3_K_M-imatrix-math.gguf"


def write_calibration() -> None:
    if CALIBRATION.is_file():
        return
    CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
    # Same layout as src/imatrix.save_calibration_text.
    CALIBRATION.write_text("<|begin_of_text|>\n\n" + "\n\n".join(get_math_examples()), encoding="utf-8")


def make_imatrix() -> None:
    if IMATRIX.is_file():
        return
    IMATRIX.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(tool("llama-imatrix")), "--model", str(BF16), "--file", str(CALIBRATION),
                    "--output-file", str(IMATRIX), "--output-format", "gguf",
                    "--n-gpu-layers", "0", "--parse-special", "--no-ppl"], check=True)


def quantize(output, imatrix=None) -> None:
    if output.is_file():
        return
    command = [str(tool("llama-quantize"))]
    if imatrix:
        command += ["--imatrix", str(imatrix)]
    subprocess.run(command + [str(BF16), str(output), "Q3_K_M"], check=True)


def main() -> None:
    write_calibration()
    make_imatrix()
    quantize(Q3)
    quantize(Q3_IMATRIX, IMATRIX)
    for path in (Q3, Q3_IMATRIX):
        print(f"{path.name}: {path.stat().st_size / 1024**2:.2f} MiB")


if __name__ == "__main__":
    main()
