"""Side-by-side demo: BF16 vs Q3_K_M vs Q3_K_M + math imatrix on one GSM8K question.

    python -m rohan.demo.side_by_side --doc-id 48 79 [--record]

The recorded demo asks questions 48 then 79, with a running score per model.
q48: Q3_K_M says 6 pieces (wrong), the imatrix model 8 (right). BF16 opens
     with "6" but works it out to 8, which the last-number rule scores right.
q79: BF16 $70 (right), Q3_K_M $80 (wrong), Q3_K_M + math imatrix $70 (right).
Found by rohan.demo.pick_question. Other recovered questions (32, 53, 63, 91)
are scored right but open with a wrong number on screen, so they are not used.

Starts three llama-servers (2 threads each), waits for Enter so the screen
recording starts clean, then streams the same zero-shot prompt to all three at
once. Each answer's first final number is checked against the gold answer.
Each panel also shows the model's top candidate tokens, with probabilities,
at the first number it wrote (q79: BF16 70 30%, Q3 80 16% with 70 at 11%,
imatrix 70 15%).
The footer quotes the team's 1,000-question imatrix study.
"""
import argparse
import csv
import json
import math
import re
import socket
import subprocess
import threading
import time

import requests
from datasets import load_dataset
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from rohan.analyze_findings import NEW_QUESTION, last_number, normalize
from rohan.demo.make_imatrix_demo import BF16, Q3, Q3_IMATRIX
from rohan.demo.pick_question import prompt
from rohan.run_family_sweep import tool
from rohan.run_long_context import BASE, GSM8K_MAX_TOKENS, GSM8K_STOP

TABLES = BASE.project_root.parent / "results" / "imatrix_recovery_tables"
PUBLISHED = BASE.project_root.parent / "results" / "published" / "precision_summary.csv"
RECORDED = BASE.project_root / "demo" / "recorded"
TOP_K = 10   # candidate tokens recorded per step

MODELS = [  # label, file, port, border color
    ("BF16  (full precision)", BF16, 8091, "white"),
    ("Q3_K_M  (3-bit, no imatrix)", Q3, 8092, "red"),
    ("Q3_K_M + math imatrix  (3-bit)", Q3_IMATRIX, 8093, "green"),
]


def study_numbers() -> dict:
    """GSM8K (1,000 Q) and output KL from the team's imatrix recovery tables."""
    gsm = {(r["model"], r["precision"], r["variant"]): r for r in csv.DictReader(open(TABLES / "benchmark_by_task.csv"))
           if r["task"] == "gsm8k"}
    kl = {(r["model"], r["precision"]): r for r in csv.DictReader(open(TABLES / "output_recovery.csv"))}
    bf16 = next(r for r in csv.DictReader(open(PUBLISHED)) if r["precision"] == "BF16")
    q3 = gsm[("Llama", "Q3", "math")]
    return {"bf16": float(bf16["gsm8k_pct"]), "q3": float(q3["control_score_pct"]),
            "q3_imatrix": float(q3["score_pct"]),
            "kl_plain": float(kl[("Llama", "Q3")]["control_error"]),
            "kl_imatrix": float(kl[("Llama", "Q3")]["error"])}


def start(model, port, processes) -> None:
    """Start a server and wait until it is ready. The process is added to
    `processes` before waiting, so the caller's cleanup stops it even on failure."""
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is in use")
    process = subprocess.Popen(
        [str(tool("llama-server")), "--model", str(model), "--ctx-size", "1024", "--threads", "2",
         "--parallel", "1", "--n-gpu-layers", "0", "--cache-ram", "0", "--port", str(port)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    processes.append(process)
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{model.name} exited during startup")
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=1).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)   # /health answers 503 while the model loads
    raise TimeoutError(f"{model.name} did not start")


def stream(port, text_prompt, state) -> None:
    """Native /completion endpoint: same greedy output as /v1/completions, plus
    the top candidate tokens and their probabilities at every step."""
    start_time = time.monotonic()
    with requests.post(f"http://127.0.0.1:{port}/completion", stream=True, timeout=600, json={
            "prompt": text_prompt, "n_predict": GSM8K_MAX_TOKENS, "temperature": 0,
            "stop": GSM8K_STOP, "stream": True, "n_probs": TOP_K}) as response:
        for line in response.iter_lines():
            if not line.startswith(b"data: "):
                continue
            chunk = json.loads(line[6:])
            state["text"] += chunk.get("content", "")
            for step in chunk.get("completion_probabilities", []):
                state["tokens"] += 1
                if state["first_number"] is None and re.search(r"\d", step["token"]):
                    state["first_number"] = [(t["token"].strip(), math.exp(t["logprob"]))
                                             for t in step["top_logprobs"]]
    state["seconds"] = time.monotonic() - start_time
    state["done"] = True


def candidates_line(state, gold) -> Text:
    """Top candidates at the first number the model wrote; the gold answer in green."""
    line = Text("Odds, 1st number:  ", style="dim")
    gold_token = gold[:3]   # Llama 3 splits numbers into chunks of up to 3 digits
    shown = state["first_number"][:3]
    for n, (token, p) in enumerate(shown):
        line.append(f"{token} {p:.0%}", style="bold green" if token == gold_token else "")
        if n < len(shown) - 1:
            line.append("  ·  ", style="dim")
    if all(token != gold_token for token, _ in shown):
        p = next((p for token, p in state["first_number"] if token == gold_token), None)
        line.append(f"   ({gold_token}: {p:.0%})" if p is not None else f"   ({gold_token}: <top {TOP_K})",
                    style="green")
    return line


def is_correct(state, gold) -> bool:
    return normalize(last_number(NEW_QUESTION.split(state["text"])[0])) == gold


def token_ids(port, text_prompt) -> list[int]:
    """The prompt as the model reads it, with the start-of-text token the
    server adds to every completion. Same tokenizer in all three files."""
    return requests.post(f"http://127.0.0.1:{port}/tokenize", timeout=30,
                         json={"content": text_prompt, "add_special": True}).json()["tokens"]


def render(question, gold, states, numbers, position, tally, ids) -> Group:
    """`position` is (question number, total); `tally` holds one list of
    per-model correctness per finished question; `ids` are the prompt's token IDs."""
    header_text = Text(question, style="bold")
    header_text.append(f"\n\nModel input, {len(ids)} token IDs:  ", style="dim")
    header_text.append(", ".join(map(str, ids)), style="cyan")
    header = Panel(header_text, border_style="cyan",
                   title=f"GSM8K question {position[0]} of {position[1]}  ·  same prompt, greedy decoding")
    columns = Table.grid(expand=True, padding=(0, 1))
    for _ in MODELS:
        columns.add_column(ratio=1)
    panels = []
    for i, ((label, model, _, color), state) in enumerate(zip(MODELS, states)):
        body = Text(state["text"].strip() or "…")
        if state["done"]:
            answer = normalize(last_number(NEW_QUESTION.split(state["text"])[0]))
            ok = is_correct(state, gold)
            body.append(f"\n\nFinal answer: {answer or '—'}  ", style="bold")
            body.append("✓ correct" if ok else "✗ wrong", style="bold green" if ok else "bold red")
            if state["first_number"]:
                body.append("\n")
                body.append(candidates_line(state, gold))
        size = f"{model.stat().st_size / 1024**3:.2f} GB"
        if state["done"]:
            size += f"  ·  answer {state['tokens']} tokens"
        score = f"   ·   score {sum(row[i] for row in tally)}/{len(tally)}" if tally else ""
        panels.append(Panel(body, title=f"[bold]{label}[/]", subtitle=size + score, border_style=color, height=15))
    columns.add_row(*panels)
    footer = Text.assemble(
        ("Team imatrix study, 1,000 GSM8K questions:  ", "bold"),
        f"BF16 {numbers['bf16']:.1f}%   ·   Q3_K_M {numbers['q3']:.1f}%   ·   ",
        (f"Q3_K_M + math imatrix {numbers['q3_imatrix']:.1f}%", "bold green"),
        f"\nOutput KL from BF16:  {numbers['kl_plain']:.2f} → {numbers['kl_imatrix']:.2f}"
        f"  ({1 - numbers['kl_imatrix'] / numbers['kl_plain']:.0%} of the error recovered)"
        "   ·   Same file size: the imatrix only guides how weights are rounded")
    return Group(header, columns, Panel(footer, border_style="cyan"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc-id", type=int, nargs="+", required=True,
                        help="GSM8K test question id(s), asked one after another")
    parser.add_argument("--pause", type=float, default=4, help="seconds to hold each finished question")
    parser.add_argument("--record", action="store_true", help="save the answers to rohan/demo/recorded/")
    args = parser.parse_args()

    dataset = load_dataset("openai/gsm8k", "main", split="test")
    docs = [dataset[i] for i in args.doc_id]
    numbers = study_numbers()
    processes = []
    try:
        for _, model, port, _ in MODELS:
            print(f"Loading {model.name} ...")
            start(model, port, processes)
        input("All three models loaded. Start the screen recording, then press Enter. ")
        tally, runs = [], []
        with Live(refresh_per_second=8, screen=True) as live:
            for n, doc in enumerate(docs, 1):
                gold = normalize(doc["answer"])
                states = [{"text": "", "tokens": 0, "done": False, "seconds": None, "first_number": None}
                          for _ in MODELS]
                ids = token_ids(MODELS[0][2], prompt(doc["question"]))
                frame = lambda: render(doc["question"], gold, states, numbers, (n, len(docs)), tally, ids)  # noqa: E731
                threads = [threading.Thread(target=stream, args=(port, prompt(doc["question"]), state), daemon=True)
                           for (_, _, port, _), state in zip(MODELS, states)]
                for thread in threads:
                    thread.start()
                while any(thread.is_alive() for thread in threads):
                    live.update(frame())
                    time.sleep(0.12)
                tally.append([is_correct(state, gold) for state in states])
                live.update(frame())
                runs.append({"doc_id": args.doc_id[n - 1], "question": doc["question"], "gold": gold,
                             "token_ids": ids,
                             "answers": {label: state for (label, *_), state in zip(MODELS, states)}})
                time.sleep(args.pause if n < len(docs) else 8)   # hold the final frame longer
        if args.record:
            RECORDED.mkdir(parents=True, exist_ok=True)
            out = RECORDED / f"side_by_side_q{'_'.join(map(str, args.doc_id))}.json"
            out.write_text(json.dumps({"study": numbers, "runs": runs}, indent=2))
            print(f"Saved {out}")
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    main()
