"""Find a GSM8K question that shows imatrix recovery on one example.

    python -m rohan.demo.pick_question

Candidates are the sweep questions (test IDs 0-99) that BF16 answered
correctly in rohan/results/Llama_Pure_Sweep. Each is asked to plain Q3_K_M and
to Q3_K_M + math imatrix with the sweep's zero-shot prompt and greedy
decoding. Prints the questions where plain Q3 is wrong and imatrix Q3 is right.
"""
import json

import requests
from datasets import load_dataset

from rohan.analyze_findings import NEW_QUESTION, last_number, normalize
from rohan.demo.make_imatrix_demo import Q3, Q3_IMATRIX
from rohan.run_long_context import BASE, GSM8K_MAX_TOKENS, GSM8K_STOP, start_server, stop_server

SWEEP_BF16 = BASE.project_root / "results" / "Llama_Pure_Sweep" / "BF16-pure-sweep" / "samples.json"
OUT = BASE.project_root / "demo" / "recorded" / "candidates.json"


def prompt(question: str) -> str:
    return f"Question: {question}\nAnswer:"   # lm-eval gsm8k zero-shot


def first_answer_correct(text: str, target: str) -> bool:
    """Score the first answer only, so a run-on extra question can't flip it."""
    return normalize(last_number(NEW_QUESTION.split(text)[0])) == normalize(target)


def bf16_correct_ids() -> list[int]:
    rows = json.loads(SWEEP_BF16.read_text())["gsm8k"]
    return sorted(int(r["doc_id"]) for r in rows if r["filter"] == "flexible-extract" and r["exact_match"])


def ask_all(model, ids, docs) -> dict[int, str]:
    config = BASE.with_overrides(experiment="Demo_imatrix", name=model.stem,
                                 model_file=model, context_size=1024)
    process, log, _ = start_server(config)
    try:
        answers = {}
        for i in ids:
            response = requests.post(f"{config.base_url}/v1/completions", timeout=300, json={
                "prompt": prompt(docs[i]["question"]), "max_tokens": GSM8K_MAX_TOKENS,
                "temperature": 0, "stop": GSM8K_STOP}).json()
            answers[i] = response["choices"][0]["text"].strip()
            print(f"  {model.stem} q{i}: {'ok ' if first_answer_correct(answers[i], docs[i]['answer']) else 'BAD'}")
        return answers
    finally:
        stop_server(process, log)


def main() -> None:
    docs = load_dataset("openai/gsm8k", "main", split="test").select(range(100))
    ids = bf16_correct_ids()
    print(f"{len(ids)} candidates where BF16 was correct: {ids}")
    plain = ask_all(Q3, ids, docs)
    imatrix = ask_all(Q3_IMATRIX, ids, docs)
    rows = [{"doc_id": i, "question": docs[i]["question"], "target": docs[i]["answer"],
             "q3": plain[i], "q3_imatrix": imatrix[i],
             "q3_correct": first_answer_correct(plain[i], docs[i]["answer"]),
             "q3_imatrix_correct": first_answer_correct(imatrix[i], docs[i]["answer"])} for i in ids]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=2))
    good = [r for r in rows if r["q3_imatrix_correct"] and not r["q3_correct"]]
    print(f"\nQ3 correct {sum(r['q3_correct'] for r in rows)}/{len(rows)}, "
          f"Q3+imatrix correct {sum(r['q3_imatrix_correct'] for r in rows)}/{len(rows)}")
    print(f"Recovered by imatrix: {[r['doc_id'] for r in good]}")
    for r in good:
        print(f"\n--- q{r['doc_id']} ({len(r['question'])} chars)\n{r['question']}\n"
              f"Q3: {r['q3'][:200]!r}\nQ3+imatrix: {r['q3_imatrix'][:200]!r}")


if __name__ == "__main__":
    main()
