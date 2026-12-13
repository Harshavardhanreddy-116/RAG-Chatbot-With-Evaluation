"""Evaluate retrieval and answers on 25 questions (21 answerable, 4 that the help centre cannot answer).

Usage:
    python evaluate.py --retrieval-only        # BM25 only, no API key needed
    python evaluate.py                         # BM25 vs embeddings vs hybrid retrieval, then answers (needs GEMINI_API_KEY)
    python evaluate.py --judge                 # also an LLM judge for faithfulness (one extra call per answer)

Retrieval metrics: Hit@1, Hit@3 (is the right section in the top 1 / top 3?) and MRR.
Answer metrics:
    correctness     answer contains every expected fact (numbers, key words)
    refusal         unanswerable questions get the "I don't have that information" reply
    false refusal   answerable questions wrongly refused
    citation        answer cites the right section id
    faithfulness    (with --judge) an LLM judge confirms every claim is supported by the retrieved context
Writes eval_results.md and eval_details.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from rag import BM25,Retriever, build_prompt, cited_sources, generate, load_chunks, rrf

HERE = Path(__file__).resolve().parent
EVAL = json.loads((HERE / "eval_set.json").read_text(encoding="utf-8"))


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("’", "'"))


def is_refusal(answer: str) -> bool:
    a = normalise(answer)
    return "don't have that information" in a or "do not have that information" in a


def retrieval_metrics(ranked_ids: list[list[str]], gold: list[str]) -> dict:
    hit1 = hit3 = rr = 0.0
    for ids, g in zip(ranked_ids, gold):
        if g in ids:
            pos = ids.index(g)
            hit1 += pos == 0
            hit3 += pos < 3
            rr += 1 / (pos + 1)
    n = len(gold)
    return {"Hit@1": hit1 / n, "Hit@3": hit3 / n, "MRR": rr / n}


def rankings(score_fn, chunks, questions) -> list[list[str]]:
    return [[chunks[i].id for i in np.argsort(-score_fn(q))] for q in questions]


JUDGE = """You are checking a support bot. Context:
{context}

Answer given: {answer}

Is every factual claim in the answer supported by the context? Reply with one word: YES or NO."""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    chunks = load_chunks()
    answerable = [e for e in EVAL if e["section"]]
    questions, gold = [e["question"] for e in answerable], [e["section"] for e in answerable]

    lines = ["# RAG evaluation results", "",
             f"{len(chunks)} help-centre sections, {len(EVAL)} questions "
             f"({len(answerable)} answerable, {len(EVAL) - len(answerable)} not answerable).", "",
             "## Retrieval (answerable questions)", "", "| Retriever | Hit@1 | Hit@3 | MRR |", "|---|---|---|---|"]
    bm25 = BM25(chunks)
    results = {"BM25": retrieval_metrics(rankings(bm25.scores, chunks, questions), gold)}
    if not args.retrieval_only:
        emb = Retriever(chunks, "embeddings").emb
        results["Gemini embeddings"] = retrieval_metrics(rankings(emb.scores, chunks, questions), gold)
        results["Hybrid (RRF)"] = retrieval_metrics(
            rankings(lambda q: rrf([bm25.scores(q), emb.scores(q)]), chunks, questions), gold)
    for name, m in results.items():
        lines.append(f"| {name} | {m['Hit@1']:.2f} | {m['Hit@3']:.2f} | {m['MRR']:.2f} |")
        print(name, {k: round(v, 3) for k, v in m.items()})

    if not args.retrieval_only:
        mode = "hybrid"
        retriever = Retriever(chunks, mode)
        rows = []
        for e in EVAL:
            top = retriever.search(e["question"], args.k)
            prompt = build_prompt(e["question"], top)
            t0 = time.time()
            answer = generate(prompt)
            latency = time.time() - t0
            refused = is_refusal(answer)
            row = {"question": e["question"], "answerable": bool(e["section"]), "answer": answer,
                   "retrieved": " ".join(c.id for c in top), "refused": refused, "latency_s": round(latency, 2)}
            if e["section"]:
                row["correct"] = (not refused) and all(normalise(s) in normalise(answer) for s in e["must_include"])
                row["cited_right_section"] = e["section"] in cited_sources(answer)
            if args.judge and not refused:
                context = "\n".join(c.text for c in top)
                verdict = generate(JUDGE.format(context=context, answer=answer))
                row["faithful"] = verdict.strip().upper().startswith("YES")
            rows.append(row)
            print(f"{'OK ' if row.get('correct', refused) else 'XX '} {e['question']}  ->  {answer[:90]}")

        ans = [r for r in rows if r["answerable"]]
        unans = [r for r in rows if not r["answerable"]]
        lines += ["", f"## Answers ({mode} retrieval, top {args.k}, model {os.getenv('GEMINI_MODEL', 'gemini-flash-latest')})", "",
                  "| Metric | Value |", "|---|---|",
                  f"| Correctness (answerable) | {np.mean([r['correct'] for r in ans]):.0%} |",
                  f"| Citation of the right section | {np.mean([r['cited_right_section'] for r in ans]):.0%} |",
                  f"| False refusals (answerable) | {np.mean([r['refused'] for r in ans]):.0%} |",
                  f"| Correct refusals (unanswerable) | {np.mean([r['refused'] for r in unans]):.0%} |",
                  f"| Median latency | {np.median([r['latency_s'] for r in rows]):.2f} s |"]
        judged = [r["faithful"] for r in rows if "faithful" in r]
        if judged:
            lines.append(f"| Faithfulness (LLM judge) | {np.mean(judged):.0%} |")
        with open(HERE / "eval_details.csv", "w", newline="", encoding="utf-8") as f:
            keys = sorted({k for r in rows for k in r})
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    lines.append("")
    (HERE / "eval_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nWrote eval_results.md" + ("" if args.retrieval_only else " and eval_details.csv"))


if __name__ == "__main__":
    main()
