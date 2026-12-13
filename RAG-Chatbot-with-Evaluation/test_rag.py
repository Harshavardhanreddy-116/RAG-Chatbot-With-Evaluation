"""Unit tests that need no API key.  Run:  python -m pytest -q"""
import json
from pathlib import Path

import numpy as np

from evaluate import is_refusal, retrieval_metrics
from rag import NOT_FOUND, BM25, build_prompt, cited_sources, load_chunks, rrf, tokenize

HERE = Path(__file__).resolve().parent
CHUNKS = load_chunks()


def test_chunks_one_per_section():
    assert len(CHUNKS) == 12
    assert CHUNKS[0].id == "returns-policy"
    assert len({c.id for c in CHUNKS}) == len(CHUNKS)


def test_eval_set_points_to_real_sections():
    ids = {c.id for c in CHUNKS}
    for e in json.loads((HERE / "eval_set.json").read_text(encoding="utf-8")):
        assert e["section"] is None or e["section"] in ids


def test_tokenize_drops_stopwords():
    assert tokenize("How long does a UPI refund take?") == ["long", "upi", "refund", "take"]


def test_bm25_finds_the_right_section():
    bm25 = BM25(CHUNKS)
    best = CHUNKS[int(np.argmax(bm25.scores("What is the maximum order value for COD cash on delivery?")))]
    assert best.id == "cash-on-delivery"


def test_rrf_prefers_items_ranked_high_in_both():
    fused = rrf([np.array([3.0, 2.0, 1.0]), np.array([1.0, 3.0, 2.0])])
    assert int(np.argmax(fused)) == 1


def test_retrieval_metrics():
    m = retrieval_metrics([["a", "b", "c"], ["b", "a", "c"], ["c", "b", "x"]], ["a", "a", "a"])
    assert m["Hit@1"] == 1 / 3
    assert m["Hit@3"] == 2 / 3
    assert m["MRR"] == (1 + 0.5 + 0) / 3


def test_prompt_contains_context_and_rule():
    prompt = build_prompt("q?", CHUNKS[:2])
    assert "[returns-policy]" in prompt and NOT_FOUND in prompt


def test_citations_and_refusal_parsing():
    assert cited_sources("Refunds take 1 day. [sources: refund-timelines, returns-policy]") == \
        ["refund-timelines", "returns-policy"]
    assert cited_sources("no citation") == []
    assert is_refusal(NOT_FOUND)
    assert not is_refusal("UPI refunds arrive within 1 working day.")
