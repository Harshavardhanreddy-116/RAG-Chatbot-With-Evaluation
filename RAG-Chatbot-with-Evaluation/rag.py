"""Retrieval-augmented chatbot over a help-centre document.

Pipeline:  chunk by section -> retrieve (BM25, embeddings, or hybrid) -> grounded answer with
citations from Gemini -> "I don't know" when the context does not contain the answer.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KB_PATH = HERE / "knowledge_base.md"
NOT_FOUND = "I don't have that information in the help centre."

try:  # load GEMINI_API_KEY from .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(HERE / ".env")
except ImportError:
    pass


@dataclass
class Chunk:
    id: str
    title: str
    text: str


# ---------- chunking ----------
def load_chunks(path: Path = KB_PATH) -> list[Chunk]:
    """One chunk per '## ' section; the section title is kept in the text for retrieval."""
    chunks, title, lines = [], None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            if title:
                chunks.append(_make_chunk(title, lines))
            title, lines = line[3:].strip(), []
        elif title:
            lines.append(line)
    if title:
        chunks.append(_make_chunk(title, lines))
    return chunks


def _make_chunk(title: str, lines: list[str]) -> Chunk:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return Chunk(slug, title, f"{title}. " + " ".join(l.strip() for l in lines if l.strip()))


# ---------- retrieval ----------
STOP = set("a an and are as at be by can do does for from how i if in is it its me my of on or our the "
           "to was what when where which who will with you your".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [tokenize(c.text) for c in chunks]
        self.avgdl = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        for j, (tf, d) in enumerate(zip(self.tf, self.docs)):
            for t in q:
                if t in tf:
                    f = tf[t]
                    out[j] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
        return out


class GeminiEmbeddings:
    def __init__(self, chunks: list[Chunk], model: str = "gemini-embedding-001"):
        self.client, self.model = _client(), model
        self.matrix = self._embed([c.text for c in chunks], "RETRIEVAL_DOCUMENT")

    def _embed(self, texts: list[str], task: str) -> np.ndarray:
        from google.genai import types

        res = self.client.models.embed_content(model=self.model, contents=texts,
                                               config=types.EmbedContentConfig(task_type=task))
        m = np.array([e.values for e in res.embeddings], dtype=float)
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    def scores(self, query: str) -> np.ndarray:
        return self.matrix @ self._embed([query], "RETRIEVAL_QUERY")[0]


def rrf(score_lists: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion: combine rankings without having to calibrate score scales."""
    total = np.zeros(len(score_lists[0]))
    for s in score_lists:
        ranks = np.empty(len(s))
        ranks[np.argsort(-s)] = np.arange(len(s))
        total += 1.0 / (k + ranks + 1)
    return total


class Retriever:
    """mode: 'bm25' (no API key needed), 'embeddings', or 'hybrid'."""

    def __init__(self, chunks: list[Chunk], mode: str = "hybrid"):
        self.chunks, self.mode = chunks, mode
        self.bm25 = BM25(chunks)
        self.emb = GeminiEmbeddings(chunks) if mode in ("embeddings", "hybrid") else None

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        if self.mode == "bm25":
            s = self.bm25.scores(query)
        elif self.mode == "embeddings":
            s = self.emb.scores(query)
        else:
            s = rrf([self.bm25.scores(query), self.emb.scores(query)])
        return [self.chunks[i] for i in np.argsort(-s)[:k]]


# ---------- generation ----------
def _client():
    from google import genai

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
    return genai.Client(api_key=key)


PROMPT = """You are CartKart's support assistant. Answer the customer's question using ONLY the
help-centre context below.
Rules:
- If the context does not contain the answer, reply exactly: "{not_found}"
- Keep it short (at most 3 sentences) and include exact numbers, days and amounts from the context.
- End with the section ids you used, like: [sources: returns-policy, refund-timelines]

Context:
{context}

Question: {question}
Answer:"""


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(f"[{c.id}] {c.text}" for c in chunks)
    return PROMPT.format(not_found=NOT_FOUND, context=context, question=question)


def generate(prompt: str, model: str | None = None) -> str:
    from google.genai import types

    client = _client()
    resp = client.models.generate_content(model=model or os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
                                          contents=prompt, config=types.GenerateContentConfig(temperature=0.0))
    return (resp.text or "").strip()


def cited_sources(answer: str) -> list[str]:
    m = re.search(r"\[sources?:\s*([^\]]*)\]", answer, re.I)
    return [s.strip() for s in m.group(1).split(",") if s.strip()] if m else []


class RAGBot:
    def __init__(self, mode: str = "hybrid", k: int = 3):
        self.retriever = Retriever(load_chunks(), mode)
        self.k = k

    def ask(self, question: str) -> dict:
        chunks = self.retriever.search(question, self.k)
        answer = generate(build_prompt(question, chunks))
        return {"answer": answer, "retrieved": [c.id for c in chunks], "sources": cited_sources(answer)}


if __name__ == "__main__":
    import sys

    bot = RAGBot(mode=os.getenv("RAG_MODE", "hybrid"))
    question = " ".join(sys.argv[1:]) or "How long do UPI refunds take?"
    out = bot.ask(question)
    print(out["answer"])
    print("retrieved:", out["retrieved"])
