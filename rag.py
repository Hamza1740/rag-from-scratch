"""Minimal RAG from scratch: chunk -> embed -> retrieve -> generate with citations.

Usage:
  python rag.py index docs/          # build index.npz from .md/.txt files
  python rag.py ask "your question"  # retrieve top-k chunks (RAG_K, default 3), answer with Ollama (RAG_MODEL)
  python rag.py eval [k]             # recall@k on eval.json, dense vs hybrid (dense + BM25 via RRF)
"""
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

INDEX = Path("index.npz")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small local ONNX model, runs on CPU
CHUNK_WORDS, OVERLAP = 120, 20
LLM_MODEL = os.environ.get("RAG_MODEL", "llama3.2:3b")  # small enough for CPU-only, 12 GB RAM
OLLAMA_URL = "http://localhost:11434/api/chat"


def chunk(text, size=CHUNK_WORDS, overlap=OVERLAP):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def embed(texts, query=False):
    model = TextEmbedding(EMBED_MODEL)
    # bge models expect a query prefix; passage_embed/query_embed handle it
    vecs = model.query_embed(texts) if query else model.passage_embed(texts)
    v = np.array(list(vecs), dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)  # normalize so dot product = cosine


def build_index(folder):
    chunks, sources = [], []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix in {".md", ".txt"}:
            for c in chunk(path.read_text()):
                chunks.append(c)
                sources.append(str(path))
    if not chunks:
        sys.exit(f"no .md/.txt files in {folder}")
    np.savez(INDEX, vectors=embed(chunks), chunks=np.array(chunks), sources=np.array(sources))
    print(f"indexed {len(chunks)} chunks from {len(set(sources))} files")


# in a small corpus IDF can't tell filler from signal ("does" may appear in one chunk, like an error code)
STOPWORDS = set("a an and are as at be by do does for from how i in is it of on or that the this to what when "
                "where which who why with you your can my me mean means".split())


def tokenize(text):
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]  # \w keeps ERR_4012 whole


def bm25(query, chunks, k1=1.5, b=0.75):
    # shortcut: re-tokenizes every chunk per query, fine for small corpora; precompute at index time when it grows
    docs = [tokenize(c) for c in chunks]
    n, avg_len = len(docs), sum(map(len, docs)) / len(docs)
    scores = np.zeros(n)
    for term in set(tokenize(query)):
        df = sum(term in d for d in docs)
        if not df:
            continue
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))  # rare terms weigh more
        for i, d in enumerate(docs):
            tf = d.count(term)
            # k1 caps the gain from repeating a term; b discounts long chunks
            scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))
    return scores


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion: merge ranked lists by position, since their raw scores aren't comparable."""
    fused = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            fused[i] = fused.get(i, 0) + 1 / (k + rank)
    return sorted(fused, key=fused.get, reverse=True)


def retrieve(question, k=3, mode="hybrid"):
    idx = np.load(INDEX)
    cosine = idx["vectors"] @ embed([question], query=True)[0]
    dense = np.argsort(-cosine)
    if mode == "dense":
        top = dense[:k]
    else:
        kw = bm25(question, idx["chunks"])
        keyword = [i for i in np.argsort(-kw) if kw[i] > 0]  # chunks sharing no query word get no keyword vote
        top = rrf([dense, keyword])[:k]
    return [(str(idx["sources"][i]), str(idx["chunks"][i]), float(cosine[i])) for i in top]


SYSTEM_PROMPT = """You answer questions using only the numbered context.
Reply in exactly this format, on two lines:
Quote: [n] "the sentence from the context that answers the question, copied word for word"
Answer: one or two sentences in your own words, citing [n]
Example:
Quote: [2] "The library opens at 9 am on weekdays and 11 am on weekends."
Answer: On a Saturday the library opens at 11 am [2].
If no sentence in the context answers the question, reply with only: I don't know."""


def quote_is_verbatim(reply, context):
    """Cheap faithfulness check: the quoted evidence must appear word for word in the retrieved chunks."""
    m = re.search(r"Quote:\s*\[\d+\]\s*(.+)", reply)
    if not m:
        return False
    quote = m.group(1).strip().strip("\"'<>“”").strip()  # small models wrap quotes in stray brackets
    norm = lambda s: " ".join(s.split()).lower()
    return bool(quote) and norm(quote) in norm(context)


def answer(question, k=3):
    hits = retrieve(question, k)
    context = "\n\n".join(f"[{n}] (source: {src})\n{text}" for n, (src, text, _) in enumerate(hits, 1))
    body = {
        "model": LLM_MODEL,
        "stream": False,
        "options": {"temperature": 0},  # same question, same answer; less drift from the context
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    }
    req = urllib.request.Request(OLLAMA_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            reply = json.load(resp)["message"]["content"].strip()
    except urllib.error.URLError as e:
        sys.exit(f"Ollama not reachable at {OLLAMA_URL} ({e}). Start it and run: ollama pull {LLM_MODEL}")
    if not reply.lower().startswith("i don't know") and not quote_is_verbatim(reply, context):
        reply += "\n\n(warning: the quoted evidence was not found word for word in the retrieved chunks)"
    return reply, hits


def evaluate(path="eval.json", k=3, mode="hybrid"):
    cases = json.loads(Path(path).read_text())
    hit = sum(any(src == c["source"] for src, _, _ in retrieve(c["question"], k, mode)) for c in cases)
    print(f"{mode:>6} recall@{k}: {hit}/{len(cases)} = {hit / len(cases):.2f}")
    return hit / len(cases)


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or ["help"]
    if cmd == "index":
        build_index(rest[0] if rest else "docs")
    elif cmd == "ask":
        text, hits = answer(" ".join(rest), k=int(os.environ.get("RAG_K", 3)))
        print(text, "\n\nSources:")
        for n, (src, _, score) in enumerate(hits, 1):
            print(f"  [{n}] {src} (cosine {score:.3f})")
    elif cmd == "eval":
        k = int(rest[0]) if rest else 3
        for mode in ("dense", "hybrid"):
            evaluate(k=k, mode=mode)
    else:
        print(__doc__)
