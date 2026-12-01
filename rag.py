"""Minimal RAG from scratch: chunk -> embed -> retrieve -> generate with citations.

Usage:
  python rag.py index docs/          # build index.npz from .md/.txt files
  python rag.py ask "your question"  # retrieve top-k chunks, answer with a local Ollama model
  python rag.py eval                 # retrieval recall@k on eval.json (no API key needed)
"""
import json
import os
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


def retrieve(question, k=3):
    idx = np.load(INDEX)
    scores = idx["vectors"] @ embed([question], query=True)[0]
    top = np.argsort(-scores)[:k]
    return [(str(idx["sources"][i]), str(idx["chunks"][i]), float(scores[i])) for i in top]


def answer(question, k=3):
    hits = retrieve(question, k)
    context = "\n\n".join(f"[{n}] (source: {src})\n{text}" for n, (src, text, _) in enumerate(hits, 1))
    body = {
        "model": LLM_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": "Answer only from the numbered context. Cite sources inline like [1]. "
                                          "If the context does not contain the answer, say you don't know."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    }
    req = urllib.request.Request(OLLAMA_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.load(resp)["message"]["content"], hits
    except urllib.error.URLError as e:
        sys.exit(f"Ollama not reachable at {OLLAMA_URL} ({e}). Start it and run: ollama pull {LLM_MODEL}")


def evaluate(path="eval.json", k=3):
    cases = json.loads(Path(path).read_text())
    hit = sum(any(src == c["source"] for src, _, _ in retrieve(c["question"], k)) for c in cases)
    print(f"recall@{k}: {hit}/{len(cases)} = {hit / len(cases):.2f}")
    return hit / len(cases)


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or ["help"]
    if cmd == "index":
        build_index(rest[0] if rest else "docs")
    elif cmd == "ask":
        text, hits = answer(" ".join(rest))
        print(text, "\n\nSources:")
        for n, (src, _, score) in enumerate(hits, 1):
            print(f"  [{n}] {src} (cosine {score:.3f})")
    elif cmd == "eval":
        evaluate()
    else:
        print(__doc__)
