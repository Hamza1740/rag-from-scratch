"""Minimal RAG from scratch: chunk -> embed -> retrieve -> generate with citations.

Usage:
  python rag.py index docs/          # build index.npz from .md/.txt files
  python rag.py ask "your question"  # retrieve top-k chunks (RAG_K, default 3), answer with Ollama (RAG_MODEL)
  python rag.py eval [k]             # recall@k on eval.json, dense vs hybrid (dense + BM25 via RRF)
  python rag.py check-judge          # judge agreement with hand labels in judge_labels.json
  python rag.py judge                # answer every eval.json question and grade it with an LLM judge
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
# judge must be stronger than the model it grades: on judge_labels.json llama3.2:3b agreed 4/10 on answers_question,
# qwen2.5:7b 8/10
JUDGE_MODEL = os.environ.get("RAG_JUDGE_MODEL", "qwen2.5:7b")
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


def chat(model, system, user, fmt=None):
    body = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0},  # same input, same output; less drift from the context
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    if fmt:
        body["format"] = fmt  # Ollama constrains the output to this JSON schema
    req = urllib.request.Request(OLLAMA_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.load(resp)["message"]["content"].strip()
    except urllib.error.URLError as e:
        sys.exit(f"Ollama not reachable at {OLLAMA_URL} ({e}). Start it and run: ollama pull {model}")


def format_context(hits):
    return "\n\n".join(f"[{n}] (source: {src})\n{text}" for n, (src, text, _) in enumerate(hits, 1))


def answer(question, k=3):
    hits = retrieve(question, k)
    context = format_context(hits)
    reply = chat(LLM_MODEL, SYSTEM_PROMPT, f"Context:\n{context}\n\nQuestion: {question}")
    if not reply.lower().startswith("i don't know") and not quote_is_verbatim(reply, context):
        reply += "\n\n(warning: the quoted evidence was not found word for word in the retrieved chunks)"
    return reply, hits


JUDGE_PROMPT = """You grade one answer from a question-answering system. Judge only against the context given.
Fields:
- reason: one or two sentences of reasoning, written before the verdicts.
- supported: true if every claim in the answer is stated in the context. A claim the context attributes to something
  else is not supported. An answer that makes no claims, such as "I don't know" or a bare citation, is supported.
- answers_question: true if the answer attempts a direct answer to the question, even a wrong one (correctness is
  judged by "supported", not here). false for "I don't know", a bare citation, or an answer about a different topic."""

JUDGE_SCHEMA = {  # reason comes first so the model reasons before committing to verdicts
    "type": "object",
    "properties": {"reason": {"type": "string"}, "supported": {"type": "boolean"},
                   "answers_question": {"type": "boolean"}},
    "required": ["reason", "supported", "answers_question"],
}


def answer_text(reply):
    """The part to grade: the Answer line if present, without the quote or our warning."""
    reply = reply.split("\n\n(warning:")[0]
    m = re.search(r"Answer:\s*(.+)", reply, re.S)
    return (m.group(1) if m else reply).strip()


def judge(question, context, reply):
    text = answer_text(reply)
    # decide in code what code can decide: an abstention or a bare citation makes no claims and answers nothing
    if text.lower().startswith("i don't know") or not re.sub(r"\[\d+\]", "", text).strip(" .\n"):
        return {"reason": "rule: no claims", "supported": True, "answers_question": False}
    raw = chat(JUDGE_MODEL, JUDGE_PROMPT, f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer to grade:\n{text}",
               JUDGE_SCHEMA)
    return json.loads(raw)


def check_judge(path="judge_labels.json"):
    """Test the tester: compare judge verdicts with hand labels before trusting its scores."""
    labels = json.loads(Path(path).read_text())
    agree = {"supported": 0, "answers_question": 0}
    for c in labels:
        v = judge(c["question"], format_context(retrieve(c["question"])), c["answer"])
        for f in agree:
            ok = v[f] == c[f]
            agree[f] += ok
            if not ok:
                print(f"  disagree on {f}: {c['answer'][:60]!r} label={c[f]} judge={v[f]} ({v['reason'][:90]})")
    for f, n in agree.items():
        print(f"judge agreement on {f}: {n}/{len(labels)} = {n / len(labels):.2f}")


def judge_eval(path="eval.json"):
    """End-to-end answer quality: run the pipeline on every eval question and grade each answer."""
    cases = json.loads(Path(path).read_text())
    faithful = answered = abstained = answerable = 0
    for c in cases:
        reply, hits = answer(c["question"])
        v = judge(c["question"], format_context(hits), reply)
        dont_know = answer_text(reply).lower().startswith("i don't know")
        faithful += v["supported"]
        if c["source"]:
            answerable += 1
            answered += v["answers_question"]
        else:
            abstained += dont_know
        flag = "" if v["supported"] and (v["answers_question"] if c["source"] else dont_know) else "  <-- check"
        print(f"{c['question'][:48]:48} supported={v['supported']!s:5} answers={v['answers_question']!s:5}{flag}")
    n, u = len(cases), len(cases) - answerable
    print(f"\nfaithfulness: {faithful}/{n}   answered (answerable): {answered}/{answerable}   "
          f"said I don't know (unanswerable): {abstained}/{u}")


def evaluate(path="eval.json", k=3, mode="hybrid"):
    cases = [c for c in json.loads(Path(path).read_text()) if c["source"]]  # unanswerable cases have no source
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
    elif cmd == "judge":
        judge_eval()
    elif cmd == "check-judge":
        check_judge()
    else:
        print(__doc__)
