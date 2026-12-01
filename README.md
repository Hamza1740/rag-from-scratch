# RAG from scratch

A minimal retrieval-augmented generation (RAG) pipeline in about 100 lines of Python, with no framework. It runs fully locally: embeddings with [fastembed](https://github.com/qdrant/fastembed) and answers from an [Ollama](https://ollama.com) model.

## How it works

1. **Chunk:** split `.md`/`.txt` files into 120-word chunks with a 20-word overlap.
2. **Embed:** encode chunks with `BAAI/bge-small-en-v1.5` (CPU, ONNX) and normalize the vectors.
3. **Retrieve (hybrid):** rank chunks two ways, by cosine similarity (a numpy dot product) and by BM25 keyword score (written from scratch), then merge the two rankings with Reciprocal Rank Fusion and take the top k. Dense search matches meaning; BM25 catches exact tokens such as error codes that embeddings blur.
4. **Generate:** send the numbered chunks to a local LLM at temperature 0. It must first quote the supporting sentence word for word, then answer citing `[n]`, or reply "I don't know". The code checks that the quote really appears in the retrieved chunks and prints a warning when it doesn't (a cheap faithfulness check).
5. **Evaluate retrieval:** `eval.json` labels questions with the file that answers them, and `rag.py eval [k]` reports recall@k for dense-only and hybrid side by side.
6. **Evaluate answers (LLM judge):** `rag.py judge` answers every eval question and has a second model grade each answer: is every claim supported by the retrieved context, and does it answer the question? Unanswerable questions (no source) should get "I don't know". Abstentions and bare citations are graded by a fixed rule, not the model.
7. **Test the judge:** `rag.py check-judge` compares the judge with 10 hand-labelled answers in `judge_labels.json`, including deliberately wrong ones, before its scores are trusted.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
ollama pull llama3.2:3b   # answer model; set RAG_MODEL to change
ollama pull qwen2.5:7b    # judge model; set RAG_JUDGE_MODEL to change
```

## Usage

```bash
.venv/bin/python rag.py index docs/            # build index.npz
.venv/bin/python rag.py eval 1                 # recall@1, dense vs hybrid
.venv/bin/python rag.py ask "Why overlap chunks?"
RAG_MODEL=qwen2.5:7b RAG_K=5 .venv/bin/python rag.py ask "..."
.venv/bin/python rag.py check-judge           # judge vs hand labels
.venv/bin/python rag.py judge                 # grade every answer
.venv/bin/python -m pytest -q
```

## Possible extensions

- Reranking the top candidates with a cross-encoder.
- An approximate nearest neighbor index (HNSW) for large corpora.

## Results on the sample corpus

`docs/errors-*.md` are two near-identical notes about a fictional tool's error codes. Dense search confuses `ERR_4012` with `ERR_4013`; BM25 does not.

| Retrieval | recall@1 (12 questions) |
|---|---|
| Dense only | 0.75 |
| Hybrid (dense + BM25, RRF) | 1.00 |

The corpus is tiny, so treat this as a demonstration, not a benchmark.

### Answer quality (LLM judge)

| Judge model | agrees with hand labels: supported | agrees: answers the question |
|---|---|---|
| llama3.2:3b | 9/10 | 4/10 |
| qwen2.5:7b (default) | 9/10 | 8/10 |

With the qwen2.5:7b judge, `rag.py judge` gives faithfulness 14/14, answered 11/12 answerable questions, and said "I don't know" to 2/2 unanswerable ones. The miss is real: llama3.2:3b answers "I don't know" to "How do I fix ERR_4018?" although the fix is in the retrieved note.
