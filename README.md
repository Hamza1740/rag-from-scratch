# RAG from scratch

A minimal retrieval-augmented generation (RAG) pipeline in about 100 lines of Python, with no framework. It runs fully locally: embeddings with [fastembed](https://github.com/qdrant/fastembed) and answers from an [Ollama](https://ollama.com) model.

## How it works

1. **Chunk:** split `.md`/`.txt` files into 120-word chunks with a 20-word overlap.
2. **Embed:** encode chunks with `BAAI/bge-small-en-v1.5` (CPU, ONNX) and normalize the vectors.
3. **Retrieve:** rank chunks by cosine similarity (a numpy dot product) and take the top k.
4. **Generate:** send the numbered chunks to a local LLM, which must cite them like `[1]` or say it doesn't know.
5. **Evaluate:** `eval.json` labels questions with the file that answers them, and `rag.py eval` reports recall@k.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
ollama pull llama3.2:3b   # any Ollama model works; set RAG_MODEL to choose
```

## Usage

```bash
.venv/bin/python rag.py index docs/            # build index.npz
.venv/bin/python rag.py eval                   # retrieval recall@3
.venv/bin/python rag.py ask "Why overlap chunks?"
RAG_MODEL=qwen2.5:7b .venv/bin/python rag.py ask "..."
.venv/bin/python -m pytest -q
```

## Possible extensions

- Hybrid search: add BM25 and merge with Reciprocal Rank Fusion.
- Reranking the top candidates with a cross-encoder.
- An LLM judge for answer faithfulness.
- An approximate nearest neighbor index (HNSW) for large corpora.
