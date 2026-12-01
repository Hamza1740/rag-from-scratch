# Retrieval

Dense retrieval embeds the query and every chunk into vectors and ranks chunks by cosine similarity. It matches meaning, so "car" can find "automobile".
Sparse retrieval such as BM25 ranks by exact term overlap weighted by rarity. It is strong on names, IDs, and error codes that embeddings blur.
Hybrid search runs both and merges the ranked lists, often with Reciprocal Rank Fusion: score = sum of 1 / (k + rank) across lists, with k around 60.
A reranker (a cross-encoder) rescores the top candidates by reading query and chunk together. It is slower but more accurate than comparing two independent embeddings.
At scale, exact search over every vector is too slow, so vector databases use approximate nearest neighbor indexes such as HNSW.
