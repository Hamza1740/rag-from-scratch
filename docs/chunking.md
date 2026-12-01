# Chunking

Chunking splits source documents into pieces small enough to embed and to fit in the model's context.
Fixed-size chunking cuts every N words (or tokens). It is simple and predictable but can cut a sentence or table in half.
Overlap repeats the last few words of one chunk at the start of the next, so a fact that straddles a boundary still appears whole in at least one chunk. Typical overlap is 10-20% of chunk size.
Structure-aware chunking splits on headings, paragraphs, or code blocks instead, which keeps related text together.
Chunks that are too small lose context; chunks that are too large dilute the embedding and waste prompt tokens.
