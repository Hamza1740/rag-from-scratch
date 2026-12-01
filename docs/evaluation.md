# Evaluating RAG

Evaluate retrieval and generation separately, so you know which half failed.
Retrieval metrics: recall@k (is a relevant chunk in the top k?) and MRR (how high is the first relevant chunk?). They need a small labeled set of questions with known source chunks.
Generation metrics: faithfulness (is every claim supported by the retrieved context?) and answer relevance (does it answer the question?). These are often scored by an LLM judge.
A common failure is the right chunk retrieved but ignored by the model; another is a confident answer when no relevant chunk was retrieved. The prompt should tell the model to say it does not know.
