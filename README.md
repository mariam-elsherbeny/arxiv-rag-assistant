# arXiv reading desk

A retrieval-augmented assistant that answers questions about recent AI papers and cites its sources.

```mermaid
flowchart LR
  A[arXiv metadata] --> B[MiniLM embeddings] --> C[FAISS index]
  Q[Question] --> C --> D[Top papers] --> E[Qwen2.5 Instruct] --> F[Cited answer]
```
