# arXiv reading desk

A retrieval-augmented assistant that answers questions about recent AI papers and cites its sources.

```mermaid
flowchart LR
  A[arXiv metadata] --> B[MiniLM embeddings] --> C[FAISS index]
  Q[Question] --> C --> D[Top papers] --> E[Qwen2.5 Instruct] --> F[Cited answer]
```

## Run
1. Run `arxiv_rag.ipynb` on Kaggle (attach the arXiv dataset, enable a GPU).
2. Download `arxiv_faiss.index` and `papers.parquet` into this folder.
3. `pip install -r requirements.txt`
4. `python app.py`

The default model needs a GPU. For a lighter one, set `MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct`.
Set `SHARE=1` for a public demo link.

## Evaluation
The notebook reports recall@1/5/10 on a title-to-abstract test. Add your scores here.
