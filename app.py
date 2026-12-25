import html
import os
from threading import Thread

import faiss
import gradio as gr
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")

df = pd.read_parquet("papers.parquet")
index = faiss.read_index("arxiv_faiss.index")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype="auto", device_map="auto")


def search(query, top_k):
    vec = embedder.encode([query], normalize_embeddings=True)
    scores, ids = index.search(vec, int(top_k))
    return [(float(s), df.iloc[i]) for s, i in zip(scores[0], ids[0]) if i >= 0]


def cards(results):
    out = []
    for n, (score, p) in enumerate(results, 1):
        pct = max(0, min(100, round(score * 100)))
        out.append(f"""
<article class="paper">
  <h3><a href="https://arxiv.org/abs/{p['id']}" target="_blank">[{n}] {html.escape(p['title'])}</a></h3>
  <div class="meta">arXiv {p['id']}, {html.escape(p['categories'])}</div>
  <div class="match"><span style="width:{pct}%"></span></div>
  <div class="meta">Similarity {score:.2f}</div>
  <details><summary>Read abstract</summary><p>{html.escape(p['abstract'])}</p></details>
</article>""")
    return "".join(out)


def ask(query, top_k):
    if not query.strip():
        yield "Type a question first.", ""
        return
    results = search(query, top_k)
    sources = cards(results)
    yield "Reading the papers…", sources

    context = "\n\n".join(
        f"[{n}] {p['title']}\n{p['abstract']}" for n, (_, p) in enumerate(results, 1))
    messages = [
        {"role": "system", "content": "Answer only from the numbered papers and cite them like [1]. "
                                      "If they do not cover the question, say so."},
        {"role": "user", "content": f"{context}\n\nQuestion: {query}"},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    Thread(target=model.generate, kwargs=dict(
        **inputs, streamer=streamer, max_new_tokens=400,
        do_sample=True, temperature=0.3)).start()

    answer = ""
    for token in streamer:
        answer += token
        yield answer, sources


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Literata:wght@500;700&display=swap');
.gradio-container {max-width: 1100px !important; margin: auto !important}
#head h1 {font-family: Literata, Georgia, serif; font-size: 2.6rem; margin-bottom: 0}
#ask {background: #ffe45c; color: #14213d; border: 0; font-weight: 700}
#answer {border-left: 5px solid #ffe45c; padding: 4px 18px; min-height: 80px; line-height: 1.7}
.paper {background: #eef2f8; color: #14213d; padding: 14px 16px; margin-bottom: 12px; border-radius: 6px}
.paper h3, .paper h3 a {font-family: Literata, Georgia, serif; font-size: 1rem; color: #14213d !important; margin: 0 0 4px}
.paper p, .paper summary {color: #14213d; font-size: .9rem}
.paper summary {cursor: pointer; margin-top: 6px}
.meta {font-size: .8rem; color: #4a5878}
.match {height: 7px; background: #d5ddeb; margin: 8px 0 3px}
.match span {display: block; height: 100%; background: #f2c500}
"""

with gr.Blocks(css=CSS, title="arXiv reading desk",
               theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate")) as demo:
    gr.Markdown("# arXiv reading desk\nAsk about recent AI research. "
                "Every answer points to the papers behind it.", elem_id="head")
    query = gr.Textbox(label="Your question", lines=2,
                       placeholder="How do transformers improve text generation?")
    with gr.Row():
        top_k = gr.Slider(1, 8, value=4, step=1, label="Papers to read")
        button = gr.Button("Ask", elem_id="ask")
    gr.Examples([["How do transformers improve text generation?"],
                 ["How can language models be made to hallucinate less?"],
                 ["Neural networks for physics simulations"]], inputs=query)
    with gr.Row():
        with gr.Column(scale=3):
            answer = gr.Markdown("Your answer will appear here.", elem_id="answer")
        with gr.Column(scale=2):
            sources = gr.HTML()
    button.click(ask, [query, top_k], [answer, sources])
    query.submit(ask, [query, top_k], [answer, sources])

if __name__ == "__main__":
    demo.queue().launch(share=os.getenv("SHARE") == "1")
