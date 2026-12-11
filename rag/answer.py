"""Step 7: answer only from the retrieved chunks, cite the page, refuse when the
document does not cover the question.

Default (no API key): extractive answer. The sentences of the retrieved chunks
are scored against the question with the same SBERT model and the best ones are
returned word for word, each with its page number. Because nothing is generated,
the answer cannot say anything that is not in the document.

Optional: if LLM_API_KEY is set, an OpenAI-compatible chat model writes the
answer from the same chunks (LLM_BASE_URL and LLM_MODEL can change the provider).
"""

import json
import os
import urllib.request

import numpy as np

from rag.chunk import is_heading, split_into_sentences


def should_refuse(retrieved, threshold):
    top_score = max((r["similarity"] for r in retrieved), default=0.0)
    return top_score < threshold, top_score


def extractive_answer(question, retrieved, model, max_sentences=2):
    candidates = []
    for rank, r in enumerate(retrieved):
        for pos, sent in enumerate(split_into_sentences(r["text"])):
            if not is_heading(sent):
                candidates.append({"text": sent, "page": r["page"], "rank": rank, "pos": pos})
    if not candidates:
        return ""

    q_vec = model.encode([question], normalize_embeddings=True)[0]
    s_vecs = model.encode([c["text"] for c in candidates], normalize_embeddings=True)
    scores = s_vecs @ q_vec
    best = np.argsort(scores)[::-1]

    picked = [best[0]]
    # add the second best sentence only if it is nearly as relevant as the best one
    for i in best[1:max_sentences]:
        if scores[i] >= 0.8 * scores[best[0]]:
            picked.append(i)
    picked.sort(key=lambda i: (candidates[i]["rank"], candidates[i]["pos"]))

    parts = [f"{candidates[i]['text']} [page {candidates[i]['page']}]" for i in picked]
    return " ".join(parts)


def llm_enabled():
    return bool(os.environ.get("LLM_API_KEY"))


def llm_name():
    return os.environ.get("LLM_MODEL", "gpt-4o-mini")


def llm_answer(question, retrieved, refusal_text):
    context = "\n\n".join(f"[page {r['page']}] {r['text']}" for r in retrieved)
    prompt = (
        "Answer the question using ONLY the context below. Keep it short and end every "
        "sentence with the page it came from, like [page 2]. If the context does not "
        f"contain the answer, reply exactly: {refusal_text}\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    body = json.dumps({
        "model": llm_name(),
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    base = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())["choices"][0]["message"]["content"].strip()


def answer_question(question, retrieved, model, threshold, refusal_text):
    """Returns (answer, refused, top_score)."""
    refused, top_score = should_refuse(retrieved, threshold)
    if refused:
        return refusal_text, True, top_score
    if llm_enabled():
        text = llm_answer(question, retrieved, refusal_text)
        return text, text.strip() == refusal_text, top_score
    return extractive_answer(question, retrieved, model), False, top_score
