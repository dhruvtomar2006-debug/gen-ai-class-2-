"""Step 8: evaluation on the golden test set (K = 3).

Per question:
  Hit@3        1 if a relevant chunk is in the top 3, else 0
  RR           1 / rank of the first relevant chunk (0 if none in the top 3)
  Correctness  share of the reference key facts that appear in the answer
  Faithfulness share of the answer's content words that appear in the retrieved chunks
  Refused      whether the system said it could not find the answer

A chunk counts as relevant when it is on the gold page and contains at least
80% of the words of the gold evidence sentence (this survives small OCR errors
and does not depend on how the chunker cut the page).
"""

import csv
import re
import time

from rag.retrieve import STOPWORDS


def norm(text):
    return " " + re.sub(r"\s+", " ", re.sub(r"[^a-z0-9:]", " ", text.lower())).strip() + " "


def words(text):
    return norm(text).split()


def load_golden_set(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_relevant(chunk, row):
    if str(chunk["page"]) != str(row["page"]):
        return False
    evidence = words(row["evidence"])
    chunk_words = set(words(chunk["text"]))
    found = sum(1 for w in evidence if w in chunk_words)
    return found / max(len(evidence), 1) >= 0.8


def hit_and_rr(retrieved, row, k=3):
    for rank, chunk in enumerate(retrieved[:k], start=1):
        if is_relevant(chunk, row):
            return 1, 1.0 / rank
    return 0, 0.0


def correctness(answer, row):
    facts = [f for f in row["key_facts"].split(";") if f.strip()]
    answer_n = norm(answer)
    found = sum(1 for f in facts if norm(f) in answer_n)
    return found / len(facts) if facts else 0.0


def faithfulness(answer, retrieved):
    answer_no_cites = re.sub(r"\[page \d+\]", " ", answer)
    content = [w for w in words(answer_no_cites) if w not in STOPWORDS]
    if not content:
        return 0.0
    context = set(words(" ".join(r["text"] for r in retrieved)))
    return sum(1 for w in content if w in context) / len(content)


def evaluate_pipeline(name, search_fn, answer_fn, golden, k=3):
    rows = []
    for row in golden:
        start = time.time()
        retrieved = search_fn(row["question"])
        answer, refused, top_score = answer_fn(row["question"], retrieved)
        elapsed = time.time() - start

        result = {
            "pipeline": name,
            "id": row["id"],
            "type": row["type"],
            "question": row["question"],
            "retrieved_ids": " ".join(r["id"] for r in retrieved),
            "retrieved_pages": " ".join(str(r["page"]) for r in retrieved),
            "top_score": round(top_score, 4),
            "refused": "yes" if refused else "no",
            "answer": answer,
            "reference_answer": row["reference_answer"],
            "time_s": round(elapsed, 4),
        }
        if row["type"] == "in_scope":
            hit, rr = hit_and_rr(retrieved, row, k)
            result.update({
                "hit@3": hit,
                "rr": round(rr, 4),
                "correctness": 0.0 if refused else round(correctness(answer, row), 4),
                "faithfulness": "" if refused else round(faithfulness(answer, retrieved), 4),
            })
        else:
            result.update({"hit@3": "", "rr": "", "correctness": "", "faithfulness": ""})
        rows.append(result)
    return rows


def summarize(rows):
    in_scope = [r for r in rows if r["type"] == "in_scope"]
    out_scope = [r for r in rows if r["type"] == "out_of_scope"]
    answered = [r for r in in_scope if r["refused"] == "no"]

    def mean(values):
        values = list(values)
        return sum(values) / len(values) if values else 0.0

    refused_out = sum(1 for r in out_scope if r["refused"] == "yes")
    return {
        "hit@3": mean(r["hit@3"] for r in in_scope),
        "mrr": mean(r["rr"] for r in in_scope),
        "correctness": mean(r["correctness"] for r in in_scope),
        "faithfulness": mean(r["faithfulness"] for r in answered),
        "refusal_rate": refused_out / len(out_scope) if out_scope else 0.0,
        "refused_out": refused_out,
        "total_out": len(out_scope),
        "wrongly_refused": len(in_scope) - len(answered),
        "avg_time": mean(r["time_s"] for r in rows),
    }


def save_results(rows, path):
    fields = ["pipeline", "id", "type", "question", "hit@3", "rr", "correctness", "faithfulness",
              "refused", "top_score", "retrieved_ids", "retrieved_pages", "answer", "reference_answer", "time_s"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
