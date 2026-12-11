"""
RAG over a scanned PDF: OCR -> clean -> semantic chunks -> SBERT -> ChromaDB
-> hybrid search (BM25 + dense, RRF) -> grounded answer with page citations,
plus an evaluation of Naive RAG vs the hybrid pipeline.

Usage:
    python main.py                  # full run, then ask your own questions
    python main.py --no-interactive # full run only (used to make terminal_output.txt)
"""

import argparse
import platform
import sys
import time
from datetime import datetime
from importlib.metadata import version

import pytesseract
from sentence_transformers import SentenceTransformer

import config as C
from rag.answer import answer_question, llm_enabled, llm_name
from rag.chunk import semantic_chunk
from rag.clean import METHODS, clean_pages
from rag.evaluate import evaluate_pipeline, load_golden_set, save_results, summarize
from rag.extract import load_and_extract
from rag.retrieve import Retriever
from rag.store import build_vector_store, embed_chunks


class Tee:
    """Print to the screen and to terminal_output.txt at the same time."""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def header(title):
    print(f"\n========== {title} ==========")


def table(headers, rows):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    print(" | ".join(str(h).ljust(w) for h, w in zip(headers, widths)))
    for r in rows:
        print(" | ".join(str(v).ljust(w) for v, w in zip(r, widths)))


def fmt(value, digits=2):
    return "-" if value in ("", None) else f"{float(value):.{digits}f}"


def show_answer(label, question, retriever, model):
    retrieved = retriever.hybrid(question)
    answer, refused, top_score = answer_question(question, retrieved, model, C.REFUSAL_THRESHOLD, C.REFUSAL_TEXT)
    print(f"{label}: {question}")
    print(f"A: {answer}")
    print(f"Sources: {', '.join(r['id'] for r in retrieved)}")
    print(f"Refused: {'YES' if refused else 'NO'} (top score {top_score:.2f}, threshold {C.REFUSAL_THRESHOLD})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-interactive", action="store_true", help="skip the question prompt at the end")
    args = parser.parse_args()

    sys.stdout = Tee(C.TERMINAL_LOG_PATH)
    run_start = time.time()

    # ---------------- STEP 0 ----------------
    header("STEP 0: RUN INFO")
    libs = ["pymupdf", "pytesseract", "sentence-transformers", "chromadb", "rank-bm25"]
    print(f"Student / team : {C.STUDENT}")
    print(f"Document       : {C.DOC_PATH.split('/')[-1]}")
    print(f"Python version : {platform.python_version()}")
    print(f"Libraries      : {', '.join(f'{lib}=={version(lib)}' for lib in libs)}")
    print(f"OCR engine     : Tesseract {pytesseract.get_tesseract_version()}")
    if llm_enabled():
        print(f"LLM used       : {llm_name()} (answers only from retrieved chunks)")
    else:
        print("LLM used       : none (best matching sentences from the retrieved chunks are returned as the answer)")
    print(f"Run started    : {datetime.now():%Y-%m-%d %H:%M:%S}")

    # ---------------- STEP 1 ----------------
    header("STEP 1: LOAD & EXTRACT (IMAGE TO TEXT)")
    pages = load_and_extract(C.DOC_PATH, C.OCR_DPI, C.MIN_TEXT_LAYER_CHARS)
    print(f"File: {C.DOC_PATH.split('/')[-1]}")
    print(f"Pages loaded: {len(pages)}")
    table(["Page", "Text layer chars", "Images", "OCR chars", "Method"],
          [[p["page"], p["text_layer_chars"], p["images"], p["ocr_chars"], p["method"]] for p in pages])
    print(f"Total characters: {sum(len(p['text']) for p in pages)}")

    # ---------------- STEP 2 ----------------
    header("STEP 2: CLEAN")
    cleaned, counts, before, after = clean_pages(pages)
    print(f"Characters before cleaning: {before}")
    print(f"Characters after cleaning : {after}")
    table(["Method", "Count"], [[m, counts[m]] for m in METHODS])
    print("--- Sample BEFORE (page 1, first 300 characters) ---")
    print(pages[0]["text"][:300])
    print("--- Sample AFTER (page 1, first 300 characters) ---")
    print(cleaned[0]["text"][:300])

    # ---------------- STEP 3 ----------------
    header("STEP 3: CHUNK (SEMANTIC)")
    model = SentenceTransformer(C.EMBED_MODEL)
    chunks = semantic_chunk(cleaned, model, C.SIMILARITY_THRESHOLD, C.MIN_CHUNK_CHARS, C.MAX_CHUNK_CHARS)
    lengths = [len(c["text"]) for c in chunks]
    print("Method: Semantic Chunking (split where similarity between neighbouring sentences drops)")
    print(f"Parameters: model={C.EMBED_MODEL.split('/')[-1]}, similarity_threshold={C.SIMILARITY_THRESHOLD}, "
          f"min_chars={C.MIN_CHUNK_CHARS}, max_chars={C.MAX_CHUNK_CHARS}, never across pages")
    print(f"Number of chunks: {len(chunks)}")
    print(f"Chunk length (characters): min {min(lengths)} | avg {sum(lengths) // len(lengths)} | max {max(lengths)}")
    for i, c in enumerate(chunks[:2], start=1):
        print(f"--- Sample chunk {i} ---")
        print(f"id: {c['id']} | metadata: page {c['page']}")
        print(c["text"])

    # ---------------- STEP 4 ----------------
    header("STEP 4: EMBED")
    vectors, embed_time = embed_chunks(chunks, model)
    print(f"Model: {C.EMBED_MODEL} (SBERT)")
    print(f"Embedding dimension: {vectors.shape[1]}")
    print(f"Vectors created: {len(vectors)}")
    print(f"Time taken: {embed_time:.2f} s")

    # ---------------- STEP 5 ----------------
    header("STEP 5: VECTOR STORE")
    collection = build_vector_store(chunks, vectors, C.CHROMA_DIR, C.COLLECTION_NAME)
    print("Store: ChromaDB")
    print(f"Collection / index name: {C.COLLECTION_NAME}")
    print(f"Vectors stored: {collection.count()}")
    print(f"Distance metric: {collection.metadata.get('hnsw:space', 'cosine')}")

    retriever = Retriever(collection, chunks, vectors, model, C.TOP_K, C.CANDIDATES_PER_RETRIEVER, C.RRF_K)

    # ---------------- STEP 6 ----------------
    header("STEP 6: RETRIEVE (HYBRID SEARCH)")
    print(f"Question: {C.RETRIEVAL_DEMO_QUESTION}")
    results = retriever.hybrid(C.RETRIEVAL_DEMO_QUESTION)
    table(["Rank", "Chunk id", "Page", "Dense rank", "BM25 rank", "RRF score"],
          [[i, r["id"], r["page"], r["dense_rank"] or "-", r["bm25_rank"] or "-", f"{r['rrf']:.4f}"]
           for i, r in enumerate(results, start=1)])

    # ---------------- STEP 7 ----------------
    header("STEP 7: ANSWERS")
    for i, (kind, question) in enumerate(C.DEMO_QUESTIONS, start=1):
        label = f"Q{i}" + (" (out of scope)" if kind == "out of scope" else "")
        show_answer(label, question, retriever, model)
        print("----------")

    # ---------------- STEP 8 ----------------
    header(f"STEP 8: EVALUATION (K = {C.TOP_K})")
    golden = load_golden_set(C.GOLDEN_SET_PATH)

    def answer_fn(question, retrieved):
        return answer_question(question, retrieved, model, C.REFUSAL_THRESHOLD, C.REFUSAL_TEXT)

    pipelines = [("Naive RAG", retriever.naive), ("Required (Hybrid)", retriever.hybrid)]
    all_rows, summaries = [], {}
    for name, search_fn in pipelines:
        rows = evaluate_pipeline(name, search_fn, answer_fn, golden, C.TOP_K)
        all_rows.extend(rows)
        summaries[name] = summarize(rows)
        print(f"Pipeline: {name}")
        table(["ID", "Hit@3", "RR", "Correctness", "Faithfulness", "Refused"],
              [[r["id"], "-" if r["hit@3"] == "" else r["hit@3"], fmt(r["rr"]), fmt(r["correctness"]),
                fmt(r["faithfulness"]), r["refused"]] for r in rows])
        print()

    print("---------- SUMMARY ----------")
    table(["Pipeline", "Hit@3", "MRR", "Correctness", "Faithfulness", "Refusal rate"],
          [[name, fmt(s["hit@3"]), fmt(s["mrr"]), fmt(s["correctness"]), fmt(s["faithfulness"]),
            f"{s['refusal_rate']:.2f} ({s['refused_out']} of {s['total_out']})"] for name, s in summaries.items()])
    naive, hybrid = summaries["Naive RAG"], summaries["Required (Hybrid)"]
    print(f"Wrongly refused in-scope questions: Naive {naive['wrongly_refused']} | Required {hybrid['wrongly_refused']}")
    print(f"Average time per question: Naive {naive['avg_time']:.2f} s | Required {hybrid['avg_time']:.2f} s")
    save_results(all_rows, C.RESULTS_PATH)
    print(f"Saved per-question results to {C.RESULTS_PATH}")

    header(f"RUN COMPLETE: {time.time() - run_start:.1f} s")

    # ---------------- Ask your own questions ----------------
    if args.no_interactive:
        return
    print("\nAsk a question about the document (press Enter or type 'exit' to stop).")
    n = 1
    while True:
        sys.stdout.stdout.write("\nYour question: ")
        sys.stdout.stdout.flush()
        try:
            question = input().strip()
        except EOFError:
            break
        sys.stdout.file.write(f"\nYour question: {question}\n")
        if not question or question.lower() in ("exit", "quit"):
            break
        show_answer(f"U{n}", question, retriever, model)
        n += 1


if __name__ == "__main__":
    main()
