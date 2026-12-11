# RAG Assignment: Image-to-Text Pipeline

A question-answering assistant over a **scanned PDF** whose text exists only inside page images.
It follows the required pipeline exactly and adds nothing that replaces a required method.

| Step | What it does | Method used |
|---|---|---|
| 1 Load & Extract | Each page is rendered at 300 dpi and read with OCR. The page number stays with the text. | PyMuPDF + Tesseract (pytesseract) |
| 2 Clean | Whitespace, header & footer, page number, duplicate text, text normalization. Every method is counted. | Python `re` + `unicodedata` |
| 3 Chunk | Semantic chunking: a new chunk starts where the similarity between neighbouring sentences drops. Chunks never cross pages. | SBERT `all-MiniLM-L6-v2` |
| 4 Embed | One 384-dim vector per chunk (normalized). | Sentence Transformers `all-MiniLM-L6-v2` |
| 5 Vector store | Chunks, vectors and page metadata, cosine distance. | ChromaDB |
| 6 Retrieve | BM25 keyword search + dense search, merged with Reciprocal Rank Fusion, top K = 3. | rank-bm25 + ChromaDB + RRF |
| 7 Answer | Answers only from the 3 retrieved chunks, cites the page, refuses below a similarity threshold. | Extractive (no API key needed), optional LLM |
| 8 Evaluate | Naive RAG (plain dense top 3) vs the required hybrid pipeline on `golden_test_set.csv`. | Hit@3, MRR, Correctness, Faithfulness, Refusal rate |

## Document

`data/library_handbook_scanned.pdf` is a 4-page library and computer-lab handbook of a fictional college.
Every page is a JPEG image with **no text layer**, so OCR is the only way to read it. It has a repeated header,
a footer, page numbers, one note repeated on two pages and words split across lines with a hyphen, so the
cleaning step has real work to do. It is created by `make_scanned_pdf.py` (already included, no need to run it again).

To use a different scanned PDF, put it in `data/`, change `DOC_PATH` in `config.py` and rewrite `golden_test_set.csv` for it.

## Project structure

```
main.py                 runs steps 0-8 and then lets you ask your own questions
config.py               all settings (paths, model, thresholds, demo questions)
golden_test_set.csv     12 in-scope questions with reference answers + 4 out-of-scope questions
rag/extract.py          step 1  OCR with page numbers
rag/clean.py            step 2  the five cleaning methods
rag/chunk.py            step 3  semantic chunking
rag/store.py            steps 4-5  SBERT embeddings + ChromaDB
rag/retrieve.py         step 6  dense, BM25 and RRF
rag/answer.py           step 7  grounded answer, page citation, refusal
rag/evaluate.py         step 8  metrics and results.csv
make_scanned_pdf.py     builds the scanned input PDF
results.csv             per-question results of the last run
terminal_output.txt     full terminal output of the last run
```

## How to run (fresh start)

1. Install Tesseract OCR
   - macOS: `brew install tesseract`
   - Ubuntu: `sudo apt install tesseract-ocr`
   - Windows: install from the UB Mannheim Tesseract build and add it to PATH
2. Install the Python packages (Python 3.10 or newer)
   ```
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Run
   ```
   python main.py
   ```
   The first run downloads `all-MiniLM-L6-v2` (about 90 MB). The ChromaDB folder is deleted and rebuilt on
   every run, so each run starts fresh. After step 8 the program asks for questions, which is where the
   instructor's question goes. Press Enter or type `exit` to stop.

`python main.py --no-interactive` runs steps 0-8 only. Both modes write `terminal_output.txt` and `results.csv`.

### Optional LLM for step 7

With no key the answer is the best one or two sentences from the retrieved chunks, quoted word for word
with their page numbers. To let an LLM write the answer from the same chunks, set:

```
export LLM_API_KEY=...                         # any OpenAI-compatible API
export LLM_MODEL=gpt-4o-mini                   # optional
export LLM_BASE_URL=https://api.openai.com/v1  # optional
```

The refusal check runs before the LLM, and the prompt tells the model to use only the context and cite pages.

## Design details

**Cleaning (step 2)**
- *Page Number Removal*: lines like `Page 2 of 4`, `- 2 -` or a bare number.
- *Header and Footer Removal*: a line counts as a header/footer if it appears in the first or last 3 lines of at least 75% of the pages (digits ignored).
- *Text Normalization*: Unicode NFKC, curly quotes and long dashes to plain ASCII, and words split across a line with a hyphen are joined back (`automa-` + `tically` → `automatically`).
- *Whitespace Removal*: single line breaks inside a paragraph are joined, runs of spaces collapsed, empty lines dropped. The count is the number of fixes.
- *Duplicate Text Removal*: a paragraph whose letters and digits exactly match an earlier paragraph is dropped (the repeated "Library cards are not transferable" note).

**Semantic chunking (step 3)**: sentences of one page are embedded; where cosine similarity between neighbouring sentences is below 0.3 (and the current chunk already has 120+ characters) a new chunk starts. A new "Section" heading also starts a chunk, a heading is never left alone, chunks stop at 700 characters and a tiny last piece is merged into the chunk before it. Chunk ids look like `p2_c07` (page 2, chunk 7).

**Hybrid retrieval (step 6)**: dense search (ChromaDB, cosine) and BM25 each return their top 5 chunks. Reciprocal Rank Fusion gives each chunk `sum(1 / (60 + rank))` over both lists, and the top 3 are kept. BM25 uses lowercase words without stopwords and a light suffix stemmer.

**Refusal (step 7)**: if the best cosine similarity between the question and the 3 retrieved chunks is below `REFUSAL_THRESHOLD`, the answer is "I couldn't find this in the document."

## Evaluation (step 8)

`golden_test_set.csv` columns: `id, type, question, reference_answer, key_facts, evidence, page`.
Questions are written the way a student would ask them, not copied from the handbook.

| Metric | How it is computed |
|---|---|
| Hit@3 | 1 if a relevant chunk is in the top 3. A chunk is relevant when it is on the gold page and contains at least 80% of the words of the gold evidence sentence. This does not depend on where the chunker cut and survives small OCR mistakes. |
| MRR | Mean of 1 / rank of the first relevant chunk (0 if none in the top 3). |
| Answer Correctness | Share of the `key_facts` (for example `4 books;14 days`) that appear in the answer. A wrongly refused in-scope question scores 0. |
| Faithfulness | Share of the answer's content words (no stopwords, no citations) that appear in the retrieved chunks. For the extractive answer this is 1.0 by construction; it becomes meaningful when an LLM writes the answer. |
| Refusal Rate | Share of out-of-scope questions that were refused. Wrongly refused in-scope questions are reported separately. |

Both pipelines use the same chunks, the same answer step and the same refusal threshold; only the retrieval differs.

## Results

After running `python main.py`, paste the SUMMARY table from `terminal_output.txt` here.

Per-question results are in `results.csv`, and the full run is in `terminal_output.txt`.
