"""Step 2: clean the OCR text.

Five methods, each one counted so the terminal can show how much it changed:
  1. Whitespace Removal        - join broken lines into paragraphs, drop extra spaces
  2. Header and Footer Removal - lines that repeat at the top or bottom of most pages
  3. Page Number Removal       - "Page 2 of 4", "- 2 -", a bare "2"
  4. Duplicate Text Removal    - a paragraph that already appeared earlier in the document
  5. Text Normalization        - unicode clean-up, curly quotes/dashes, words split by a hyphen
"""

import re
import unicodedata
from collections import Counter

METHODS = [
    "Whitespace Removal",
    "Header and Footer Removal",
    "Page Number Removal",
    "Duplicate Text Removal",
    "Text Normalization",
]

PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:page\s*\d+(?:\s*(?:of|/)\s*\d+)?|[-–—\s]*\d{1,3}[-–—\s]*)\s*$",
    re.IGNORECASE,
)

CHAR_FIXES = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "•": "-", " ": " ",
}


def _line_key(line):
    """Key used to spot repeated header/footer lines (digits ignored)."""
    return re.sub(r"\d+", "#", line.strip().lower())


def _edge_indexes(lines, n=3):
    """Positions of the first and last n non-empty lines of a page."""
    non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
    return set(non_empty[:n] + non_empty[-n:])


def remove_page_numbers(lines):
    kept = [ln for ln in lines if not (ln.strip() and PAGE_NUMBER_RE.match(ln))]
    return kept, len(lines) - len(kept)


def find_repeated_edge_lines(pages_lines, min_share=0.75):
    """Lines that show up near the top/bottom of most pages (75% or more)."""
    counter = Counter()
    for lines in pages_lines:
        counter.update({_line_key(lines[i]) for i in _edge_indexes(lines)})
    min_pages = max(2, int(len(pages_lines) * min_share + 0.5))
    return {key for key, count in counter.items() if count >= min_pages}


def remove_headers_footers(lines, repeated):
    edge = _edge_indexes(lines)
    kept = [ln for i, ln in enumerate(lines) if not (i in edge and _line_key(ln) in repeated)]
    return kept, len(lines) - len(kept)


def normalize_text(text):
    count = 0
    nfkc = unicodedata.normalize("NFKC", text)
    count += sum(1 for a, b in zip(text, nfkc) if a != b) + abs(len(text) - len(nfkc))
    text = nfkc
    for bad, good in CHAR_FIXES.items():
        count += text.count(bad)
        text = text.replace(bad, good)
    # a word split across two lines: "automa-\ntically" -> "automatically"
    text, n = re.subn(r"([a-z])-\n([a-z])", r"\1\2", text)
    count += n
    return text, count


def fix_whitespace(text):
    """Rebuild paragraphs: blank line = paragraph break, single newline = same paragraph."""
    count = 0
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        count += len(lines) - 1            # line breaks joined
        para = " ".join(lines)
        para, n = re.subn(r"[ \t]{2,}", " ", para)
        count += n
        paragraphs.append(para)
    return paragraphs, count


def _para_key(para):
    return re.sub(r"[^a-z0-9]", "", para.lower())


def clean_pages(pages):
    """Clean every page. Returns (clean_pages, counts, chars_before, chars_after)."""
    counts = {m: 0 for m in METHODS}
    chars_before = sum(len(p["text"]) for p in pages)

    pages_lines = []
    for p in pages:
        lines, n = remove_page_numbers(p["text"].split("\n"))
        counts["Page Number Removal"] += n
        pages_lines.append(lines)

    repeated = find_repeated_edge_lines(pages_lines)
    seen_paragraphs = set()
    cleaned = []
    for p, lines in zip(pages, pages_lines):
        lines, n = remove_headers_footers(lines, repeated)
        counts["Header and Footer Removal"] += n

        text, n = normalize_text("\n".join(lines))
        counts["Text Normalization"] += n

        paragraphs, n = fix_whitespace(text)
        counts["Whitespace Removal"] += n

        kept = []
        for para in paragraphs:
            key = _para_key(para)
            if len(key) > 40 and key in seen_paragraphs:
                counts["Duplicate Text Removal"] += 1
                continue
            seen_paragraphs.add(key)
            kept.append(para)

        cleaned.append({"page": p["page"], "text": "\n\n".join(kept)})

    chars_after = sum(len(p["text"]) for p in cleaned)
    return cleaned, counts, chars_before, chars_after
