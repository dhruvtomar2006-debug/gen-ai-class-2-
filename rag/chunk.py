"""Step 3: semantic chunking.

Each page is split into sentences. Neighbouring sentences are compared with the
SBERT model; where the cosine similarity drops below the threshold the topic has
changed, so a new chunk starts. Chunks never cross a page, so every chunk keeps
one page number for citations.
"""

import re

import numpy as np

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def is_heading(unit):
    """Short line with no full stop, like 'Section 2: Borrowing Books'."""
    return len(unit) < 70 and not unit.rstrip().endswith((".", "!", "?"))


def split_into_sentences(text):
    sentences = []
    for para in text.split("\n\n"):
        para = para.strip()
        if para:
            sentences.extend(s.strip() for s in SENTENCE_SPLIT_RE.split(para) if s.strip())
    return sentences


def _group_page(sentences, embeddings, threshold, min_chars, max_chars):
    groups = [[sentences[0]]]
    length = len(sentences[0])
    for i in range(1, len(sentences)):
        sent = sentences[i]
        similarity = float(np.dot(embeddings[i - 1], embeddings[i]))
        heading_alone = len(groups[-1]) == 1 and is_heading(groups[-1][0])

        topic_changed = similarity < threshold and length >= min_chars
        new_section = is_heading(sent) and length >= min_chars
        too_long = length + 1 + len(sent) > max_chars

        if (topic_changed or new_section or too_long) and not heading_alone:
            groups.append([sent])
            length = len(sent)
        else:
            groups[-1].append(sent)
            length += 1 + len(sent)

    # a very small last piece is joined back to the chunk before it
    if len(groups) > 1:
        last = " ".join(groups[-1])
        before = " ".join(groups[-2])
        if len(last) < min_chars and len(before) + 1 + len(last) <= max_chars:
            groups[-2].extend(groups.pop())
    return [" ".join(g) for g in groups]


def semantic_chunk(pages, model, threshold=0.3, min_chars=120, max_chars=700):
    chunks = []
    for page in pages:
        sentences = split_into_sentences(page["text"])
        if not sentences:
            continue
        embeddings = model.encode(sentences, normalize_embeddings=True)
        for text in _group_page(sentences, embeddings, threshold, min_chars, max_chars):
            chunks.append({
                "id": f"p{page['page']}_c{len(chunks):02d}",
                "page": page["page"],
                "text": text,
            })
    return chunks
