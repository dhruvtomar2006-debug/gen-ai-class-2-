"""Step 6: retrieval.

Naive RAG  : plain dense search, top 3 from ChromaDB.
Hybrid RAG : dense search (ChromaDB) + BM25 keyword search, merged with
             Reciprocal Rank Fusion:  RRF(d) = sum over lists of 1 / (k + rank(d)).
"""

import re

import numpy as np
from rank_bm25 import BM25Okapi

STOPWORDS = set("""
a an the and or but if of to in on at for from by with about as is are was were be been being am
i me my we our you your he she it its they them their this that these those what which who whom
when where why how do does did can could will would shall should may might must have has had
not no so than too very just also any some all each more most other into out up down over
there here get got please tell want need know
""".split())


def tokenize(text):
    """Lowercase words, no stopwords, with a very light suffix stemmer
    so 'borrowing', 'borrowed' and 'borrow' match in BM25."""
    tokens = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOPWORDS:
            continue
        for suffix in ("ing", "ed", "s"):
            if len(word) > 4 and word.endswith(suffix) and not word.endswith("ss"):
                word = word[: -len(suffix)]
                break
        tokens.append(word)
    return tokens


class Retriever:
    def __init__(self, collection, chunks, vectors, model, top_k=3, candidates=5, rrf_k=60):
        self.collection = collection
        self.chunks = {c["id"]: c for c in chunks}
        self.ids = [c["id"] for c in chunks]
        self.vectors = dict(zip(self.ids, vectors))
        self.model = model
        self.top_k = top_k
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def embed_query(self, question):
        return self.model.encode([question], normalize_embeddings=True)[0]

    def dense_search(self, query_vec, n):
        """Nearest chunks from ChromaDB. Cosine distance -> similarity = 1 - distance."""
        res = self.collection.query(query_embeddings=[query_vec.tolist()], n_results=n)
        return [(cid, 1.0 - dist) for cid, dist in zip(res["ids"][0], res["distances"][0])]

    def bm25_search(self, question, n):
        scores = self.bm25.get_scores(tokenize(question))
        order = np.argsort(scores)[::-1]
        return [(self.ids[i], float(scores[i])) for i in order[:n] if scores[i] > 0]

    def _result(self, cid, query_vec, **extra):
        chunk = self.chunks[cid]
        similarity = float(np.dot(query_vec, self.vectors[cid]))
        return {"id": cid, "page": chunk["page"], "text": chunk["text"], "similarity": similarity, **extra}

    def naive(self, question):
        query_vec = self.embed_query(question)
        hits = self.dense_search(query_vec, self.top_k)
        return [self._result(cid, query_vec, dense_rank=r) for r, (cid, _) in enumerate(hits, start=1)]

    def hybrid(self, question):
        query_vec = self.embed_query(question)
        dense = self.dense_search(query_vec, self.candidates)
        keyword = self.bm25_search(question, self.candidates)

        dense_rank = {cid: r for r, (cid, _) in enumerate(dense, start=1)}
        bm25_rank = {cid: r for r, (cid, _) in enumerate(keyword, start=1)}

        fused = {}
        for ranks in (dense_rank, bm25_rank):
            for cid, r in ranks.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + r)

        # ties are broken by the dense rank, then by the BM25 rank
        order = sorted(fused, key=lambda c: (-fused[c], dense_rank.get(c, 99), bm25_rank.get(c, 99)))
        return [
            self._result(cid, query_vec, dense_rank=dense_rank.get(cid), bm25_rank=bm25_rank.get(cid), rrf=fused[cid])
            for cid in order[: self.top_k]
        ]
