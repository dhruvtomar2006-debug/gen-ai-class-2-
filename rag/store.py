"""Steps 4 and 5: embed the chunks with SBERT and store them in ChromaDB."""

import shutil
import time

import chromadb
from chromadb.config import Settings


def embed_chunks(chunks, model):
    start = time.time()
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    return vectors, time.time() - start


def build_vector_store(chunks, vectors, path, name, fresh=True):
    """Create a ChromaDB collection that uses cosine distance and add every chunk."""
    if fresh:
        shutil.rmtree(path, ignore_errors=True)   # fresh start on every run
    client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
    collection = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[c["id"] for c in chunks],
        embeddings=[v.tolist() for v in vectors],
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"]} for c in chunks],
    )
    return collection
