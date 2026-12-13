"""Retrieval for the support assistant: dense (Chroma, cosine), BM25, hybrid (RRF) and cross-encoder re-ranking.

Every retriever indexes the string "<doc_id>: <text>" so that policy identifiers can be searched.
"""
import json
import os
import re

import numpy as np
from rank_bm25 import BM25Okapi

DATA_PATH = "data/help_center.json"
CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "all-MiniLM-L6-v2"
CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60


def tokenize(text):
    """Letters and digits only: 'ZPOL-GC-04' becomes zpol, gc, 04."""
    return re.findall(r"[a-z0-9]+", text.lower())


def load_corpus(path=DATA_PATH):
    with open(path, encoding="utf-8") as fh:
        docs = json.load(fh)
    return [{"doc_id": d["doc_id"], "text": d["text"], "indexed": f"{d['doc_id']}: {d['text']}",
             "category": d["doc_id"].split("-")[1]} for d in docs]


class TfidfEmbedder:
    """Fallback dense stand-in (the brief allows TF-IDF vectors if the model download is blocked)."""

    def __init__(self, corpus_texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.name = "TF-IDF stand-in (cosine)"
        self.is_standin = True
        self.vectorizer = TfidfVectorizer(token_pattern=r"[a-z0-9]+").fit(corpus_texts)
        self.dim = len(self.vectorizer.vocabulary_)

    def encode(self, texts):
        return self.vectorizer.transform(texts).toarray().astype(np.float32)   # rows are L2-normalised


class SentenceEmbedder:
    """all-MiniLM-L6-v2 with normalised embeddings; the same model embeds documents and queries."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBED_MODEL)
        self.name = EMBED_MODEL
        self.is_standin = False
        self.dim = int(len(self.model.encode(["dimension probe"], normalize_embeddings=True)[0]))

    def encode(self, texts):
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True), dtype=np.float32)


def get_embedder(corpus_texts):
    """The real sentence-embedding model if it can be loaded, otherwise the TF-IDF stand-in."""
    if os.environ.get("ZOMATO_FORCE_TFIDF") != "1":
        try:
            return SentenceEmbedder()
        except Exception as exc:                                    # offline, blocked, not installed
            print(f"[retrieval] sentence-embedding model unavailable ({type(exc).__name__}); using TF-IDF stand-in")
    return TfidfEmbedder(corpus_texts)


def load_cross_encoder():
    if os.environ.get("ZOMATO_FORCE_TFIDF") == "1":
        return None
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(CROSS_MODEL)
    except Exception as exc:
        print(f"[retrieval] cross-encoder unavailable ({type(exc).__name__}); re-ranking will equal the hybrid order")
        return None


def build_index(corpus, embedder, path=CHROMA_PATH):
    """(Re)create the persisted cosine Chroma collection. Returns the collection."""
    import chromadb
    vectors = embedder.encode([d["indexed"] for d in corpus])
    assert vectors.shape == (len(corpus), embedder.dim), "unexpected embedding dimension"
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6), "a document vector is not unit length"
    client = chromadb.PersistentClient(path=path)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    meta = {"embedder": embedder.name}
    try:
        col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}}, metadata=meta)
    except TypeError:                                              # older Chroma versions
        col = client.create_collection(COLLECTION, metadata={**meta, "hnsw:space": "cosine"})
    col.add(ids=[d["doc_id"] for d in corpus], embeddings=vectors.tolist(),
            documents=[d["indexed"] for d in corpus],
            metadatas=[{"category": d["category"]} for d in corpus])
    return col


class Retriever:
    """Four retrievers over the same corpus. Each returns a list of (doc_id, score), best first."""

    def __init__(self, path=CHROMA_PATH, rebuild=False, use_cross_encoder=True, data_path=DATA_PATH):
        import chromadb
        self.corpus = load_corpus(data_path)
        self.by_id = {d["doc_id"]: d for d in self.corpus}
        self.embedder = get_embedder([d["indexed"] for d in self.corpus])
        self.cross_encoder = load_cross_encoder() if use_cross_encoder else None
        self.bm25 = BM25Okapi([tokenize(d["indexed"]) for d in self.corpus])
        client = chromadb.PersistentClient(path=path)
        self.collection = None
        if not rebuild:
            try:
                col = client.get_collection(COLLECTION)
                if col.count() == len(self.corpus) and (col.metadata or {}).get("embedder") == self.embedder.name:
                    self.collection = col
            except Exception:
                pass
        if self.collection is None:
            self.collection = build_index(self.corpus, self.embedder, path)

    # (a) dense retrieval by cosine similarity
    def dense(self, query, k=10, category=None):
        vec = self.embedder.encode([query])
        if not np.any(vec):                                         # no overlap at all (TF-IDF stand-in)
            return []
        kwargs = {"where": {"category": category}} if category else {}
        res = self.collection.query(query_embeddings=vec.tolist(), n_results=min(k, len(self.corpus)), **kwargs)
        return [(i, 1.0 - dist) for i, dist in zip(res["ids"][0], res["distances"][0])]   # similarity = 1 - distance

    # (b) BM25 keyword retrieval, positive scores only
    def bm25_search(self, query, k=10):
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(((d["doc_id"], float(s)) for d, s in zip(self.corpus, scores) if s > 0),
                        key=lambda t: (-t[1], t[0]))
        return ranked[:k]

    # (c) hybrid: reciprocal rank fusion of the two top-10 lists, k = 60
    def hybrid(self, query, k=10):
        dense = [i for i, _ in self.dense(query, 10)]
        sparse = [i for i, _ in self.bm25_search(query, 10)]
        scores = {}
        for ranking in (dense, sparse):
            for rank, doc_id in enumerate(ranking, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(scores.items(), key=lambda t: (-t[1], t[0]))[:k]

    # (d) the hybrid top 10 re-ordered by a cross-encoder (or unchanged if none is available)
    def rerank(self, query, k=10):
        candidates = self.hybrid(query, 10)
        if self.cross_encoder is None or not candidates:
            return candidates[:k]
        pairs = [(query, self.by_id[i]["indexed"]) for i, _ in candidates]
        scores = self.cross_encoder.predict(pairs)
        order = sorted(zip([i for i, _ in candidates], map(float, scores)), key=lambda t: (-t[1], t[0]))
        return order[:k]

    def search(self, query, method="hybrid", k=10):
        return {"dense": self.dense, "bm25": self.bm25_search, "hybrid": self.hybrid,
                "rerank": self.rerank}[method](query, k)
