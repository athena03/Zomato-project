"""Rebuild the persisted Chroma collection with one command:  python scripts/partD_build_index.py"""
import numpy as np

from app.reporting import write_section
from app.retrieval import CHROMA_PATH, COLLECTION, build_index, get_embedder, load_corpus

REPORT = "reports/partD_support_assistant.md"

corpus = load_corpus()
embedder = get_embedder([d["indexed"] for d in corpus])
collection = build_index(corpus, embedder, CHROMA_PATH)       # asserts dimension and unit length inside
vectors = embedder.encode([d["indexed"] for d in corpus])
norms = np.linalg.norm(vectors, axis=1)
assert vectors.shape[1] == embedder.dim and np.allclose(norms, 1.0, atol=1e-6)
print(f"Embedder: {embedder.name}; dimension {embedder.dim}; all {len(vectors)} vectors have unit length "
      f"(largest deviation {np.abs(norms - 1).max():.2e})")

# Document lengths and the chunking check
len_text = max(len(d["text"]) for d in corpus)
len_indexed = max(len(d["indexed"]) for d in corpus)
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    chunks_text = [len(splitter.split_text(d["text"])) for d in corpus]
    chunks_indexed = [len(splitter.split_text(d["indexed"])) for d in corpus]
    splitter_name = "`RecursiveCharacterTextSplitter(chunk_size=300)`"
except ImportError:                                            # own minimal equivalent for these short texts
    chunks_text = [1 if len(d["text"]) <= 300 else 2 for d in corpus]
    chunks_indexed = [1 if len(d["indexed"]) <= 300 else 2 for d in corpus]
    splitter_name = "a chunk-size-300 length check"
assert all(n == 1 for n in chunks_text) and all(n == 1 for n in chunks_indexed), "a document was split"
print(f"Longest policy text {len_text} characters; longest indexed string {len_indexed}; "
      f"all {len(corpus)} documents are single chunks")

# Persisted collection: count, space and one metadata-filtered query
count = collection.count()
query = "How do I get my money back for a cancelled order?"
res = collection.query(query_embeddings=embedder.encode([query]).tolist(), n_results=3, where={"category": "RF"})
rows = [(i, 1 - d, doc) for i, d, doc in zip(res["ids"][0], res["distances"][0], res["documents"][0])]
print(f"Collection '{COLLECTION}' count: {count}")
print(f"Filtered query (category RF only): {query!r}")
for i, sim, doc in rows:
    print(f"  {i}  similarity {sim:.4f}  {doc}")

filtered_md = ["| Rank | doc_id | Similarity (1 - distance) | Indexed string |", "| --- | --- | --- | --- |"]
filtered_md += [f"| {n} | {i} | {sim:.4f} | {doc} |" for n, (i, sim, doc) in enumerate(rows, start=1)]
standin_note = ("" if not embedder.is_standin else
                "\n> **Note:** the sentence-embedding model could not be loaded in this run, so the dense retriever uses the "
                "TF-IDF stand-in the brief allows. Its column is labelled accordingly.\n")
section = f"""## 2. Retrieval index

Each document is indexed as the string `"<doc_id>: <text>"` (for example `ZPOL-GC-04: Gift cards are valid for 12 months ...`)
by every retriever and by the guardrail, because customers quote policy identifiers. Embedding model: **{embedder.name}**
(dimension {embedder.dim}), normalised embeddings, the same model for documents and queries.{standin_note}

- Assertion: every one of the {len(corpus)} document vectors has dimension {embedder.dim} and unit length (largest deviation {np.abs(norms - 1).max():.1e}, tolerance 1e-6).
- Longest policy text: **{len_text} characters**. Longest indexed string `"<doc_id>: <text>"`: **{len_indexed} characters**.
- {splitter_name} leaves all {len(corpus)} documents as **single chunks**, for the text alone and for the indexed string (asserted).
- **Why not split:** each policy is one self-contained rule of at most {len_indexed} characters. Splitting it would separate a condition from its
  consequence (for example the 30-minute threshold from the INR 75 credit) and give the retriever fragments that are no longer a complete answer,
  so one document is one chunk.
- Persisted ChromaDB collection `{COLLECTION}` in `{CHROMA_PATH}/`, created with **cosine distance** (Chroma's default is squared Euclidean);
  metadata `{{"category": <two letters after ZPOL->}}`. Chroma returns a distance, so similarity = 1 - distance.
- **Collection count: {count}.**
- Rebuild with one command: `python scripts/partD_build_index.py` (the Chroma folder is in `.gitignore`).

Query restricted by metadata (`where={{"category": "RF"}}`, refund policies only) for "{query}":

""" + "\n".join(filtered_md)
write_section(REPORT, "index", section, title="Part D: support assistant")
print(f"Wrote the index section of {REPORT}")
