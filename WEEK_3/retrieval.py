"""
Retrieval module for the RAG pipeline.
Summer of Science 2026 - Week 3 Practical Deliverable

Responsibilities:
    1. Load and chunk PDF documents from a corpus directory.
    2. Embed and index those chunks into a persistent ChromaDB collection.
    3. Provide a simple search(query) function for similarity-based retrieval.

ChromaDB's default embedding function (a local sentence-transformer model,
all-MiniLM-L6-v2) is used so this runs without needing a separate
embeddings API key - only the Anthropic API key is needed for chat/generation.
"""

import os
import glob

import chromadb
from pypdf import PdfReader


# ---------------------------------------------------------------------------
# === Config ===
# ---------------------------------------------------------------------------

CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "chroma_store")
COLLECTION_NAME = "pdf_corpus"
CHUNK_SIZE = 800        # characters per chunk
CHUNK_OVERLAP = 150     # characters of overlap between consecutive chunks
DEFAULT_TOP_K = 3


# ---------------------------------------------------------------------------
# === PDF loading and chunking ===
# ---------------------------------------------------------------------------

def load_pdf_text(pdf_path: str) -> str:
    """Extract and concatenate all text from a PDF file."""
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """
    Split text into overlapping chunks of approximately `chunk_size`
    characters. Overlap helps avoid losing context for sentences that
    straddle a chunk boundary.
    """
    text = " ".join(text.split())  # normalize whitespace
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap if end - overlap > start else end
    return chunks


# ---------------------------------------------------------------------------
# === ChromaDB setup ===
# ---------------------------------------------------------------------------

def get_collection():
    """Return a persistent ChromaDB collection, creating it if needed."""
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def index_pdf_corpus(corpus_dir: str, reset: bool = False) -> int:
    """
    Load every PDF in `corpus_dir`, chunk it, and add the chunks to the
    ChromaDB collection (embeddings are computed automatically by
    ChromaDB's default embedding function).

    If `reset` is True, any existing collection is deleted first, so
    re-running this function does not duplicate chunks.

    Returns the total number of chunks indexed.
    """
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    if reset:
        try:
            client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass  # collection may not exist yet on first run
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    pdf_paths = sorted(glob.glob(os.path.join(corpus_dir, "*.pdf")))
    if not pdf_paths:
        print(f"No PDFs found in {corpus_dir}")
        return 0

    all_chunks, all_ids, all_metadatas = [], [], []
    for pdf_path in pdf_paths:
        filename = os.path.basename(pdf_path)
        text = load_pdf_text(pdf_path)
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{filename}::chunk_{i}")
            all_metadatas.append({"source": filename, "chunk_index": i})
        print(f"  Loaded '{filename}': {len(chunks)} chunks")

    if all_chunks:
        collection.add(documents=all_chunks, ids=all_ids, metadatas=all_metadatas)

    return len(all_chunks)


def search(query: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """
    Embed `query` and return the top_k most similar chunks from the
    indexed corpus, each as a dict with 'text', 'source', and 'distance'.
    """
    collection = get_collection()
    if collection.count() == 0:
        return []

    results = collection.query(query_texts=[query], n_results=top_k)

    matches = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]
    for doc, meta, dist in zip(docs, metas, dists):
        matches.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "distance": round(dist, 4),
        })
    return matches


# ---------------------------------------------------------------------------
# === CLI entry point for (re)indexing the corpus directly ===
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    corpus_dir = os.path.join(os.path.dirname(__file__), "sample_pdfs")
    print(f"Indexing PDFs from: {corpus_dir}")
    count = index_pdf_corpus(corpus_dir, reset=True)
    print(f"Done. Indexed {count} chunks into collection '{COLLECTION_NAME}'.")

    # quick smoke test
    print("\nSample query: 'What is multi-head attention?'")
    for match in search("What is multi-head attention?", top_k=2):
        print(f"  [{match['source']} | distance={match['distance']}] {match['text'][:120]}...")
