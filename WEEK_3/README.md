# RAG Pipeline + Tool-Augmented Agent

Summer of Science 2026 — Week 3 Practical Deliverable

Extends the Week 2 CLI chatbot with document retrieval, combining
Retrieval-Augmented Generation (RAG) with general tool use in a single
agent loop, as required by the Week 3 plan ("combining retrieval with
tool use in a single agent loop").

## What's here

| File | Purpose |
|---|---|
| `retrieval.py` | Loads PDFs, chunks them, indexes them into ChromaDB, and exposes `search(query)` |
| `rag_agent.py` | The agent: Week 2's `calculator` + `get_datetime` tools, plus a new `search_documents` tool, in one agent loop |
| `chatbot_tools.py` | Week 2's chatbot module, imported here for its `calculator`/`get_datetime` functions |
| `make_sample_pdf.py` | Generates a small sample PDF (transformer/RAG notes) for testing — **replace `sample_pdfs/` with your own PDFs for real use** |
| `test_pipeline.py` | Offline tests for chunking, PDF loading, and tool wiring |
| `sample_pdfs/` | PDF corpus directory — drop any PDFs here to index them |
| `chroma_store/` | Auto-created on first index — ChromaDB's persistent on-disk vector store (not committed to git; see `.gitignore`) |

## Setup

```bash
pip install anthropic chromadb pypdf
export ANTHROPIC_API_KEY='your-key-here'
```

## Usage

**1. Index your PDF corpus** (one-time, or whenever the corpus changes):

```bash
python3 retrieval.py
```

This indexes every PDF in `sample_pdfs/` into a persistent ChromaDB
collection. On first run, ChromaDB downloads its default embedding
model (`all-MiniLM-L6-v2`, ~80MB) from HuggingFace — this requires
network access once; the model is then cached locally.

**2. Run the agent:**

```bash
python3 rag_agent.py
```

## How retrieval works (Section 4.2–4.3 of the report)

1. Each PDF is loaded with `pypdf` and its text concatenated across pages.
2. Text is split into ~800-character overlapping chunks (150-character
   overlap) so sentences spanning a chunk boundary aren't lost entirely.
3. Each chunk is embedded by ChromaDB's default embedding model and
   stored persistently on disk, alongside its source filename as metadata.
4. At query time, the query is embedded with the same model and compared
   against every stored chunk via cosine similarity; the top-k (default
   3) most similar chunks are returned.

## How the agent loop works (Section 4.4 of the report)

Identical structure to the Week 2 chatbot, now with three tools instead
of two. On each turn, the model decides — per query — whether it needs:
- `search_documents`: for questions about the indexed PDF content
- `calculator`: for arithmetic, including on numbers just retrieved
- `get_datetime`: for date/time questions
- no tool at all, for general conversation

The model can also chain tools (e.g., retrieve a number from a document,
then calculate with it) within the same turn, since the loop keeps
calling the API and executing tools until a final text-only response is
produced.

## Example interaction

```
You: What does the document say about multi-head attention?
  [tool call: search_documents({'query': 'multi-head attention'})]
  [tool result: [Passage 1 | source: transformer_rag_notes.pdf] ...]
Assistant: According to transformer_rag_notes.pdf, multi-head attention
computes several attention distributions in parallel ("heads"), each of
which can specialize in a different kind of relationship between tokens...

You: What's 15% of 800?
  [tool call: calculator({'expression': '0.15 * 800'})]
  [tool result: 120.0]
Assistant: 15% of 800 is 120.
```

## Using your own PDFs

Replace the contents of `sample_pdfs/` with any PDF(s) you want to
query, then re-run `python3 retrieval.py` (it resets the index each
time it's run, so re-indexing after adding/removing PDFs is safe and
doesn't duplicate old chunks).

## Offline tests

```bash
python3 test_pipeline.py
```

Verifies chunking behaviour, PDF text extraction, and that every tool
schema has a correctly matching registered function — without making
any API calls.
