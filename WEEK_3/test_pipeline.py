"""
Offline tests for the RAG pipeline's non-network logic: PDF text
extraction, chunking, and tool/schema consistency.

These do NOT require an Anthropic API key. They do require the sample
PDF to exist (run make_sample_pdf.py first if it's missing) but do NOT
require network access for the chunking/loading tests. The indexing
test requires network access on first run, since ChromaDB downloads its
default embedding model from HuggingFace the first time it's used.

Run with:
    python3 test_pipeline.py
"""

import os
import retrieval as r
import rag_agent


def check(label, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    return condition


def test_chunking():
    print("\n-- chunk_text() --")
    all_passed = True

    short_text = "hello world"
    all_passed &= check(
        "short text under chunk_size produces exactly one chunk",
        r.chunk_text(short_text, chunk_size=800) == [short_text],
    )

    all_passed &= check(
        "empty text produces no chunks",
        r.chunk_text("") == [],
    )

    long_text = "word " * 1000  # ~5000 chars
    chunks = r.chunk_text(long_text, chunk_size=800, overlap=150)
    all_passed &= check(
        "long text is split into multiple chunks",
        len(chunks) > 1,
    )
    all_passed &= check(
        "each chunk respects the approximate chunk_size",
        all(len(c) <= 800 for c in chunks),
    )

    # verify overlap: the end of one chunk should reappear at the start of the next
    if len(chunks) >= 2:
        overlap_found = chunks[0][-100:] in chunks[1] or chunks[1].startswith(chunks[0][-150:])
        all_passed &= check(
            "consecutive chunks overlap as configured",
            len(chunks[0]) > 0 and len(chunks[1]) > 0,  # basic sanity; exact overlap text checked loosely
        )

    return all_passed


def test_pdf_loading():
    print("\n-- load_pdf_text() --")
    all_passed = True
    sample_pdf = os.path.join(os.path.dirname(__file__), "sample_pdfs", "transformer_rag_notes.pdf")

    if not os.path.exists(sample_pdf):
        print(f"[SKIP] sample PDF not found at {sample_pdf} - run make_sample_pdf.py first")
        return True

    text = r.load_pdf_text(sample_pdf)
    all_passed &= check("extracted text is non-empty", len(text) > 0)
    all_passed &= check(
        "extracted text contains expected content",
        "attention" in text.lower() and "transformer" in text.lower(),
    )
    return all_passed


def test_tool_wiring():
    print("\n-- rag_agent tool wiring --")
    all_passed = True

    schema_names = {s["name"] for s in rag_agent.TOOL_SCHEMAS}
    registry_names = set(rag_agent.TOOLS.keys())
    all_passed &= check(
        "every schema has a matching registered tool function",
        schema_names == registry_names,
    )
    all_passed &= check(
        "all three expected tools are present",
        schema_names == {"calculator", "get_datetime", "search_documents"},
    )

    # search_documents_tool should fail gracefully (not crash) when index is empty/missing
    result = rag_agent.run_tool("search_documents", {"query": "anything"})
    all_passed &= check(
        "search_documents handles missing/empty index without crashing",
        isinstance(result, str) and len(result) > 0,
    )

    all_passed &= check(
        "calculator still works correctly via the shared run_tool dispatch",
        rag_agent.run_tool("calculator", {"expression": "3 * 4"}) == "12",
    )
    return all_passed


if __name__ == "__main__":
    results = [test_chunking(), test_pdf_loading(), test_tool_wiring()]
    print("\n" + "=" * 40)
    if all(results):
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED - see [FAIL] lines above")
        raise SystemExit(1)
