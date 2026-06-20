"""
RAG Agent: Retrieval + Tool Use in a Single Agent Loop
Summer of Science 2026 - Week 3 Practical Deliverable

Extends the Week 2 CLI chatbot (calculator, get_datetime) with a third
tool, search_documents, backed by a ChromaDB vector index over a PDF
corpus. The model decides per-query whether it needs to search the
documents, do arithmetic, check the date, several of these in sequence,
or none at all - exactly the agentic loop described in the report
(Section 4.4): observe -> reason -> act -> observe again.

Setup:
    pip install anthropic chromadb pypdf
    export ANTHROPIC_API_KEY='your-key-here'

Usage:
    # one-time (or whenever the PDF corpus changes): build the index
    python3 retrieval.py

    # then run the agent
    python3 rag_agent.py
"""

import os
import sys

from anthropic import Anthropic

# Reuse the calculator and get_datetime tools + schemas from Week 2
from chatbot_tools import calculator, get_datetime, run_tool as _run_base_tool

# Week 3's new tool: document retrieval
from retrieval import search as search_documents, DEFAULT_TOP_K


# ---------------------------------------------------------------------------
# === Tool 3: Document search (RAG retrieval) ===
# ---------------------------------------------------------------------------

def search_documents_tool(query: str, top_k: int = DEFAULT_TOP_K) -> str:
    """
    Search the indexed PDF corpus for passages relevant to `query` and
    return them formatted as plain text, each tagged with its source
    file, for the model to read and cite.
    """
    matches = search_documents(query, top_k=top_k)
    if not matches:
        return ("No indexed documents found. Has the corpus been indexed yet? "
                "Run 'python3 retrieval.py' first.")

    formatted = []
    for i, m in enumerate(matches, start=1):
        formatted.append(f"[Passage {i} | source: {m['source']}]\n{m['text']}")
    return "\n\n".join(formatted)


# ---------------------------------------------------------------------------
# === Combined tool registry (Week 2 tools + Week 3 retrieval tool) ===
# ---------------------------------------------------------------------------

TOOLS = {
    "calculator": calculator,
    "get_datetime": get_datetime,
    "search_documents": search_documents_tool,
}

TOOL_SCHEMAS = [
    {
        "name": "calculator",
        "description": (
            "Evaluate a basic arithmetic expression and return the numeric "
            "result. Use this for any calculation, including ones involving "
            "numbers you just retrieved from a document."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A valid arithmetic expression, e.g. '12 * (3 + 4)'.",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "get_datetime",
        "description": "Get the current real-world date and/or time.",
        "input_schema": {
            "type": "object",
            "properties": {
                "format": {
                    "type": "string",
                    "enum": ["date", "time", "both"],
                    "description": "Whether to return the date, the time, or both (default: both).",
                }
            },
            "required": [],
        },
    },
    {
        "name": "search_documents",
        "description": (
            "Search the indexed PDF document corpus for passages relevant to "
            "a query, and return the most relevant matches with their source "
            "file. Use this whenever the user asks a question that should be "
            "answered using the content of the indexed documents, rather than "
            "from general knowledge. Always base your answer on the returned "
            "passages and mention which source they came from."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query - typically the user's question, "
                                    "or a focused rephrasing of it.",
                },
                "top_k": {
                    "type": "integer",
                    "description": f"Number of passages to retrieve (default: {DEFAULT_TOP_K}).",
                },
            },
            "required": ["query"],
        },
    },
]


# ---------------------------------------------------------------------------
# === Agent loop (same structure as Week 2, with one more tool available) ===
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a helpful, concise CLI assistant with three tools: a calculator, "
    "get_datetime, and search_documents (which searches an indexed PDF corpus). "
    "Use search_documents whenever a question could plausibly be answered by the "
    "indexed documents, and always ground document-based answers in the returned "
    "passages, citing the source file. Use calculator and get_datetime as in "
    "previous turns. If a question needs no tool, answer directly and briefly."
)

MODEL_NAME = "claude-sonnet-4-6"
MAX_TOKENS = 1024


def run_tool(tool_name: str, tool_input: dict) -> str:
    if tool_name not in TOOLS:
        return f"Error: unknown tool '{tool_name}'."
    try:
        return str(TOOLS[tool_name](**tool_input))
    except Exception as exc:
        return f"Error running tool '{tool_name}': {exc}"


def chat_loop():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: Please set the ANTHROPIC_API_KEY environment variable first.")
        sys.exit(1)

    client = Anthropic(api_key=api_key)
    messages = []

    print("=" * 70)
    print("  RAG Agent (Claude + calculator, get_datetime, search_documents)")
    print("  Type 'exit' or 'quit' to end the conversation.")
    print("=" * 70)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        while True:
            response = client.messages.create(
                model=MODEL_NAME,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                messages=messages,
            )
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                final_text = "".join(
                    block.text for block in response.content if block.type == "text"
                )
                print(f"\nAssistant: {final_text}")
                break

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"  [tool call: {block.name}({block.input})]")
                    result = run_tool(block.name, block.input)
                    preview = result if len(result) < 200 else result[:200] + "..."
                    print(f"  [tool result: {preview}]")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            messages.append({"role": "user", "content": tool_results})


if __name__ == "__main__":
    chat_loop()
