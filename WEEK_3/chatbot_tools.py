"""
CLI Chatbot with Tool Use (Function Calling)
Summer of Science 2026 - Week 2 Practical Deliverable

A command-line chatbot powered by the Anthropic Claude API, demonstrating
function calling / tool use with two tools:
    1. calculator   - evaluates arithmetic expressions
    2. get_datetime - returns the current date and/or time

Run with:
    python chatbot.py
"""

import os
import sys
import ast
import operator
from datetime import datetime

from anthropic import Anthropic


# ---------------------------------------------------------------------------
# === Tool 1: Calculator ===
# ---------------------------------------------------------------------------
# We deliberately avoid eval() for safety. Instead, we parse the expression
# into a Python AST and only allow a small whitelist of safe operations.
# This means the calculator can never execute arbitrary code, even if the
# model (or a user) tries to pass something malicious as an "expression".

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node):
    """Recursively evaluate a restricted AST node. Raises ValueError on
    anything outside the allowed operator whitelist."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value)}")
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        return _ALLOWED_OPERATORS[op_type](left, right)
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        return _ALLOWED_OPERATORS[op_type](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> str:
    """
    Safely evaluate a basic arithmetic expression.

    Supports +, -, *, /, **, %, parentheses, and unary +/-.
    Does NOT use eval() - expressions are parsed into a restricted AST
    and only whitelisted operators are executed.
    """
    try:
        parsed = ast.parse(expression, mode="eval")
        result = _safe_eval(parsed.body)
        return str(result)
    except ZeroDivisionError:
        return "Error: division by zero."
    except Exception as exc:
        return f"Error: could not evaluate expression ({exc})."


# ---------------------------------------------------------------------------
# === Tool 2: Current date/time ===
# ---------------------------------------------------------------------------

def get_datetime(format: str = "both") -> str:
    """
    Return the current date and/or time.

    format: one of "date", "time", or "both" (default).
    """
    now = datetime.now()
    if format == "date":
        return now.strftime("%A, %d %B %Y")
    if format == "time":
        return now.strftime("%H:%M:%S")
    return now.strftime("%A, %d %B %Y, %H:%M:%S")


# ---------------------------------------------------------------------------
# === Tool registry: maps tool name -> (callable, schema for the API) ===
# ---------------------------------------------------------------------------

TOOLS = {
    "calculator": calculator,
    "get_datetime": get_datetime,
}

TOOL_SCHEMAS = [
    {
        "name": "calculator",
        "description": (
            "Evaluate a basic arithmetic expression and return the numeric "
            "result. Supports addition, subtraction, multiplication, "
            "division, exponentiation, modulo, and parentheses. Use this "
            "whenever the user asks for a calculation, even a simple one, "
            "instead of computing it yourself."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": (
                        "A valid arithmetic expression, e.g. '12 * (3 + 4)' "
                        "or '2 ** 10 / 5'."
                    ),
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "get_datetime",
        "description": (
            "Get the current real-world date and/or time. Use this whenever "
            "the user asks what the date or time is, or needs the current "
            "date/time to answer a question (e.g. day-of-week calculations)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "format": {
                    "type": "string",
                    "enum": ["date", "time", "both"],
                    "description": "Whether to return just the date, just "
                                    "the time, or both (default: both).",
                }
            },
            "required": [],
        },
    },
]


# ---------------------------------------------------------------------------
# === Agent loop ===
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a helpful, concise CLI assistant. You have access to two "
    "tools: a calculator for arithmetic, and get_datetime for the current "
    "date/time. Use a tool whenever it would give a more accurate answer "
    "than reasoning alone, especially for any arithmetic or date/time "
    "question. Otherwise, answer directly and briefly, since this is a "
    "terminal interface."
)

MODEL_NAME = "claude-sonnet-4-6"
MAX_TOKENS = 1024


def run_tool(tool_name: str, tool_input: dict) -> str:
    """Look up and execute a tool by name, returning its string result."""
    if tool_name not in TOOLS:
        return f"Error: unknown tool '{tool_name}'."
    func = TOOLS[tool_name]
    try:
        return str(func(**tool_input))
    except Exception as exc:
        return f"Error running tool '{tool_name}': {exc}"


def chat_loop():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print(
            "ERROR: Please set the ANTHROPIC_API_KEY environment variable "
            "before running this chatbot.\n"
            "  export ANTHROPIC_API_KEY='your-key-here'   (macOS/Linux)\n"
            "  set ANTHROPIC_API_KEY=your-key-here          (Windows cmd)"
        )
        sys.exit(1)

    client = Anthropic(api_key=api_key)
    messages = []  # full conversation history sent on every call (stateless API)

    print("=" * 60)
    print("  CLI Chatbot (Claude + Tools: calculator, get_datetime)")
    print("  Type 'exit' or 'quit' to end the conversation.")
    print("=" * 60)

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

        # The agent loop: keep calling the API and executing tools until
        # the model produces a final text-only response (stop_reason != "tool_use").
        while True:
            response = client.messages.create(
                model=MODEL_NAME,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                messages=messages,
            )

            # Record the assistant's turn (may contain text and/or tool_use blocks)
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                # Final answer - print all text blocks and break out to await next user input
                final_text = "".join(
                    block.text for block in response.content if block.type == "text"
                )
                print(f"\nAssistant: {final_text}")
                break

            # Model wants to use one or more tools. Execute each tool_use
            # block and collect the results to send back.
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"  [tool call: {block.name}({block.input})]")
                    result = run_tool(block.name, block.input)
                    print(f"  [tool result: {result}]")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })

            # Send tool results back as a user-role message; the loop then
            # re-calls the API so the model can use the results.
            messages.append({"role": "user", "content": tool_results})


if __name__ == "__main__":
    chat_loop()
