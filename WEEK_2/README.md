# CLI Chatbot with Tool Use

Summer of Science 2026 — Week 2 Practical Deliverable

A command-line chatbot built on the Anthropic Claude API, demonstrating
function calling (tool use) with two tools.

## Tools

1. **`calculator(expression)`** — safely evaluates arithmetic expressions
   (`+ - * / ** %`, parentheses). Implemented via Python's `ast` module
   with a whitelist of allowed operators — **not** `eval()`, so it cannot
   execute arbitrary code even if given a malicious expression.

2. **`get_datetime(format)`** — returns the current real-world date,
   time, or both. `format` is one of `"date"`, `"time"`, `"both"`.

## Setup

```bash
pip install anthropic
export ANTHROPIC_API_KEY='your-key-here'
```

## Run

```bash
python3 chatbot.py
```

Type `exit` or `quit` to end the conversation.

## Run the offline tests (no API key needed)

```bash
python3 test_tools.py
```

Verifies the calculator's arithmetic correctness, its rejection of
non-arithmetic / malicious input, and the datetime formatting — all
without making any API calls.

## How the agent loop works

1. User input is appended to a running `messages` list (the API is
   stateless, so the full history is resent every call).
2. The API is called with the current `messages` and the two tool
   schemas. The model either returns a final text answer, or asks to
   call one or more tools (`stop_reason == "tool_use"`).
3. If a tool call is requested, the script executes the corresponding
   Python function locally, packages the result as a `tool_result`
   block, and appends it to `messages`.
4. The API is called again with the tool result included, and the loop
   repeats until the model returns a final text-only answer.

## Example interactions

```
You: What is 847 * 392?
  [tool call: calculator({'expression': '847 * 392'})]
  [tool result: 332024]
Assistant: 847 × 392 = 332,024

You: What's today's date?
  [tool call: get_datetime({'format': 'date'})]
  [tool result: Saturday, 20 June 2026]
Assistant: Today is Saturday, 20 June 2026.

You: What's the capital of France?
Assistant: The capital of France is Paris.
```

Note how the last example does **not** trigger a tool call — the model
only reaches for a tool when it genuinely needs one.
