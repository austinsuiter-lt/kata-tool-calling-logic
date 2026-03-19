# LangChain Tool Call Kata — Math Agent

A TDD exercise for learning how LLMs choose and sequence tool calls. You write **zero Python logic**. Your only job: write the description strings that guide the LLM.

## What You'll Learn

1. How tool descriptions drive which tool an LLM calls
2. How to differentiate similar tools through precise descriptions
3. How the LLM sequences multi-step tool calls (parse, then compute)
4. How to write an inner LLM prompt for a tool that uses an LLM internally

## Prerequisites

- Python 3.11+
- An Azure OpenAI deployment (or adapt `conftest.py` for another LangChain chat model)

## Setup

```bash
cd kata-tool-calling-logic
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in your Azure OpenAI credentials
```

## Run the Tests

```bash
pytest tests/ -v
```

All 8 tests will fail. Your goal is to make them all green.

## Project Structure

```
kata-tool-calling/
├── src/
│   ├── agent.py           # DO NOT MODIFY — two-agent pipeline (parser → math)
│   └── tools.py           # EDIT THIS — replace TODO descriptions with real ones
├── tests/
│   └── test_agent.py      # DO NOT MODIFY — 8 tests that define expected behavior
├── conftest.py            # DO NOT MODIFY — pytest fixtures
├── .solution/             # Reference — peek if stuck
│   ├── agent.py
│   └── tools.py
├── .env.example
├── requirements.txt
└── README.md
```

## Rules

- Only edit the `TODO` strings in `src/tools.py`. Nothing else.
- Do not modify `src/agent.py`, `tests/`, or `conftest.py`.
- Read the test names and assertions to understand what behavior is expected.

## What You're Editing

Open `src/tools.py`. Every tool has a description that currently says:

```
TODO: Describe when the LLM should call this tool.
```

The `parse_numbers_llm` tool also has an inner LLM prompt that says:

```
TODO: Write a prompt that converts word-form numbers to digits.
```

Replace each TODO with a real description. That's it.

## The Three Levels

### Level 1: Arithmetic (4 tests)

Tests: `test_add`, `test_subtract`, `test_multiply`, `test_divide`

Write descriptions for the four math tools so the LLM calls the right one for queries like "What is 5 + 3?" or "What is 144 / 12?"

Think about: What information does the LLM need to distinguish `add` from `subtract`?

### Level 2: Code-Based Parsing (2 tests)

Tests: `test_parse_code_then_add`, `test_parse_code_then_multiply`

Write a description for `parse_numbers_code` so the LLM calls it **before** the math tool when numbers are embedded in prose like "I have the values 18 and 24. Please add them."

Think about: How do you tell the LLM this tool extracts digit-form numbers from text, and that it should be called before doing math?

### Level 3: LLM-Based Parsing (2 tests)

Tests: `test_parse_llm_then_multiply`, `test_parse_llm_then_subtract`

Write a description for `parse_numbers_llm` AND its inner LLM prompt so it handles word-form numbers like "twelve times eight" or "subtract five from twenty."

Think about:
- How do you differentiate this from `parse_numbers_code`? (words vs digits)
- What prompt makes the inner LLM reliably return a list of numbers?

## How It Works (background)

The agent in `src/agent.py` uses **two separate agents** in a pipeline, mirroring the mini-router's classify → dispatch architecture:

1. **Parser Agent** — Only sees the parse tools (`parse_numbers_code`, `parse_numbers_llm`). It decides whether numbers need extracting and calls the right parser. The raw tool output is then structured into a `ParseResult(first_number, second_number)` via `with_structured_output`. For straightforward queries like "What is 5 + 3?" it does nothing.
2. **Math Agent** — Only sees the math tools (`add`, `subtract`, `multiply`, `divide`). It receives the original query plus the structured `first_number` / `second_number` from step 1 (if any) and calls the right operation. The tool's return value IS the final answer — no extra LLM call needed.

Tool call ordering is controlled by **architecture**, not by prompting. The parser always runs first because the code calls it first. Each agent only sees its own tools, so it can't make the wrong kind of call.

The tests check three things:
- The correct tool was called (via `tools_called`)
- Tools were called in the right order (parse before math)
- The final answer contains the expected number

## Hints

<details>
<summary>Hint 1: The math tools are the easiest</summary>

The LLM already knows what "add" and "multiply" mean. A clear, concise description of the operation and its arguments is enough.

</details>

<details>
<summary>Hint 2: parse_numbers_code needs to say WHEN to use it</summary>

Don't just describe what it does — describe the scenario that triggers it. The LLM needs to know "call me when numbers appear as digits in a sentence, before doing any math."

</details>

<details>
<summary>Hint 3: Differentiating the two parsers</summary>

`parse_numbers_code` handles "10, 20" (digits). `parse_numbers_llm` handles "twelve", "forty-two" (words). Make the descriptions mutually exclusive so the LLM picks the right one.

</details>

<details>
<summary>Hint 4: The inner LLM prompt for parse_numbers_llm</summary>

The inner LLM call receives raw text like "twelve times eight." It needs to return something the outer agent can use — a list of numbers like `[12, 8]`. Be explicit about the output format.

</details>

<details>
<summary>Hint 5: Stuck?</summary>

A working reference is in `.solution/tools.py`. Compare the descriptions against yours.

</details>
