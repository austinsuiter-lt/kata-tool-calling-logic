# LangChain Tool Call Kata — Math Agent

A TDD exercise for learning how LLMs choose and sequence tool calls. You'll write tool descriptions that guide the LLM **and** wire together a two-agent pipeline.

## What You'll Learn

1. How tool descriptions drive which tool an LLM calls
2. How to differentiate similar tools through precise descriptions
3. How to write an inner LLM prompt for a tool that uses an LLM internally
4. How to orchestrate two agents in a pipeline (parser → math)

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
│   ├── agent.py           # EDIT THIS — implement run() to chain the two agents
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

- Edit the `TODO` strings in `src/tools.py`.
- Implement the `run()` function in `src/agent.py`.
- Do not modify `build_parser`, `build_math_agent`, `tests/`, or `conftest.py`.
- Read the test names and assertions to understand what behavior is expected.

## What You're Editing

### `src/tools.py` — Tool descriptions

Every tool has a description that currently says:

```
TODO: Describe when the LLM should call this tool.
```

The `parse_numbers_llm` tool also has an inner LLM prompt that says:

```
TODO: Write a prompt that converts word-form numbers to digits.
```

Replace each TODO with a real description.

### `src/agent.py` — The `run()` function

The file provides two factory functions you can use:

- `build_parser(llm=..., tools=...)` — returns an async function `parse(query)` that returns `(tool_name, ParseResult | None)`
- `build_math_agent(llm=..., tools=...)` — returns an async function `solve(query, numbers)` that returns `(tool_name, result)`

The `run()` function has TODO steps guiding you to build and chain these agents, then return an `AgentResponse`.

## The Three Levels

### Level 1: Math Agent (4 tests)

Tests: `test_add`, `test_subtract`, `test_multiply`, `test_divide`

These tests call `build_math_agent` directly — no `run()` needed yet. Write descriptions for the four math tools so the LLM calls the right one for queries like "What is 5 + 3?" or "What is 144 / 12?"

Think about: What information does the LLM need to distinguish `add` from `subtract`?

### Level 2: Parser Agent (2 tests)

Tests: `test_parse_code_extracts_digits`, `test_parse_llm_extracts_words`

These tests call `build_parser` directly — still no `run()` needed. Write descriptions for the two parse tools so the LLM picks the right one:

- `parse_numbers_code` — for digit-form numbers in prose ("the values 18 and 24")
- `parse_numbers_llm` — for word-form numbers ("twelve and eight")

Think about:
- How do you make the descriptions mutually exclusive so the LLM picks the right parser?
- What prompt makes the inner LLM reliably return a list of numbers?

### Level 3: Full Pipeline (2 tests)

Tests: `test_pipeline_parse_code_then_add`, `test_pipeline_parse_llm_then_subtract`

Now you implement `run()` in `src/agent.py`. These tests call `run()` and assert:
- The correct parse tool was called **before** the math tool
- The final answer is correct

You need to use `build_parser` and `build_math_agent` to create the agents, call the parser first, pass its result to the math agent, and collect the tool names into an `AgentResponse`.

Think about: How do you pass the parser's output to the math agent? Look at the function signatures.

## How It Works (background)

The agent in `src/agent.py` uses **two separate agents** in a pipeline:

1. **Parser Agent** (`build_parser`) — Only sees the parse tools (`parse_numbers_code`, `parse_numbers_llm`). It decides whether numbers need extracting and calls the right parser. The raw tool output is then structured into a `ParseResult(first_number, second_number)` via `with_structured_output`. For straightforward queries like "What is 5 + 3?" it does nothing.
2. **Math Agent** (`build_math_agent`) — Only sees the math tools (`add`, `subtract`, `multiply`, `divide`). It receives the original query plus the structured `first_number` / `second_number` from step 1 (if any) and calls the right operation. The tool's return value IS the final answer.

Tool call ordering is controlled by **architecture**, not by prompting. The parser always runs first because the code calls it first. Each agent only sees its own tools, so it can't make the wrong kind of call.

## Hints

<details>
<summary>Hint 1: The math tools are the easiest</summary>

The LLM already knows what "add" and "multiply" mean. A clear, concise description of the operation and its arguments is enough.

</details>

<details>
<summary>Hint 2: parse_numbers_code needs to say WHEN to use it</summary>

Don't just describe what it does — describe the scenario that triggers it. The LLM needs to know "call me when numbers appear as digits in a sentence."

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
<summary>Hint 5: Implementing run()</summary>

Follow the TODO steps. The tool filtering is done for you. You need to:
1. Call `build_parser` and `build_math_agent` with the right tool lists
2. `await` the parser, then `await` the math agent with the parser's result
3. Collect tool names into a list and return an `AgentResponse`

Look at the return types of the factory functions to understand what you get back.

</details>

<details>
<summary>Hint 6: Stuck?</summary>

A working reference is in `.solution/agent.py` and `.solution/tools.py`. Compare against yours.

</details>
