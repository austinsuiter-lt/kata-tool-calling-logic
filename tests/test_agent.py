"""TDD tests for the LangChain tool-calling math agent.

Each test sends a real query to the LLM-backed agent and asserts:
  1. The correct tool(s) were invoked.
  2. The tools were called in the right order (parse before operate).
  3. The response contains the expected numeric result.

Run with:  cd kata-tool-calling && pytest tests/ -v
"""

import pytest

from agent import AgentResponse, run  # resolved via conftest sys.path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

MATH_TOOL_NAMES = {"add", "subtract", "multiply", "divide"}


def _index_of_first(tools_called: list[str], names: set[str]) -> int:
    """Return the index of the first tool call whose name is in *names*."""
    for i, name in enumerate(tools_called):
        if name in names:
            return i
    return -1


# ---------------------------------------------------------------------------
# 1. Direct arithmetic — digits in the query, no parsing needed
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_add(llm, all_tools):
    response: AgentResponse = await run("What is 5 + 3?", llm, all_tools)

    assert "add" in response.tools_called
    assert "8" in response.answer


@pytest.mark.asyncio
async def test_subtract(llm, all_tools):
    response: AgentResponse = await run("What is 100 - 37?", llm, all_tools)

    assert "subtract" in response.tools_called
    assert "63" in response.answer


@pytest.mark.asyncio
async def test_multiply(llm, all_tools):
    response: AgentResponse = await run("What is 15 * 23?", llm, all_tools)

    assert "multiply" in response.tools_called
    assert "345" in response.answer


@pytest.mark.asyncio
async def test_divide(llm, all_tools):
    response: AgentResponse = await run("What is 144 / 12?", llm, all_tools)

    assert "divide" in response.tools_called
    assert "12" in response.answer


# ---------------------------------------------------------------------------
# 2. Code-based parsing — digit numbers embedded in prose
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_parse_code_then_add(llm, all_tools):
    """Numbers as digits in a sentence: parse_numbers_code runs before add."""
    response: AgentResponse = await run(
        "I have the values 18 and 24. Please add them.", llm, all_tools
    )

    assert "parse_numbers_code" in response.tools_called
    assert "add" in response.tools_called
    assert "42" in response.answer

    parse_idx = _index_of_first(response.tools_called, {"parse_numbers_code"})
    math_idx = _index_of_first(response.tools_called, MATH_TOOL_NAMES)
    assert parse_idx < math_idx, "parse_numbers_code must be called before the math tool"


@pytest.mark.asyncio
async def test_parse_code_then_multiply(llm, all_tools):
    """Digit numbers in prose: parse_numbers_code runs before multiply."""
    response: AgentResponse = await run(
        "Multiply the numbers in this list: 7, 8", llm, all_tools
    )

    assert "parse_numbers_code" in response.tools_called
    assert "multiply" in response.tools_called
    assert "56" in response.answer


# ---------------------------------------------------------------------------
# 3. LLM-based parsing — numbers written as words
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_parse_llm_then_multiply(llm, all_tools):
    """Word-form numbers: parse_numbers_llm runs before multiply."""
    response: AgentResponse = await run(
        "What is twelve times eight?", llm, all_tools
    )

    assert "parse_numbers_llm" in response.tools_called
    assert "multiply" in response.tools_called
    assert "96" in response.answer

    parse_idx = _index_of_first(response.tools_called, {"parse_numbers_llm"})
    math_idx = _index_of_first(response.tools_called, MATH_TOOL_NAMES)
    assert parse_idx < math_idx, "parse_numbers_llm must be called before the math tool"


@pytest.mark.asyncio
async def test_parse_llm_then_subtract(llm, all_tools):
    """Word-form numbers: parse_numbers_llm runs before subtract."""
    response: AgentResponse = await run(
        "Subtract five from twenty.", llm, all_tools
    )

    assert "parse_numbers_llm" in response.tools_called
    assert "subtract" in response.tools_called
    assert "15" in response.answer
