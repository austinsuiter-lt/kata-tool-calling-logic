"""TDD tests for the LangChain tool-calling math agent.

Run with:  cd kata-tool-calling && pytest tests/ -v

Level 1 — math agent in isolation (tool descriptions only).
Level 2 — parser agent in isolation (parse tool descriptions).
Level 3 — full pipeline via run() (participants implement the orchestration).
"""

import pytest

from agent import AgentResponse, ParseResult, build_math_agent, build_parser, run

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
# 1. Direct arithmetic — math agent only
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_add(llm, math_tools):
    solve = build_math_agent(llm=llm, tools=math_tools)
    tool_name, result = await solve("What is 5 + 3?")

    assert tool_name == "add"
    assert "8" in result


@pytest.mark.asyncio
async def test_subtract(llm, math_tools):
    solve = build_math_agent(llm=llm, tools=math_tools)
    tool_name, result = await solve("What is 100 - 37?")

    assert tool_name == "subtract"
    assert "63" in result


@pytest.mark.asyncio
async def test_multiply(llm, math_tools):
    solve = build_math_agent(llm=llm, tools=math_tools)
    tool_name, result = await solve("What is 15 * 23?")

    assert tool_name == "multiply"
    assert "345" in result


@pytest.mark.asyncio
async def test_divide(llm, math_tools):
    solve = build_math_agent(llm=llm, tools=math_tools)
    tool_name, result = await solve("What is 144 / 12?")

    assert tool_name == "divide"
    assert "12" in result


# ---------------------------------------------------------------------------
# 2. Parsing — parser agent only
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_parse_code_extracts_digits(llm, parse_tools):
    """Digit numbers in prose: parse_numbers_code extracts them."""
    parse = build_parser(llm=llm, tools=parse_tools)
    tool_name, numbers = await parse("I have the values 18 and 24.")

    assert tool_name == "parse_numbers_code"
    assert numbers is not None
    assert numbers.first_number == 18
    assert numbers.second_number == 24


@pytest.mark.asyncio
async def test_parse_llm_extracts_words(llm, parse_tools):
    """Word-form numbers: parse_numbers_llm extracts them."""
    parse = build_parser(llm=llm, tools=parse_tools)
    tool_name, numbers = await parse("twelve and eight")

    assert tool_name == "parse_numbers_llm"
    assert numbers is not None
    assert numbers.first_number == 12
    assert numbers.second_number == 8


# ---------------------------------------------------------------------------
# 3. Full pipeline — run() ties both agents together
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_pipeline_parse_code_then_add(llm, all_tools):
    """Digits in prose: parse_numbers_code runs before add via run()."""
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
async def test_pipeline_parse_llm_then_subtract(llm, all_tools):
    """Word-form numbers: parse_numbers_llm runs before subtract via run()."""
    response: AgentResponse = await run(
        "Subtract five from twenty.", llm, all_tools
    )

    assert "parse_numbers_llm" in response.tools_called
    assert "subtract" in response.tools_called
    assert "15" in response.answer

    parse_idx = _index_of_first(response.tools_called, {"parse_numbers_llm"})
    math_idx = _index_of_first(response.tools_called, MATH_TOOL_NAMES)
    assert parse_idx < math_idx, "parse_numbers_llm must be called before the math tool"
