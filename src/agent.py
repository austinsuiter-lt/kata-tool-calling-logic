from collections.abc import Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field


_PARSER_PROMPT = (
    "You are a number-extraction assistant. "
    "If the user's query contains numbers that need parsing, call the appropriate tool. "
    "If the numbers are already clear (e.g. '5 + 3'), do nothing."
)

_MATH_PROMPT = (
    "You are a math assistant. "
    "You will receive two numbers and a user query describing the operation. "
    "Call the tool that matches the requested operation."
)


class ParseResult(BaseModel):
    first_number: float = Field(description="The first number in the expression.")
    second_number: float = Field(description="The second number in the expression.")


class AgentResponse(BaseModel):
    answer: str
    tools_called: list[str]


def build_parser(
    *,
    llm: BaseChatModel,
    tools: list[BaseTool],
) -> Callable[[str], Awaitable[tuple[str | None, ParseResult | None]]]:
    """Build a parser agent that extracts two numbers from a query.

    Returns an async function: (query) -> (tool_name, ParseResult | None)
    """
    parser_llm = llm.bind_tools(tools)
    number_extractor = llm.with_structured_output(ParseResult)

    async def parse(query: str) -> tuple[str | None, ParseResult | None]:
        response: AIMessage = await parser_llm.ainvoke([
            SystemMessage(content=_PARSER_PROMPT),
            HumanMessage(content=query),
        ])

        if not response.tool_calls:
            return None, None

        tc = response.tool_calls[0]
        tool = next(t for t in tools if t.name == tc["name"])
        raw_numbers = str(tool.invoke(tc["args"]))

        result: ParseResult = await number_extractor.ainvoke([
            SystemMessage(content="Extract exactly two numbers from the input. Return them as first_number and second_number."),
            HumanMessage(content=raw_numbers),
        ])
        return tc["name"], result

    return parse


def build_math_agent(
    *,
    llm: BaseChatModel,
    tools: list[BaseTool],
) -> Callable[[str, ParseResult | None], Awaitable[tuple[str | None, str]]]:
    """Build a math agent that performs arithmetic.

    Returns an async function: (query, numbers) -> (tool_name, result)
    """
    math_llm = llm.bind_tools(tools)

    async def solve(query: str, numbers: ParseResult | None = None) -> tuple[str | None, str]:
        content = query
        if numbers:
            content = (
                f"{query}\n\n"
                f"first_number: {numbers.first_number}\n"
                f"second_number: {numbers.second_number}"
            )

        response: AIMessage = await math_llm.ainvoke([
            SystemMessage(content=_MATH_PROMPT),
            HumanMessage(content=content),
        ])

        if not response.tool_calls:
            return None, response.content

        tc = response.tool_calls[0]
        tool = next(t for t in tools if t.name == tc["name"])
        return tc["name"], str(tool.invoke(tc["args"]))

    return solve


async def run(
    query: str,
    llm: BaseChatModel,
    tools: list[BaseTool],
) -> AgentResponse:
    parse_tools = [t for t in tools if t.name.startswith("parse")]
    math_tools = [t for t in tools if not t.name.startswith("parse")]

    parse = build_parser(llm=llm, tools=parse_tools)
    solve = build_math_agent(llm=llm, tools=math_tools)

    tools_called: list[str] = []

    # ── Parse ─────────────────────────────────────────────────
    parse_tool, numbers = await parse(query)
    if parse_tool:
        tools_called.append(parse_tool)

    # ── Solve ─────────────────────────────────────────────────
    math_tool, result = await solve(query, numbers)
    if math_tool:
        tools_called.append(math_tool)

    return AgentResponse(answer=result, tools_called=tools_called)
