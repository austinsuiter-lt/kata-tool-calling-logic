import re

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool


# ---------------------------------------------------------------------------
# Arithmetic tools — each takes exactly two numbers
# ---------------------------------------------------------------------------

@tool("add")
def add(a: float, b: float) -> str:
    """TODO: Describe when the LLM should call this tool."""
    return str(a + b)


@tool("subtract")
def subtract(a: float, b: float) -> str:
    """TODO: Describe when the LLM should call this tool."""
    return str(a - b)


@tool("multiply")
def multiply(a: float, b: float) -> str:
    """TODO: Describe when the LLM should call this tool."""
    return str(a * b)


@tool("divide")
def divide(a: float, b: float) -> str:
    """TODO: Describe when the LLM should call this tool."""
    if b == 0:
        return "Error: division by zero"
    return str(a / b)


# ---------------------------------------------------------------------------
# Parsing tools — extract numbers from natural-language text
# ---------------------------------------------------------------------------

@tool("parse_numbers_code")
def parse_numbers_code(text: str) -> str:
    """TODO: Describe when the LLM should call this tool."""
    numbers = [float(n) for n in re.findall(r"-?\d+\.?\d*", text)]
    return str(numbers)


def create_parse_numbers_llm(llm: BaseChatModel):
    """Factory that returns a tool which uses an LLM to parse written-out numbers."""

    @tool("parse_numbers_llm")
    def parse_numbers_llm(text: str) -> str:
        """TODO: Describe when the LLM should call this tool."""
        result = llm.invoke([
            {
                "role": "system",
                "content": "TODO: Write a prompt that converts word-form numbers to digits.",
            },
            {"role": "user", "content": text},
        ])
        return result.content

    return parse_numbers_llm
