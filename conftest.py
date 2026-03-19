import os
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from tools import add, subtract, multiply, divide, parse_numbers_code, create_parse_numbers_llm

load_dotenv()


@pytest.fixture(scope="session")
def llm():
    return AzureChatOpenAI(
        api_version=os.environ["AZURE_OPENAI_API_VERSION"],
        azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
    )


@pytest.fixture(scope="session")
def all_tools(llm):
    return [
        add, subtract, multiply, divide,
        parse_numbers_code, create_parse_numbers_llm(llm),
    ]
