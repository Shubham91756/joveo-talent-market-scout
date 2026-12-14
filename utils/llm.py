"""Configuration for lazily created LangChain chat models."""

import os

from dotenv import load_dotenv
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

DEFAULT_LLM_MODEL = "gpt-4.1-mini"


class LLMConfigurationError(RuntimeError):
    """Raised when required LLM configuration is missing or invalid."""


def get_chat_model() -> ChatOpenAI:
    """Create a chat model from environment configuration without making a call."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key is None or not api_key.strip():
        raise LLMConfigurationError(
            "OPENAI_API_KEY is not configured. Set it in the environment."
        )

    model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_LLM_MODEL
    return ChatOpenAI(model=model, api_key=api_key.strip())


def get_job_search_bound_model() -> Runnable:
    """Return the lazily configured model with the validated search tool bound."""
    from tools.job_search_tool import search_jobs

    return get_chat_model().bind_tools([search_jobs])
