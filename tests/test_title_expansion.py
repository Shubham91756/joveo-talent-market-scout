import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent.title_expansion as title_expansion
import utils.llm as llm_config
from agent.title_expansion import TITLE_EXPANSION_WARNING, expand_job_titles
from schemas import TitleExpansion
from utils.llm import LLMConfigurationError


class FakeStructuredRunnable:
    def __init__(self, response=None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        if self.error is not None:
            raise self.error
        return self.response


class FakeChatModel:
    def __init__(self, runnable):
        self.runnable = runnable
        self.schema = None

    def with_structured_output(self, schema):
        self.schema = schema
        return self.runnable


def install_fake_model(monkeypatch, response=None, error=None):
    runnable = FakeStructuredRunnable(response=response, error=error)
    model = FakeChatModel(runnable)
    monkeypatch.setattr(title_expansion, "get_chat_model", lambda: model)
    return model, runnable


def test_title_expansion_schema_accepts_structured_suggestions():
    result = TitleExpansion(
        suggested_titles=["Software Developer", "Software Programmer"]
    )

    assert result.suggested_titles == ["Software Developer", "Software Programmer"]


@pytest.mark.parametrize(
    "suggested_titles",
    [
        [" "],
        ["Data Analyst", " data analyst "],
        ["Role 1", "Role 2", "Role 3", "Role 4", "Role 5", "Role 6"],
    ],
)
def test_title_expansion_schema_rejects_invalid_suggestions(suggested_titles):
    with pytest.raises(ValidationError):
        TitleExpansion(suggested_titles=suggested_titles)


def test_valid_structured_output_is_used_and_prompt_restricts_scope(monkeypatch):
    model, runnable = install_fake_model(
        monkeypatch,
        {"suggested_titles": ["Software Developer", "Application Developer"]},
    )

    titles, warning = expand_job_titles("Software Engineer")

    assert model.schema is TitleExpansion
    assert titles == [
        "Software Engineer",
        "Software Developer",
        "Application Developer",
    ]
    assert warning is None
    system_prompt = runnable.messages[0].content.casefold()
    assert "no unrelated roles" in system_prompt
    assert "no seniority changes" in system_prompt
    assert "no broad adjacent job families" in system_prompt


def test_original_role_is_preserved_and_case_insensitive_duplicates_removed(
    monkeypatch,
):
    install_fake_model(
        monkeypatch,
        {"suggested_titles": ["software engineer", "Software Developer"]},
    )

    titles, warning = expand_job_titles("Software Engineer")

    assert titles == ["Software Engineer", "Software Developer"]
    assert warning is None


def test_duplicate_suggestions_fall_back_to_original(monkeypatch):
    install_fake_model(
        monkeypatch,
        {"suggested_titles": ["Nurse", " nurse "]},
    )

    titles, warning = expand_job_titles("Data Analyst")

    assert titles == ["Data Analyst"]
    assert warning == TITLE_EXPANSION_WARNING


def test_missing_api_key_falls_back_to_original_role(monkeypatch):
    monkeypatch.setattr(llm_config, "load_dotenv", lambda: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        title_expansion,
        "get_chat_model",
        llm_config.get_chat_model,
    )

    titles, warning = expand_job_titles("Data Analyst")

    assert titles == ["Data Analyst"]
    assert warning == TITLE_EXPANSION_WARNING


def test_provider_failure_falls_back_without_exposing_provider_error(monkeypatch):
    install_fake_model(
        monkeypatch,
        error=RuntimeError("OPENAI_API_KEY=private-provider-detail"),
    )

    titles, warning = expand_job_titles("Data Analyst")

    assert titles == ["Data Analyst"]
    assert warning == TITLE_EXPANSION_WARNING
    assert "private-provider-detail" not in warning


def test_missing_api_key_raises_a_sanitized_configuration_error(monkeypatch):
    monkeypatch.setattr(llm_config, "load_dotenv", lambda: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        llm_config.get_chat_model()


def test_llm_configuration_uses_environment_model_and_key_without_calling_api(
    monkeypatch,
):
    captured = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm_config, "load_dotenv", lambda: False)
    monkeypatch.setattr(llm_config, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    llm_config.get_chat_model()

    assert captured == {"model": "test-model", "api_key": "dummy-test-key"}


def test_llm_configuration_uses_default_model(monkeypatch):
    captured = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm_config, "load_dotenv", lambda: False)
    monkeypatch.setattr(llm_config, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-test-key")
    monkeypatch.delenv("LLM_MODEL", raising=False)

    llm_config.get_chat_model()

    assert captured["model"] == llm_config.DEFAULT_LLM_MODEL
