"""Tests that scripts/global_mmlu_pilot.py can be imported without credentials."""
import importlib
import sys

import pytest


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    sys.modules.pop("global_mmlu_pilot", None)
    module = importlib.import_module("global_mmlu_pilot")
    yield module
    sys.modules.pop("global_mmlu_pilot", None)


def test_import_without_key_does_not_raise(pilot):
    assert callable(pilot.construct_prompt)
    assert pilot.PREFIXES.endswith(".csv")


def test_api_call_without_key_raises(pilot):
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        pilot.get_response("hello")


def test_client_is_created_once_with_the_key(pilot, monkeypatch):
    made = []

    class FakeClient:
        def __init__(self, api_key=None, base_url=None):
            made.append((api_key, base_url))

    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setattr(pilot, "OpenAI", FakeClient)
    assert pilot.get_client() is pilot.get_client()
    assert made == [("k", "https://api.deepseek.com")]
