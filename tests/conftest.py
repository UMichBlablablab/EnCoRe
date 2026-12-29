# scripts/lid.py and scripts/prompt_global_mmlu.py import vllm, transformers, datasets and
# (transitively, via global_mmlu_pilot.py) openai at module level.
import importlib.machinery
import os
import sys
import types

import pandas as pd
import pytest


class _FakeDataset:
    """Stand-in for a datasets.Dataset returned by the stubbed load_dataset()."""

    def __getitem__(self, split):
        return self

    def to_pandas(self):
        return pd.DataFrame()

SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)


def _stub_module(name, **attrs):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


class RecordingLLM:
    """Stand-in for vllm.LLM that records its constructor kwargs instead of loading a model."""

    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        RecordingLLM.instances.append(self)


def pytest_configure(config):
    if "vllm" not in sys.modules:
        _stub_module("vllm", LLM=RecordingLLM, SamplingParams=lambda *a, **kw: None)
    if "transformers" not in sys.modules:
        _stub_module(
            "transformers",
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **kw: None),
        )
    if "datasets" not in sys.modules:
        _stub_module(
            "datasets",
            load_dataset=lambda *a, **kw: _FakeDataset(),
            load_from_disk=lambda *a, **kw: (_ for _ in ()).throw(
                NotImplementedError("datasets is stubbed in tests")
            ),
            Dataset=type("Dataset", (), {"from_list": staticmethod(lambda x: x)}),
        )
    if "openai" not in sys.modules:
        _stub_module("openai", OpenAI=lambda *a, **kw: None)
    if "bert_score" not in sys.modules:
        _stub_module("bert_score", score=lambda *a, **kw: None)
    if "evaluate" not in sys.modules:
        _stub_module("evaluate", load=lambda *a, **kw: None)


@pytest.fixture
def recording_llm(monkeypatch):
    """Patches prompt_global_mmlu.LLM with a fresh RecordingLLM and returns the class so a test
    can read `.instances[-1].kwargs` after calling load_model()."""
    import prompt_global_mmlu

    RecordingLLM.instances = []
    monkeypatch.setattr(prompt_global_mmlu, "LLM", RecordingLLM)
    return RecordingLLM


@pytest.fixture
def load_model_env(monkeypatch):
    """Sets up the environment load_model() needs on a machine with no GPU:
    CUDA_VISIBLE_DEVICES (load_model raises KeyError without it) and stubbed torch.cuda.*
    device-name lookups (real ones raise on a GPU-less host)."""
    import prompt_global_mmlu

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(prompt_global_mmlu.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(prompt_global_mmlu.torch.cuda, "get_device_name", lambda _: "stub-gpu")
