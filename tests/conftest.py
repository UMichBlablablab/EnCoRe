# conftest.py
#
# scripts/lid.py and scripts/prompt_global_mmlu.py import vllm, transformers, datasets
# and (transitively, via global_mmlu_pilot.py) openai at module level. Importing the
# real vllm package takes ~80s and, on a machine with no GPU (e.g. this login node),
# instantiating vllm.LLM(...) would try to actually load model weights onto a CUDA
# device that doesn't exist. None of that is needed to test load_model()'s pure
# argument-forwarding logic or lid.py's argparse wiring, so we replace those four
# modules with lightweight stubs before the first import -- this is the same
# "isolate the pure logic from the heavy dependency" strategy the R tests use for
# lme4/notebooks/pooled-lmer.R (see tests/test-pooled-lmer-helpers.R's header).
#
# torch is NOT stubbed: transformers/datasets import-time checks for torch.__spec__
# fail if it's missing, and stubbing it is unnecessary since load_model's own
# torch.cuda.* calls are monkeypatched per-test instead (see the load_model_env
# fixture below).
import importlib.machinery
import os
import sys
import types

import pandas as pd
import pytest


class _FakeDataset:
    """Stand-in for a datasets.Dataset returned by the stubbed load_dataset().
    Supports the two things annotate_accuracy.py's module-level dataset loads
    do with their result (subscript by split, then .to_pandas()) without
    hitting the network. Individual tests that need real rows monkeypatch the
    load_dataset name in the module under test instead of relying on this."""

    def __getitem__(self, split):
        return self

    def to_pandas(self):
        return pd.DataFrame()

# Resolve relative to this file, not the current working directory: run-tests.sh
# cd's into tests/ before invoking pytest, so a bare "scripts" would be wrong there.
SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)


def _stub_module(name, **attrs):
    module = types.ModuleType(name)
    # datasets does `importlib.util.find_spec` on its own dependencies at import
    # time; a stub module needs a real (loader=None) ModuleSpec or that raises.
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


class RecordingLLM:
    """Stand-in for vllm.LLM that records its constructor kwargs instead of
    loading a model. `instances` collects every call so a test can inspect the
    kwargs a given load_model() call actually passed."""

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
            # annotate_accuracy.py:22 calls load_dataset(...).to_pandas() at
            # *import* time (loading the S1K dataset into a module-level
            # constant), so this can't unconditionally raise the way it used
            # to -- that broke importing compute_metrics.py/annotate_accuracy.py
            # under pytest entirely. Tests that need real rows back from a
            # load_dataset() call (e.g. compute_metrics.main()'s per-run
            # metadata load) monkeypatch the load_dataset name in the module
            # under test instead of relying on this stub.
            load_dataset=lambda *a, **kw: _FakeDataset(),
            load_from_disk=lambda *a, **kw: (_ for _ in ()).throw(
                NotImplementedError("datasets is stubbed in tests")
            ),
            Dataset=type("Dataset", (), {"from_list": staticmethod(lambda x: x)}),
        )
    if "openai" not in sys.modules:
        # global_mmlu_pilot.py:47 does `OpenAI(api_key=..., base_url=...)` at
        # import time, so the stub's OpenAI must accept arbitrary args.
        _stub_module("openai", OpenAI=lambda *a, **kw: None)
    if "bert_score" not in sys.modules:
        # annotate_accuracy.py imports `from bert_score import score` at module
        # level; the real package transitively imports transformers.AutoModel /
        # BertConfig / etc., which the lightweight transformers stub above
        # doesn't provide.
        _stub_module("bert_score", score=lambda *a, **kw: None)
    if "evaluate" not in sys.modules:
        # annotate_accuracy.py imports `evaluate` at module level; the real
        # package transitively imports datasets.DownloadConfig, which the
        # datasets stub above doesn't provide.
        _stub_module("evaluate", load=lambda *a, **kw: None)


@pytest.fixture
def recording_llm(monkeypatch):
    """Patches prompt_global_mmlu.LLM with a fresh RecordingLLM and returns the
    class so a test can read `.instances[-1].kwargs` after calling load_model()."""
    import prompt_global_mmlu

    RecordingLLM.instances = []
    monkeypatch.setattr(prompt_global_mmlu, "LLM", RecordingLLM)
    return RecordingLLM


@pytest.fixture
def load_model_env(monkeypatch):
    """Sets up the environment load_model() needs on a machine with no GPU:
    CUDA_VISIBLE_DEVICES (load_model raises KeyError without it) and stubbed
    torch.cuda.* device-name lookups (real ones raise on a GPU-less host)."""
    import prompt_global_mmlu

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(prompt_global_mmlu.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(prompt_global_mmlu.torch.cuda, "get_device_name", lambda _: "stub-gpu")
