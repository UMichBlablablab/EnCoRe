# test_load_model.py
#
# Tests for scripts/prompt_global_mmlu.py's load_model(), which builds the vLLM
# LLM(...) used for every generation script in this repo. See tests/conftest.py
# for why vllm/transformers/datasets/openai are stubbed.
#
# Run with: bash tests/run-tests.sh  (or: python -m pytest tests/ -q)
import pytest


def test_default_call_passes_exactly_the_original_kwargs(recording_llm, load_model_env):
    """Backward-compatibility guard: a call with no new keyword arguments must
    produce exactly the same LLM(...) kwargs as before this feature existed, so
    none of the 132 existing shell scripts that call load_model() are affected."""
    import prompt_global_mmlu

    prompt_global_mmlu.load_model("Qwen/Qwen3-Next-80B-A3B-Instruct")

    assert recording_llm.instances[-1].kwargs == {
        "model": "Qwen/Qwen3-Next-80B-A3B-Instruct",
        "download_dir": prompt_global_mmlu.CACHE_DIR,
        "tensor_parallel_size": 4,
    }


def test_mistral_default_call_still_passes_tokenizer_mode(recording_llm, load_model_env):
    """Backward-compatibility guard for the Mistral special case."""
    import prompt_global_mmlu

    prompt_global_mmlu.load_model("mistralai/Mistral-Small-3.1-24B-Instruct-2503")

    assert recording_llm.instances[-1].kwargs == {
        "model": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        "tokenizer_mode": "mistral",
        "download_dir": prompt_global_mmlu.CACHE_DIR,
        "tensor_parallel_size": 4,
    }


def test_gpu_memory_utilization_is_forwarded(recording_llm, load_model_env):
    import prompt_global_mmlu

    prompt_global_mmlu.load_model("Qwen/Qwen3-Next-80B-A3B-Instruct", gpu_memory_utilization=0.95)

    assert recording_llm.instances[-1].kwargs["gpu_memory_utilization"] == 0.95


def test_max_model_len_is_forwarded(recording_llm, load_model_env):
    import prompt_global_mmlu

    prompt_global_mmlu.load_model("Qwen/Qwen3-Next-80B-A3B-Instruct", max_model_len=8192)

    assert recording_llm.instances[-1].kwargs["max_model_len"] == 8192


def test_enforce_eager_is_forwarded(recording_llm, load_model_env):
    import prompt_global_mmlu

    prompt_global_mmlu.load_model("Qwen/Qwen3-Next-80B-A3B-Instruct", enforce_eager=True)

    assert recording_llm.instances[-1].kwargs["enforce_eager"] is True


def test_disable_custom_all_reduce_is_forwarded(recording_llm, load_model_env):
    """node-b has cross-socket (SYS-linked) A6000 pairs where vLLM's custom
    all-reduce hangs the first TP forward pass -- see job 60625's log, which
    stalls at 'No available shared memory broadcast block found in 60 seconds'
    forever after CUDA graph capture. Callers on those pairs need to be able
    to turn it off."""
    import prompt_global_mmlu

    prompt_global_mmlu.load_model("Qwen/Qwen3-Next-80B-A3B-Instruct", disable_custom_all_reduce=True)

    assert recording_llm.instances[-1].kwargs["disable_custom_all_reduce"] is True


def test_tensor_parallel_size_overrides_cuda_visible_devices(recording_llm, load_model_env, monkeypatch):
    import prompt_global_mmlu

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    prompt_global_mmlu.load_model("Qwen/Qwen3-Next-80B-A3B-Instruct", tensor_parallel_size=4)

    assert recording_llm.instances[-1].kwargs["tensor_parallel_size"] == 4


def test_none_omits_the_new_kwargs_entirely(recording_llm, load_model_env):
    """Explicit None (as argparse defaults produce for an unset flag) must mean
    'don't pass this to vLLM', not 'pass gpu_memory_utilization=None' etc."""
    import prompt_global_mmlu

    prompt_global_mmlu.load_model(
        "Qwen/Qwen3-Next-80B-A3B-Instruct",
        gpu_memory_utilization=None,
        max_model_len=None,
        enforce_eager=None,
        tensor_parallel_size=None,
        disable_custom_all_reduce=None,
    )

    assert set(recording_llm.instances[-1].kwargs) == {"model", "download_dir", "tensor_parallel_size"}


def test_new_kwargs_are_keyword_only(load_model_env):
    import inspect
    import prompt_global_mmlu

    params = inspect.signature(prompt_global_mmlu.load_model).parameters
    for name in ("gpu_memory_utilization", "max_model_len", "enforce_eager", "tensor_parallel_size",
                 "disable_custom_all_reduce"):
        assert params[name].kind == inspect.Parameter.KEYWORD_ONLY
