# test_lid_cli.py
#
# Tests for scripts/lid.py's argparse wiring of the vLLM memory-tuning flags
# (--gpu_memory_utilization / --max_model_len / --enforce_eager /
# --tensor_parallel_size / --disable_custom_all_reduce) and the shard-splitting
# flags (--num_shards / --shard_index). See tests/conftest.py for why heavy
# deps are stubbed.
import pytest


REQUIRED_ARGS = [
    "in.jsonl",
    "--model", "m",
    "--output_dir", "o",
    "--temperature", "0.7",
    "--top_p", "0.8",
    "--task", "lid",
]


def test_new_lid_flags_default_to_none(load_model_env):
    import lid

    args = lid.build_parser().parse_args(REQUIRED_ARGS)

    assert args.gpu_memory_utilization is None
    assert args.max_model_len is None
    assert args.enforce_eager is None
    assert args.tensor_parallel_size is None
    assert args.disable_custom_all_reduce is None


def test_new_lid_flags_parse(load_model_env):
    import lid

    args = lid.build_parser().parse_args(REQUIRED_ARGS + [
        "--gpu_memory_utilization", "0.95",
        "--max_model_len", "8192",
        "--enforce_eager",
        "--tensor_parallel_size", "4",
        "--disable_custom_all_reduce",
    ])

    assert args.gpu_memory_utilization == 0.95
    assert args.max_model_len == 8192
    assert args.enforce_eager is True
    assert args.tensor_parallel_size == 4
    assert args.disable_custom_all_reduce is True


def test_lid_task_only_ever_lids_the_thinking_field_not_the_answer():
    # Regression pin: the "lid" task (scripts/recode_csw_rows.py's ground-truth
    # source for intra_reasoning_csw) must only ever LID the <think> section, never
    # the prompt or the answer -- see recode_csw_rows.py's module docstring for why
    # this matters (boundary_fields() assumes instance-level LID never sees the
    # answer text). Source-inspection test rather than exercising main() itself,
    # which needs a real dataset + vLLM model.
    import inspect
    import lid

    source = inspect.getsource(lid.main)
    task_lid_block = source.split('if task == "lid":', 1)[1].split("elif task ==", 1)[0]

    assert 'fn_kwargs={"field": "thinking"}' in task_lid_block
    assert '"answer"' not in task_lid_block
