# test_improve_mt_a6000_launchers.py
#
# Tests for the 4x A6000 variants of the Gemma Swahili Apertus-70B MT-refinement
# launchers (shell/data-generation/global-mmlu/sw/improve_sw_mt_{cot,answer}_gemma_a6000.sh).
#
# Why they exist: the A100 launchers request the cluster's single 4x A100 node.
# Apertus-70B-Instruct-2509 in bf16 takes 32.89 GiB/GPU of weights at TP=4 (measured in
# slurm-out/ across 38 A100 runs), so it fits a 47.4 GiB A6000 once the KV cache is
# shrunk with --gpu_memory_utilization/--max_model_len. Same weights, same TP degree, so
# the generated data must not change: these tests pin that the A6000 launchers differ
# from the A100 ones ONLY in resources, memory flags and the per-task vLLM port.
#
# Like tests/test_lid_array_ports.py, these parse the script text rather than running
# it under bash + Slurm.
import os
import re
import shlex

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
SW_DIR = os.path.join(REPO_ROOT, "shell", "data-generation", "global-mmlu", "sw")

COT_A100 = os.path.join(SW_DIR, "improve_sw_mt_cot_gemma.sh")
COT_A6000 = os.path.join(SW_DIR, "improve_sw_mt_cot_gemma_a6000.sh")
ANS_A100 = os.path.join(SW_DIR, "improve_sw_mt_answer_gemma.sh")
ANS_A6000 = os.path.join(SW_DIR, "improve_sw_mt_answer_gemma_a6000.sh")
LID_A6000 = os.path.join(SW_DIR, "sw-lid-gemma-a6000.sh")

ALL_SCRIPTS = [COT_A100, COT_A6000, ANS_A100, ANS_A6000]
A6000_SCRIPTS = [COT_A6000, ANS_A6000]
MEMORY_FLAGS = {"--gpu_memory_utilization", "--max_model_len"}

VLLM_PORT_RE = re.compile(r"^export\s+VLLM_PORT=(\S.*?)\s*$", re.MULTILINE)
ARRAY_RE = re.compile(r"^#SBATCH\s+--array=(\d+)-(\d+)(?:%(\d+))?", re.MULTILINE)


def _read(path):
    with open(path) as f:
        return f.read()


def _lid_args(path):
    """The token list of the script's `python scripts/lid.py ...` command (joining
    backslash continuations), starting at the first argument after lid.py."""
    text = _read(path).replace("\\\n", " ")
    line = next(l for l in text.splitlines() if l.lstrip().startswith("python scripts/lid.py"))
    tokens = shlex.split(line)
    return tokens[tokens.index("scripts/lid.py") + 1:]


def _without_memory_flags(tokens):
    out, skip = [], False
    for tok in tokens:
        if skip:
            skip = False
        elif tok in MEMORY_FLAGS:
            skip = True
        else:
            out.append(tok)
    return out


def _flag_value(tokens, flag):
    return tokens[tokens.index(flag) + 1]


def _ports(path):
    """Every vLLM port the script can export, evaluated for each array task."""
    text = _read(path)
    match = VLLM_PORT_RE.search(text)
    assert match, f"expected an `export VLLM_PORT=...` line in {os.path.basename(path)}"
    expr = match.group(1)
    arith = re.fullmatch(r"\$\(\((.*)\)\)", expr)
    array = ARRAY_RE.search(text)
    tasks = range(int(array.group(1)), int(array.group(2)) + 1) if array else [None]
    ports = []
    for task in tasks:
        if arith:
            ports.append(eval(arith.group(1).replace("SLURM_ARRAY_TASK_ID", str(task)),
                              {"__builtins__": {}}))
        else:
            ports.append(int(expr))
    return ports


def test_a6000_launchers_request_a6000_gres():
    for path in A6000_SCRIPTS:
        text = _read(path)
        assert "#SBATCH --gres=gpu:A6000:4" in text, path
        assert "A100" not in re.sub(r"#.*", "", text), path  # no live A100 reference


def test_a6000_launchers_pass_memory_flags():
    for path in A6000_SCRIPTS:
        args = _lid_args(path)
        assert _flag_value(args, "--gpu_memory_utilization") == "0.95", path
        assert _flag_value(args, "--max_model_len") == "8192", path


def test_a6000_launchers_differ_from_a100_only_in_memory_flags():
    for a6000, a100 in [(COT_A6000, COT_A100), (ANS_A6000, ANS_A100)]:
        assert _without_memory_flags(_lid_args(a6000)) == _lid_args(a100), a6000


def test_a100_launchers_are_untouched():
    for path in (COT_A100, ANS_A100):
        text = _read(path)
        assert "#SBATCH --gres=gpu:A100:4" in text
        assert "A6000" not in text
        assert "VLLM_PORT" not in text
        assert MEMORY_FLAGS.isdisjoint(_lid_args(path))


def test_improve_mt_rr_is_never_sharded():
    # improve_mt_rr sharding is unsafe: every shard writes the same
    # improved-mt-rr-outputs.jsonl and save_improved_translations (scripts/lid.py)
    # pairs shard-local outputs with the unsharded data.
    for path in ALL_SCRIPTS:
        args = _lid_args(path)
        assert "--num_shards" not in args and "--shard_index" not in args, path
        assert _flag_value(args, "--task") == "improve_mt_rr", path
        assert _flag_value(args, "--src_field") == "translation", path


def test_vllm_port_set_before_lid_invoked():
    for path in A6000_SCRIPTS:
        text = _read(path)
        assert text.index("export VLLM_PORT=") < text.index("python scripts/lid.py"), path


def test_cot_array_ports_are_distinct_and_spaced():
    ports = _ports(COT_A6000)
    assert len(ports) == 20
    assert len(set(ports)) == len(ports)
    for a, b in zip(sorted(ports), sorted(ports)[1:]):
        assert b - a >= 4  # TP=4 opens several consecutive ports per instance
    assert all(1024 <= p <= 65535 for p in ports)


def test_port_ranges_do_not_collide_across_jobs():
    # A CoT array task, the answer job and a LID shard can all land on node-b at once.
    stride = 10
    owners = {
        "cot": _ports(COT_A6000),
        "answer": _ports(ANS_A6000),
        "lid": _ports(LID_A6000),
    }
    claimed = {}
    for name, ports in owners.items():
        for p in ports:
            for q in range(p, p + stride):
                assert q not in claimed, f"{name} port {p} overlaps {claimed[q]}"
                claimed[q] = name


def test_cot_array_covers_every_part_and_runs_one_at_a_time():
    for path in (COT_A100, COT_A6000):
        text = _read(path)
        parts = re.search(r"^PARTS=\((.*?)\)", text.replace("\\\n", " "), re.MULTILINE | re.DOTALL)
        assert parts, path
        n_parts = len(parts.group(1).split())
        lo, hi, concurrency = ARRAY_RE.search(text).groups()
        assert (int(lo), int(hi) + 1) == (0, n_parts), path
    # node-a (the idle 4x A6000 node) has 4 GPUs, so more than one task at a time cannot run there
    assert ARRAY_RE.search(_read(COT_A6000)).group(3) == "1"


def test_a6000_launchers_do_not_overwrite_existing_output():
    # CLAUDE.md: never overwrite existing data.
    for path in A6000_SCRIPTS:
        assert "improved-mt-rr-outputs.jsonl" in _read(path)
        assert re.search(r"\[\s+-e\s+\"\$OUT.*improved-mt-rr-outputs\.jsonl\"\s+\]", _read(path)), path
