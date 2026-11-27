# test_lid_array_ports.py
#
# shell/data-generation/global-mmlu/sw/sw-lid-gemma-a6000.sh submits a Slurm array
# with %2 concurrency (two tasks running at once). node-b is the cluster's only 8x
# A6000 node, so both concurrent tasks always land there and, without a per-task
# vLLM port, collide on vLLM's default distributed-init port: the second instance's
# TP workers never finish the rendezvous and either time out after gloo's 30-minute
# limit or hang until the wall-clock kill. That took out 9 of 20 shards on the first
# run of this job (0, 1, 3, 4, 6, 8, 13, 16, 18 -- see slurm-out/slurm-59017.out and
# slurm-out/slurm-59018.out).
#
# These tests parse the script text rather than executing it under bash+Slurm, the
# same "isolate the pure logic" approach conftest.py uses for the heavy vllm/
# transformers/datasets imports in scripts/lid.py.
import os
import re

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
A6000_SCRIPT = os.path.join(
    REPO_ROOT, "shell", "data-generation", "global-mmlu", "sw", "sw-lid-gemma-a6000.sh"
)
A100_SCRIPT = os.path.join(
    REPO_ROOT, "shell", "data-generation", "global-mmlu", "sw", "sw-lid-gemma.sh"
)

VLLM_PORT_EXPORT_RE = re.compile(r"export\s+VLLM_PORT=\$\(\((.*?)\)\)")


def _read(path):
    with open(path) as f:
        return f.read()


def _port_expression():
    """Returns the arithmetic expression text inside the script's
    `export VLLM_PORT=$((...))` line, e.g. "20000 + SLURM_ARRAY_TASK_ID * 10"."""
    match = VLLM_PORT_EXPORT_RE.search(_read(A6000_SCRIPT))
    assert match, "expected an `export VLLM_PORT=$((...))` line in the a6000 script"
    return match.group(1)


def _port_for_shard(shard_index):
    """Evaluates the script's port expression for a given SLURM_ARRAY_TASK_ID,
    mirroring bash arithmetic (+, *, integers) with Python's own."""
    expr = _port_expression().replace("SLURM_ARRAY_TASK_ID", str(shard_index))
    return eval(expr, {"__builtins__": {}})


def test_a6000_script_exports_vllm_port():
    script = _read(A6000_SCRIPT)
    assert "export VLLM_PORT=" in script
    assert "SLURM_ARRAY_TASK_ID" in _port_expression()
    # must be set before lid.py is invoked, not after
    assert script.index("export VLLM_PORT=") < script.index("python scripts/lid.py")


def test_vllm_port_is_unique_per_shard():
    num_shards = 20  # matches NUM_SHARDS in the a6000 script
    ports = [_port_for_shard(i) for i in range(num_shards)]

    assert len(set(ports)) == num_shards, "every shard must get a distinct vLLM port"
    # tensor-parallel degree is 4, so vLLM opens several consecutive ports per
    # instance; adjacent shards' ports must not overlap that range
    for a, b in zip(sorted(ports), sorted(ports)[1:]):
        assert b - a >= 4
    assert all(1024 <= p <= 65535 for p in ports)


def test_non_array_script_unchanged():
    # sw-lid-gemma.sh (the non-sharded A100 variant) runs alone on its node and
    # never collides with another task, so it should not need VLLM_PORT.
    assert "VLLM_PORT" not in _read(A100_SCRIPT)
