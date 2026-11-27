# A6000 variants of the csw-acc / csw-fluency judge jobs

Added 2026-09-23. The Qwen3.5-27B LID-judge jobs in `csw-acc/` and
`csw-fluency/` were originally written for a single A100
(`#SBATCH --gres=gpu:A100:1`). All 4 A100s were tied up behind other users'
queued/running jobs, with the 29 remaining judge jobs (see list below) not
expected to finish until Thursday or later, while 6+ A6000s sat idle.

Each of those 29 scripts now has a `*-a6000.sh` sibling in the same
directory, differing only in:

- `--gres=gpu:A100:1` → `--gres=gpu:A6000:2` (two 48GB GPUs instead of one
  80GB GPU; `scripts/lid.py --tensor_parallel_size` defaults to the GPU count
  visible via `CUDA_VISIBLE_DEVICES`, so this automatically runs the judge at
  tensor-parallel degree 2 — no other flag changes needed)
- `--job-name` gets an `-a6000` suffix, for telling the two variants apart in
  `squeue`

Everything else — manifest paths, output directories, python invocation — is
identical, so both variants write to the *same* canonical output paths
(`$ACC_DIR` / `$FLUENCY_DIR`).

**The original A100 scripts are left unchanged and their already-submitted
jobs are left running/queued, for the record.** They are not idempotent
against output already existing (no skip-if-done guard), and the judge
samples at temperature 0.7, so if both an A6000 run and its A100 twin
complete, the one that finishes *second* silently overwrites the first with
a different (not identical) result.

**Action needed once an A6000 run is confirmed good:** hold its A100 twin so
it never runs and overwrites the result. `scontrol hold` is reversible
(`scontrol release` undoes it) and does not cancel the job — unlike
`scancel`, which was intentionally avoided here.

## Job ID ↔ script map (A100 originals, as of 2026-09-23 15:xx)

| A100 JobID | Script (relative to this directory) |
| --- | --- |
| 60204 | `csw-acc/am/phi4.sh` |
| 60205 | `csw-acc/am/qwen3-8b.sh` |
| 60206 | `csw-acc/ig/llama.sh` |
| 60207 | `csw-acc/ig/phi4.sh` |
| 60208 | `csw-acc/ig/qwen3-8b.sh` |
| 60209 | `csw-acc/id/llama.sh` |
| 60210 | `csw-acc/id/phi4.sh` |
| 60211 | `csw-acc/id/qwen3-8b.sh` |
| 60212 | `csw-acc/yo/llama.sh` |
| 60213 | `csw-acc/yo/phi4.sh` |
| 60214 | `csw-acc/yo/qwen3-8b.sh` |
| 60215 | `csw-acc/ms/llama.sh` |
| 60216 | `csw-acc/ms/phi4.sh` |
| 60217 | `csw-acc/ms/qwen3-8b.sh` |
| 60218 | `csw-fluency/am/llama.sh` |
| 60219 | `csw-fluency/am/phi4.sh` |
| 60220 | `csw-fluency/am/qwen3-8b.sh` |
| 60221 | `csw-fluency/ig/llama.sh` |
| 60222 | `csw-fluency/ig/phi4.sh` |
| 60223 | `csw-fluency/ig/qwen3-8b.sh` |
| 60224 | `csw-fluency/id/llama.sh` |
| 60225 | `csw-fluency/id/phi4.sh` |
| 60226 | `csw-fluency/id/qwen3-8b.sh` |
| 60230 | `csw-fluency/yo/llama.sh` |
| 60231 | `csw-fluency/yo/phi4.sh` |
| 60232 | `csw-fluency/yo/qwen3-8b.sh` |
| 60233 | `csw-fluency/ms/llama.sh` |
| 60234 | `csw-fluency/ms/phi4.sh` |
| 60235 | `csw-fluency/ms/qwen3-8b.sh` |

To hold the twin for one job once its A6000 run looks good:

```bash
scontrol hold <jobid>
```

To hold all 29 at once (only once you're satisfied with the A6000 outputs —
this still leaves them cancellable/releasable, it just stops them from being
dispatched):

```bash
scontrol hold 60204,60205,60206,60207,60208,60209,60210,60211,60212,60213,60214,60215,60216,60217,60218,60219,60220,60221,60222,60223,60224,60225,60226,60230,60231,60232,60233,60234,60235
```

## Submitting the A6000 variants

Not submitted by Claude — per project convention, launch these yourself,
e.g.:

```bash
for f in shell/output-analysis/global-piqa-nonparallel-translated-instructions/csw-acc/*/*-a6000.sh shell/output-analysis/global-piqa-nonparallel-translated-instructions/csw-fluency/*/*-a6000.sh; do
  sbatch "$f"
done
```

A6000s are more plentiful (12 total) but still shared — check `squeue`
before firing off all 29 at once, and consider spacing them out or using
`--nice` if someone else is mid-deadline.

## node-b's A6000 pairs are not uniformly connected

Added 2026-09-24, after job 60625 (`gemma-flu-piqa`, TP=2 on node-b GPUs 3/7)
hung forever after CUDA graph capture, printing only
`shm_broadcast: No available shared memory broadcast block found in 60
seconds` — the two TP workers were deadlocked in vLLM's custom all-reduce.
Job 60563 hit the same node the same day and hung earlier, at NCCL init.

`nvidia-smi topo -m` on node-b shows GPU pairs 0-1, 2-3, 4-5, 6-7 on NVLink
(`NV4`), other pairs within the same CPU socket on PCIe (`PXB`), and any pair
straddling the two sockets (e.g. 3/7) as `SYS`. `SYS`-linked TP=2 jobs hang in
both NCCL P2P and vLLM's custom all-reduce instead of erroring — SLURM's GRES
allocator picks GPU indices without regard to topology, so this recurs
whenever a job lands on a cross-socket pair.

`shell/output-analysis/gemma-teacher/global-piqa-nonparallel/csw-fluency/sw/qwen3-8b.sh`
now detects this at startup (checks the link between the two
`CUDA_VISIBLE_DEVICES` GPUs in `nvidia-smi topo -m`) and, only on a `SYS`
link, sets `NCCL_P2P_DISABLE=1` and passes `scripts/lid.py`'s new
`--disable_custom_all_reduce` flag. NVLink/PXB pairs are unaffected and run
at full speed. Apply the same detection to other TP=2 A6000 scripts here if
they start hanging the same way.

If a job is already stuck like this, `scancel` it — the fluency/accuracy
output files are only written at the very end, so no output is lost.
