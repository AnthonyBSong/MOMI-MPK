# November 10–16 MPK trace and memory analysis

The proposal assigns Anthony and Irwin the task and step trace events, live versus allocated
bytes, and instrumentation overhead. This analysis uses Anthony's all-step profiler and task-ID
sidecar in the pinned Mirage fork. Sophie's page sizing and projection-weight release experiments
provide separate measurements of whole-device memory after inference.

The checked-in Week 2 Qwen3-0.6B pair uses one A100-40GB, T=8, a 39-token prompt and 64
generated tokens. The CUDA-event interval around the MPK call was **152.36 ms** plain and
**157.13 ms** with all-step profiling and task IDs, a **3.13%** increase in this one pair. All 64
generated token IDs matched. These are the existing
[`w2_r1`](../experiments/Qwen3-0.6B_110526/tables/w2_r1/output.json) and
[`w2_r1_prof_all`](../experiments/Qwen3-0.6B_110526/tables/w2_r1_prof_all/output.json) runs.
Recompute the comparison on a CPU with:

```bash
python scripts/experiments/repeat_trace_overhead.py --existing experiments/Qwen3-0.6B_110526
```

## Perlmutter

Transfer the local branch as a Git bundle. Run this from the Limo checkout on your Mac:

```bash
git bundle create /tmp/limo-irwin.bundle irwin/trace-memory-timeline
scp /tmp/limo-irwin.bundle perlmutter:~/limo-irwin.bundle
ssh perlmutter
```

On the Perlmutter login node, in Bash:

```bash
mkdir -p "$SCRATCH/limo"
git clone -b irwin/trace-memory-timeline ~/limo-irwin.bundle "$SCRATCH/limo/irwin-trace"
cd "$SCRATCH/limo/irwin-trace"
source scripts/setup/env.sh
team_repo="$LIMO_SHARED/Limo"
export MIRAGE_HOME="$team_repo/mirage"
test "$(git -C "$MIRAGE_HOME" rev-parse HEAD)" = "$(git rev-parse HEAD:mirage)"
python -c 'import mirage, torch; print(mirage.__file__, torch.__version__)'
```

This uses the team's existing Mirage build and model cache and your MPK environment in
`$SCRATCH/limo/envs/mpk`. The gitlink pins Mirage at `c9b774a`, which implements the full
profiler layout. If you need the environment or a matching Mirage build, run the
[setup workflow](../scripts/setup/README.md) from your private checkout, then source
`scripts/setup/env.sh` again to use that build. For the PNG, install Matplotlib in your MPK
environment if needed:

```bash
python -m pip show matplotlib >/dev/null || python -m pip install matplotlib
```

If the raw Week 2 capture and its matching graph are already on CFS, make the timeline on the
login node without a GPU allocation:

```bash
exp="$team_repo/experiments/Qwen3-0.6B_110526"
run=w2_r1_prof_all
python -m limo.memory.timeline \
  "$exp/traces/$run/profiler_full.pt" "$exp/tgraphs/$run" "$SCRATCH/limo/irwin-week2-timeline" \
  --mirage-root "$MIRAGE_HOME" --step-tokens 8 --qwen3-layers --plot
```

For fresh data and repeated overhead measurements, request a single A100-40GB. The script
builds the two launchers once, discards one warm-up pair, alternates execution order in
five measured pairs, and checks that every run generates the same 64 token IDs.

```bash
salloc -A "${LIMO_ACCOUNT:-m4999}" -C 'gpu&hbm40g' -q shared_interactive \
  -N 1 -G 1 -c 32 -t 00:20:00 \
  srun -G 1 python scripts/experiments/repeat_trace_overhead.py --repeats 5
```

Use the experiment directory printed after `Outputs:` as `exp` below. Run the analysis back
on the login node:

```bash
exp=experiments/Qwen3-0.6B_trace_JOBID
run=w2_r1_prof_all
python -m limo.memory.timeline \
  "$exp/traces/$run/profiler_full.pt" "$exp/tgraphs/$run" "$exp/tables/$run" \
  --mirage-root "$MIRAGE_HOME" --qwen3-layers --plot
```

## Outputs and interpretation

- `timeline.png` shows a prefill and a decode step in detail, plus peak and time-weighted mean
  live bytes per step. Use `timeline_summary.json` for the aggregates and source hashes.
- `timeline_samples.csv` records changes in the live byte count and the gap to allocated bytes.
  `timeline_steps.csv` gives computation windows, preparation windows, input token counts,
  live peaks and means weighted by time within the computation window. Expect five prefill and
  63 decode steps with the reference workload. `timeline_layers.csv` gives the timeline's peak
  and mean within the observed task windows for inferred Qwen3 layers, using layer indices in
  graph tensor names and the graph's operator order.
- `trace_overhead.json` records each paired GPU-event measurement and the median and range of
  paired overhead. The timed interval is the MPK call and excludes model load, launcher build
  and copying the captured trace back to the host.

The allocation line totals the intermediate `cudaMalloc` inventory. The live estimate uses
graph-declared byte ranges from the first producer start through the last access end, counting
overlapping versions of the same storage once. The declared ranges can include inactive rows
in decode. The curves cover intermediate storage and omit weights and KV cache. The analyzer
requires a short, one-request, non-speculative offline trace and rejects full buffers and
inconsistent task or step coverage. A partial summary lists bases whose graph dependencies
could not be resolved. The measured execution provides a workload observation only. Verified
pool placement still uses dependency reachability.
