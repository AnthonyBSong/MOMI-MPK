**MOMI-MPK**: **M**emory **O**ptimization for **M**egakernel **I**nference in **MPK**

CS 5470 final submission. Weeks 1-2 measured where the GPU memory of an MPK run goes. Weeks 3-4 put what we
found into MPK itself, behind one flag.

## What changed in MPK

`mirage/` is our fork (AnthonyBSong/mirage, branch `final-submission`: nine commits on top of the `MOMI-MPK`
branch that week 2 ran on).

| `--mem-opt` choice | What MPK does | Where |
|---|---|---|
| `pool` | Picks the KV block size and the pool for the run, from the request lengths when they are known. The generated scheduler starts a request only when the pool can hold it to its end, so a small pool makes requests wait instead of trapping the kernel. | `kv_planner.py` (`replay_offline`, `plan_smallest_pool`), `persistent_kernel.cuh` (`MPK_KV_ADMISSION`) |
| `weights` | Frees the q/k/v and gate/up weights once the kernel holds their shuffled copies. | `PersistentKernel.release_shuffled_inputs` |
| `head` | Keeps one copy of the vocabulary table instead of the unpadded and the padded one. | `demo/qwen3/demo.py` |

    python mirage/demo/qwen3/demo.py --use-mirage --mem-opt              # all three
    python mirage/demo/qwen3/demo.py --use-mirage --mem-opt pool,weights # a subset

`scripts/experiments/qwen3_driver.py` (the measurement driver of weeks 1-2) takes the same flag and only
passes it on to MPK.

## What it saves

`experiments/mem_opt/tables/savings.csv`, written by `scripts/analysis/mem_opt_savings.py`. Qwen3-0.6B on
one A100-40GB:

| Optimization | Workload | KV pool | GPU memory | Source |
|---|---|---|---|---|
| pool sized to the run | demo prompt, 167 tokens | 7168 -> 448 MiB | 9.795 -> 3.233 GiB | measured |
| block size picked by the planner | same | 448 -> 28 MiB | 3.233 -> 2.822 GiB | measured |
| unshuffled weights freed | same | | 2.822 -> 2.608 GiB (560 MiB of tensors) | measured |
| one copy of the vocab table | any | | 297 MiB of tensors | computed |
| pool from the request lengths | BurstGPT typical window, 4096-token sequences, 8 slots | 3584 -> 742 MiB | | planner |
| smallest pool admission accepts | same | 742 -> 448 MiB, 10.4% more scheduler steps | | planner |

Latency stayed between 1.750 and 1.755 ms per token in the measured rows. A pool of the size the planner picks never makes
a request wait, so the schedule is the one an unlimited pool gives.

How far each row has been checked:

- **measured**: both ends ran on the A100 in weeks 2-4, with the pool and the weight release set by hand.
  `--mem-opt` makes the same choices inside MPK; that path ran on the A100 on 2026-12-04 (next section).
- **planner**: pool sizes from MPK's planner on the BurstGPT request lengths. The planner's replay matches
  the page count and step count of all 13 logged GPU runs of week 2, and the generated scheduler, built
  for the host, matches a GPU run event for event and behaves as the replay says with admission on
  (`tests/`). Not run on a GPU.
- **computed**: tensor sizes. Not run on a GPU.

On all eight measured pool configurations device memory is 2.795 GiB plus the pool, so a KV saving is a
device saving.

## Benchmark of `--mem-opt` (2026-12-04)

`experiments/mem_opt_bench/tables/summary.csv`, written by `scripts/analysis/mem_opt_bench.py` from one session
on an A100-40GB (`scripts/experiments/mem_opt_bench_session.sh`). Demo prompt (39 tokens), 128 generated
tokens, greedy, batch 1. MPK: median of 7 runs; PyTorch: median of 3.

| Model | System | TTFT (ms) | TPOT (ms) | GPU memory (GiB) | KV pool (MiB) | Time to ready (s) |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | PyTorch eager | 29.6 | 28.8 | 1.97 | 56 | 6 |
| | PyTorch CUDA graph | 8.0 | 6.37 | 2.09 | 56 | 27 |
| | MPK | 16.2 | 2.18 | 9.79 | 7168 | 131 |
| | MPK `--mem-opt` | 22.6 | 2.14 | 2.31 | 28 | 130 |
| Qwen3-1.7B | PyTorch eager | 31.4 | 29.2 | 4.35 | 56 | 8 |
| | PyTorch CUDA graph | 10.1 | 8.34 | 3.89 | 56 | 29 |
| | MPK | 26.4 | 3.73 | 14.24 | 7168 | 124 |
| | MPK `--mem-opt` | 29.1 | 3.76 | 4.75 | 28 | 133 |
| Qwen3-8B | PyTorch eager | 41.0 | 39.5 | 15.86 | 72 | 16 |
| | PyTorch CUDA graph | 22.0 | 19.0 | 15.98 | 72 | 41 |
| | MPK | 74.8 | 12.80 | 35.57 | 9216 | 154 |
| | MPK `--mem-opt` | 81.6 | 12.84 | 17.26 | 36 | 160 |

- Memory: 76%, 67% and 51% less than MPK without the flag, and within 0.2 to 1.3 GiB of the CUDA graph run.
  Until the weights are freed the 1.7B and 8B runs peak higher (5.59 and 24.35 GiB, `gpu_peak_gib`).
- TPOT: unchanged (within 2%), and 1.5 to 3.0 times faster than the CUDA graph run.
- TTFT: 3 to 7 ms higher with the flag (the fastest of the 7 runs is 2 to 5 ms higher), and MPK's TTFT is
  2 to 4 times the CUDA graph run's either way. MPK's TTFT is a whole one-token run, so it includes the
  kernel launch. Which of the three savings adds the time was not isolated.
- Time to ready: unchanged; about 110 to 130 s of it is nvcc.
- The PyTorch KV cache holds 512 tokens; MPK's pool with the flag holds the run (256 tokens).
- The rows "PyTorch fusion + CUDA graph" in the table (torch.compile reduce-overhead) have a lower TTFT than
  all others and a TPOT between the CUDA graph run and MPK.
- Tokens: with and without the flag MPK generates the same tokens. MPK and eager PyTorch agree on the first
  14, 27 and 71 tokens, as in week 1.

One optimization at a time on Qwen3-0.6B (`by_optimization.csv`): pool 9.79 -> 2.82 GiB, weights -> 9.58,
head -> 9.29, all three -> 2.31. BurstGPT typical window, 45 requests, 8 slots (`burstgpt.csv`): the planner's
pool is 53 x 128 tokens (742 MiB) with the same 4434 scheduler steps and run time as the fixed pool; capped at
448 MiB, requests wait: 4896 steps, 9.5% longer. The planner's replay gives the page peak and the step count of
all four runs (`tests/test_mem_opt.py`), so the planner rows above are now measured on the GPU for this window.

Found while measuring, fixed in this repository:

- `head` freed nothing: the padded table was concatenated from the parameter, so its autograd graph kept the
  unpadded table alive (`experiments/mem_opt_bench/tables/head_as_shipped/`). `qwen3_driver.py` now
  concatenates the detached weight, and `mirage/demo/qwen3/demo.py` does the same from c03408a on. The
  benchmark above ran through the driver; `demo.py` with the change has not been run on a GPU.
- `run_measured.py` started torch before the driver could ask for expandable segments, so freed weights did
  not return to the device. It now sets the option first.

Figures in the style of `ece4950-defense.pdf`: `figures/`, from `scripts/analysis/make_figures.py`.

## Layout

    mirage/                      MPK fork (submodule)
    configs/                     models, workloads, baseline systems
    data/burstgpt/qwen/          BurstGPT request lengths in Qwen tokens
    scripts/setup/               Perlmutter environment, MPK build, model and trace downloads
    scripts/experiments/         driver, runner, baseline harnesses (PyTorch, vLLM, SGLang)
    scripts/analysis/            trace conversion, run summaries, baseline comparison, savings table
    experiments/                 final tables: week 1 baselines, week 2 KV page logs and memory,
                                 week 3 pool, weight-release and intermediate-memory runs, week 4 BurstGPT
                                 pools, mem_opt/ savings
    figures/                     figures of the --mem-opt benchmark and of the algorithms
    tests/                       planner and scheduler checks (no GPU)
