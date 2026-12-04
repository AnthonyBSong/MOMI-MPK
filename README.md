**MOMI-MPK**: **M**emory **O**ptimization for **M**egakernel **I**nference in **MPK**

CS 5470 final submission. Weeks 1-2 measured where the GPU memory of an MPK run goes. Weeks 3-4 put what we
found into MPK itself, behind one flag.

## What changed in MPK

`mirage/` is our fork (AnthonyBSong/mirage, branch `final-submission`: seven commits on top of the `MOMI-MPK`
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
  `--mem-opt` makes the same choices inside MPK; that path has not been run on a GPU yet.
- **planner**: pool sizes from MPK's planner on the BurstGPT request lengths. The planner's replay matches
  the page count and step count of all 13 logged GPU runs of week 2, and the generated scheduler, built
  for the host, matches a GPU run event for event and behaves as the replay says with admission on
  (`tests/`). Not run on a GPU.
- **computed**: tensor sizes. Not run on a GPU.

On all eight measured pool configurations device memory is 2.795 GiB plus the pool, so a KV saving is a
device saving.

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
    tests/                       planner and scheduler checks (no GPU)

## Reproduce

On Perlmutter (`LIMO_ACCOUNT` is the SLURM account):

    scripts/setup/create_env.sh && scripts/setup/clone_mirage.sh && scripts/setup/build_mirage.sh
    scripts/setup/download_models.sh configs/models/qwen3_dense.json
    scripts/experiments/launch.sh 00:45:00 configs/workloads/mem_opt.json   # each optimization alone
    python scripts/analysis/mem_opt_savings.py

Without a GPU: `git submodule update --init mirage && pytest tests`.
