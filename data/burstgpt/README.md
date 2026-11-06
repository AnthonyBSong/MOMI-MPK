Raw BurstGPT CSVs (gitignored, fetched by a setup script) and the sampling script output used to build configs/workloads.

**What BurstGPT is.** A real production trace of large-language-model serving: requests to ChatGPT (GPT-3.5) and
GPT-4 served by Microsoft Azure. Each row is one request: arrival time in seconds, model, prompt token count,
response token count, and whether it came from a chat conversation or an API call (file 3 also has a conversation
id and the request's elapsed time). There is no prompt or response text. Source: github.com/HPMLL/BurstGPT
(CC-BY-4.0), release v2.0; paper: "BurstGPT: A Real-World Workload Dataset to Optimize LLM Serving Systems",
KDD 2025.

**Why we use it.** It gives realistic request lengths and arrival patterns, so the KV cache and memory analysis can
be run on traffic that looks like real serving instead of fixed, hand-picked lengths.

**The three files** (successful requests only; file 1 to 3 are `BurstGPT_without_fails_1.csv` to `_3.csv`), from
`qwen/stats.json`:

| File | Requests | Days | Prompt median / 90th percentile | Response median / 90th percentile | Fit in 512 tokens |
|---|---|---|---|---|---|
| 1 | 1,404,294 | 61 | 262 / 1,824 | 36 / 276 | 62% |
| 2 | 3,784,213 | 60 | 216 / 412 | 7 / 69 | 90% |
| 3 | 4,956,058 | 110 | 340 / 884 | 14 / 144 | 75% |

The request mix changes a lot over time. The samples come from file 1, which has the longest requests, so they
are the more demanding choice for the KV cache.

**How it is made Qwen-ready.** BurstGPT counts tokens with OpenAI's `cl100k_base` tokenizer. Measured on the same
texts, Qwen3's tokenizer gives almost the same counts for English (Qwen / GPT = 1.002 on prose, 1.001 on Python
code, 1.050 on technical markdown), so the counts are used as they are (`qwen_prompt_tokens`,
`qwen_response_tokens`). Chinese text needs far fewer Qwen tokens (0.635 and 0.619 on two novels). The trace's
language mix is unknown, so `stats.json` also gives the length statistics at that ratio ("if_chinese_ratio"):
73% of file-1 requests would then fit in 512 tokens instead of 62%. Prompts of a sampled length are built with
`synthetic_prompt_ids()` in `scripts/experiments/baseline_common.py`: deterministic Qwen token ids, because the
memory and time of a dense model depend on the length, not the content.

**Files.**
- `raw/BurstGPT_without_fails_{1,2,3}.csv`: the trace, downloaded by `scripts/setup/download_burstgpt.sh --all`
  (gitignored, 410 MB).
- `qwen/`: made by `scripts/analysis/burstgpt_to_qwen.py` (`./project.sh burstgpt` runs it).
  - `stats.json`: length percentiles, arrival rates and burstiness, the share of requests that fit in 512 to
    32,768 tokens, where the proposal's workload values fall in the real distribution, the Chinese-ratio case,
    and the same statistics for every file.
  - `random_1000.csv`: 1,000 requests sampled at random from file 1 (seed 0), with their arrival times.
  - `window_typical_10min.csv`, `window_peak_10min.csv`: two contiguous 10-minute stretches of file 1 with arrival
    times relative to the window start: one with the median request count (45 requests), and the busiest one
    (7,188).
  - `hourly_profile.csv`: mean and maximum requests for each hour of the day.
  - `kvlog_8.csv`: 8 requests that arrive together and each run to 512 tokens in total, for checking the KV
    policy simulator against MPK's own KV page log.
  - `kvlog_1.csv`: the first of those requests alone (245-token prompt). This was the first check, made while
    batched MPK still crashed on the A100; with the driver's fix both checks are made (docs/decisions.md, the
    2026-11-04 entry on the driver-side parameter fix).

**How it is replayed.** `scripts/experiments/replay_burstgpt.py` sends the requests of a sample at their arrival
times (optionally compressed) through vLLM or SGLang, each with its own prompt and response length, and records
live and allocated KV memory over time. MPK cannot give each request its own output length, so its KV policy is
replayed in a simulator, which is checked against a real MPK run with its KV page log on. The runs are in
`configs/workloads/burstgpt_qwen.json`.
