Raw BurstGPT CSVs (gitignored, fetched by a setup script) and the sampling script output used to build configs/workloads.

**What BurstGPT is.** A real production trace of large-language-model serving: 1,404,294 successful requests to
ChatGPT (GPT-3.5) and GPT-4 served by Microsoft Azure over 61 days (release v2.0, first file; the full release covers
about 230 days). Each row is one request: arrival time in seconds, model, prompt token count, response token count
and whether it came from a chat conversation or an API call. There is no prompt or response text. Source:
github.com/HPMLL/BurstGPT (CC-BY-4.0); paper: "BurstGPT: A Real-World Workload Dataset to Optimize LLM Serving
Systems", KDD 2025.

**Why we use it.** It gives realistic request lengths and arrival patterns, so the KV cache and memory analysis
can be run on traffic that looks like real serving instead of fixed, hand-picked lengths.

**Files.**
- `raw/BurstGPT_without_fails_1.csv`: the trace, downloaded by `scripts/setup/download_burstgpt.sh` (gitignored, 51 MB).
- `qwen/`: made by `scripts/analysis/burstgpt_to_qwen.py` from the raw file.
  - `stats.json`: length percentiles, arrival rates and burstiness, the share of requests that fit in 512 to 32,768
    tokens, and where the proposal's workload values fall in the real distribution.
  - `random_1000.csv`: 1,000 requests sampled at random (seed 0), with the original arrival times.
  - `window_typical_10min.csv`, `window_peak_10min.csv`: two contiguous 10-minute stretches with arrival times
    relative to the window start, one with the median request count (45 requests) and the busiest one (7,188).
  - `hourly_profile.csv`: mean and maximum requests for each hour of the day.

**How it is made Qwen-ready.** BurstGPT counts tokens with OpenAI's `cl100k_base` tokenizer. Measured on the same
texts, Qwen3's tokenizer gives almost the same counts for English (Qwen / GPT = 1.002 on prose, 1.001 on Python code,
1.050 on technical markdown), so the counts are used as they are and recorded as `qwen_prompt_tokens` and
`qwen_response_tokens`. Other languages were not measured. Prompts of a sampled length are built with
`synthetic_prompt_ids()` in `scripts/experiments/baseline_common.py`: deterministic Qwen token ids, because the
memory and time of a dense model depend on the length, not the content.
