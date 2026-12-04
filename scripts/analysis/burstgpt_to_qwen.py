"""Turn the BurstGPT trace into a Qwen workload: statistics and request samples for the week-2 analysis.

Requires: Python 3.8+, no GPU. Usage:
    python scripts/analysis/burstgpt_to_qwen.py data/burstgpt/qwen data/burstgpt/raw/BurstGPT_without_fails_1.csv \
        [data/burstgpt/raw/BurstGPT_without_fails_2.csv ...]
The first file supplies the samples; every file gets its own statistics (stats.json "per_file").

BurstGPT records, per request: arrival time (seconds from midnight of day 1), model (ChatGPT or GPT-4),
request and response token counts (OpenAI's cl100k_base tokenizer), and log type (conversation or API).
It has no prompt text. Converting to Qwen:
  * Token counts: Qwen3's tokenizer and cl100k_base give nearly the same counts for English (measured
    Qwen/GPT = 1.002 on prose, 1.001 on Python code, 1.050 on technical markdown), so counts are kept as they
    are (--ratio 1.0). Chinese text needs far fewer Qwen tokens (measured 0.635 and 0.619 on two novels);
    the trace's language mix is unknown, so stats.json also reports the length statistics at that ratio.
  * Prompt content: experiments build prompts of the sampled length with synthetic_prompt_ids() from
    scripts/experiments/baseline_common.py (deterministic Qwen token ids); memory and time depend on the
    length, not the content, for a dense model.
Outputs in <out_dir>: stats.json, random_1000.csv, window_typical_10min.csv, window_peak_10min.csv,
hourly_profile.csv, kvlog_8.csv (8 requests that arrive together, each running to --kvlog-seq-length total
tokens, for the MPK KV page log validation run) and kvlog_1.csv (the first of them alone).
"""
import argparse
import collections
import csv
import json
import os
import random
import statistics

FIT_LIMITS = [512, 1024, 2048, 4096, 32768]  # 512 = our max_seq_length; 32768 = Qwen3's native context
MATRIX_PROMPTS, MATRIX_RESPONSES = [32, 128, 512], [32, 128]  # the proposal's workload matrix


def pct(values, ps=(1, 10, 25, 50, 75, 90, 95, 99)):
    s = sorted(values)
    out = {f"p{p}": s[min(len(s) - 1, int(p / 100 * len(s)))] for p in ps}
    out.update(mean=round(statistics.fmean(s), 1), max=s[-1])
    return out


def read_rows(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append((float(r["Timestamp"]), r["Model"], r["Log Type"],
                         int(r["Request tokens"]), int(r["Response tokens"])))
    rows.sort()
    return rows


def file_stats(rows, args):
    q = lambda v: max(1, round(v * args.ratio))
    req, resp = [q(r[3]) for r in rows], [q(r[4]) for r in rows]
    span = rows[-1][0] - rows[0][0]
    gaps = [b[0] - a[0] for a, b in zip(rows, rows[1:])]
    return {"requests": len(rows), "duration_days": round(span / 86400, 1), "mean_rps": round(len(rows) / span, 3),
            "interarrival_cv": round(statistics.pstdev(gaps) / statistics.fmean(gaps), 2),
            "by_model": dict(collections.Counter(r[1] for r in rows)),
            "by_log_type": dict(collections.Counter(r[2] for r in rows)),
            "prompt_tokens": pct(req), "response_tokens": pct(resp),
            "fits_in_total_tokens": {str(L): round(100 * sum(a + b <= L for a, b in zip(req, resp)) / len(rows), 2)
                                     for L in FIT_LIMITS}}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("raw_csv", nargs="+")
    ap.add_argument("--ratio", type=float, default=1.0, help="Qwen tokens per BurstGPT token")
    ap.add_argument("--sensitivity-ratio", type=float, default=0.627, help="Qwen/GPT measured on Chinese text")
    ap.add_argument("--kvlog-seq-length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    per_file = {os.path.basename(p): file_stats(read_rows(p), args) for p in args.raw_csv}
    rows = read_rows(args.raw_csv[0])
    q = lambda n: max(1, round(n * args.ratio))
    req = [q(r[3]) for r in rows]
    resp = [q(r[4]) for r in rows]
    total = [a + b for a, b in zip(req, resp)]
    t0, t1 = rows[0][0], rows[-1][0]

    per_min = collections.Counter(int(r[0] // 60) for r in rows)
    per_hour = collections.Counter(int(r[0] // 3600) for r in rows)
    hours = [per_hour.get(h, 0) for h in range(int(t0 // 3600), int(t1 // 3600) + 1)]
    gaps = [b[0] - a[0] for a, b in zip(rows, rows[1:])]
    n = len(rows)
    stats = {
        "source": "BurstGPT v2.0, " + os.path.basename(args.raw_csv[0]) + " (samples and the statistics below)",
        "qwen_conversion": {"ratio": args.ratio, "measured_qwen_over_gpt": {
            "english_prose": 1.002, "python_code": 1.001, "technical_markdown": 1.050,
            "chinese_novel_journey_to_the_west": 0.635, "chinese_novel_dream_of_the_red_chamber": 0.619}},
        "requests": n, "duration_days": round((t1 - t0) / 86400, 1),
        "by_model": dict(collections.Counter(r[1] for r in rows)),
        "by_log_type": dict(collections.Counter(r[2] for r in rows)),
        "prompt_tokens": pct(req), "response_tokens": pct(resp), "total_tokens": pct(total),
        "arrivals": {"mean_rps": round(n / (t1 - t0), 3),
                     "requests_per_hour": pct(hours, (50, 95)) | {"max": max(hours)},
                     "max_requests_in_one_minute": max(per_min.values()),
                     "interarrival_cv": round(statistics.pstdev(gaps) / statistics.fmean(gaps), 2)},
        "fits_in_total_tokens": {str(L): round(100 * sum(t <= L for t in total) / n, 2) for L in FIT_LIMITS},
        "proposal_matrix_percentiles": {
            "prompt": {str(p): round(100 * sum(x <= p for x in req) / n, 1) for p in MATRIX_PROMPTS},
            "response": {str(p): round(100 * sum(x <= p for x in resp) / n, 1) for p in MATRIX_RESPONSES}},
        "notes": ["fits_in_total_tokens and proposal_matrix_percentiles are the percent of requests at or below "
                  "each value", "interarrival_cv above 1 means burstier than a Poisson process"],
    }
    by_model_type = collections.defaultdict(list)
    for r, a, b in zip(rows, req, resp):
        by_model_type[f"{r[1]} / {r[2]}"].append((a, b))
    stats["by_model_and_log_type"] = {k: {"requests": len(v), "prompt_p50": pct([x for x, _ in v])["p50"],
                                          "response_p50": pct([y for _, y in v])["p50"]}
                                      for k, v in sorted(by_model_type.items())}

    def record(i, start=0.0):
        r = rows[i]
        return {"arrival_s": round(r[0] - start, 3), "model": r[1], "log_type": r[2],
                "gpt_request_tokens": r[3], "gpt_response_tokens": r[4],
                "qwen_prompt_tokens": req[i], "qwen_response_tokens": resp[i],
                "fits_512": req[i] + resp[i] <= 512}

    rng = random.Random(args.seed)
    write_csv(os.path.join(args.out_dir, "random_1000.csv"), [record(i) for i in sorted(rng.sample(range(n), 1000))])

    # 10-minute windows: the busiest one, and one with the median request count (typical load).
    starts = sorted(per_min)
    win = {m: sum(per_min.get(m + k, 0) for k in range(10)) for m in starts}
    peak = max(win, key=win.get)
    med = statistics.median_low(win.values())
    typical = min((m for m in win if win[m] == med), key=lambda m: abs(m - peak))
    for name, m in (("peak", peak), ("typical", typical)):
        lo, hi = m * 60, m * 60 + 600
        idx = [i for i, r in enumerate(rows) if lo <= r[0] < hi]
        write_csv(os.path.join(args.out_dir, f"window_{name}_10min.csv"), [record(i, lo) for i in idx])
        stats[f"window_{name}_10min"] = {"start_s": lo, "day": int(lo // 86400) + 1,
                                         "hour_of_day": int(lo % 86400 // 3600), "requests": len(idx)}

    by_hod = collections.defaultdict(list)
    for h, c in zip(range(int(t0 // 3600), int(t1 // 3600) + 1), hours):
        by_hod[h % 24].append(c)
    write_csv(os.path.join(args.out_dir, "hourly_profile.csv"),
              [{"hour_of_day": h, "mean_requests": round(statistics.fmean(v), 1), "max_requests": max(v)}
               for h, v in sorted(by_hod.items())])
    sens = [(max(1, round(r[3] * args.sensitivity_ratio)), max(1, round(r[4] * args.sensitivity_ratio)))
            for r in rows]
    stats["if_chinese_ratio"] = {
        "ratio": args.sensitivity_ratio, "prompt_tokens": pct([a for a, _ in sens]),
        "response_tokens": pct([b for _, b in sens]),
        "fits_in_total_tokens": {str(L): round(100 * sum(a + b <= L for a, b in sens) / n, 2) for L in FIT_LIMITS}}
    stats["per_file"] = per_file

    # KV page log validation: the first 8 random requests whose prompt leaves room for 64 generated tokens.
    picks = [i for i in sorted(rng.sample(range(n), 200)) if req[i] <= args.kvlog_seq_length - 64][:8]
    kv = [{"arrival_s": 0.0, "model": rows[i][1], "log_type": rows[i][2], "gpt_request_tokens": rows[i][3],
           "gpt_response_tokens": rows[i][4], "qwen_prompt_tokens": req[i],
           "qwen_response_tokens": args.kvlog_seq_length - req[i], "fits_512": True} for i in picks]
    write_csv(os.path.join(args.out_dir, "kvlog_8.csv"), kv)
    # The first of them alone: batched MPK crashes on the A100 at upstream 4d09bba, so the real-MPK check is one request.
    write_csv(os.path.join(args.out_dir, "kvlog_1.csv"), kv[:1])
    stats["kvlog_8"] = {"prompt_tokens": [req[i] for i in picks], "total_tokens_each": args.kvlog_seq_length,
                        "note": "MPK cannot stop a request early, so each runs to the total length"}
    with open(os.path.join(args.out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
