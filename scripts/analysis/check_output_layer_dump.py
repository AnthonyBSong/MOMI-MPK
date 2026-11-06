"""Check MPK's output layer at the last step of a run, and the run's tokens, from a --dump-output-layer file.

Requires: the Limo env (torch, transformers), the model files; uses the GPU if there is one. Usage:
    python check_output_layer_dump.py <experiments/<model>_<MMDDYY>> <run> [<run> ...] [--baseline <run>]
Reads traces/<run>/output_layer_dump.pt (written by qwen3_driver.py --dump-output-layer) and writes
tables/<run>/output_layer_dump_check.json, printing a short verdict per run, and
tables/<run>/output_layer_scores_excerpt.csv (MPK's and PyTorch's scores of the first two rows in the first 192
columns of the first two tasks, for the report's figure). With --baseline, also writes
tables/output_layer_probe_comparison.csv: for each run, whether its saved scores, per-task maxima and tokens are
bit-identical to the baseline run's, and how many first-block scores differ from it.

Output layer (the last step only; rows with no request in that step are all zero and are skipped): MPK's scores
(argmax_in) are compared with the PyTorch product of the dumped input (rmsnorm_out) and the output-layer weights,
separately for the first 64-column block of each of MPK's 96 tasks (1,600 columns each) and for the other 24
blocks. When the first blocks are wrong in enough tasks, a least-squares fit finds the single input vector that
would produce MPK's wrong values; a small fit residual means the wrong values are the output layer applied to some
other input (a stale input read), and the fit is compared with the dumped input rows. The per-task maxima
(argmax_part_value) are compared with the maxima of MPK's own scores.

Probes: the share of each row's first-block values equal to 512 + 16 * row (the value the "sentinel" header
probe writes there) is reported. If the dump has the weight check (lm_head_check), the number of rows of MPK's
padded output-layer weights that changed during the run, and the number of first-block weight rows that differ
from the model files, are reported too.

Tokens: every request has the same prompt, so all requests should generate the same tokens. Each request's first
100 generated tokens are fed back to the PyTorch model (teacher forcing) and the positions where MPK's token is the
PyTorch model's best token are counted.
"""
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM

TASKS, TASK_COLS, BLOCK, PADDED_VOCAB = 96, 1600, 64, 153600   # MPK's output layer on the A100
SAVED_TOKENS = 100


def main():
    args = sys.argv[1:]
    baseline = None
    if "--baseline" in args:
        i = args.index("--baseline")
        baseline = args[i + 1]
        del args[i:i + 2]
    exp, runs = args[0], args[1:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "Qwen/" + os.path.basename(os.path.normpath(exp)).split("_")[0]
    torch.set_grad_enabled(False)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(dev).eval()
    vocab = model.config.vocab_size
    w = torch.zeros(PADDED_VOCAB, model.config.hidden_size, device=dev)
    w[:vocab] = model.lm_head.weight.float()
    cols = torch.arange(PADDED_VOCAB, device=dev)
    first_block = (cols % TASK_COLS) < BLOCK
    for run in runs:
        d = torch.load(os.path.join(exp, "traces", run, "output_layer_dump.pt"))
        t = d["tensors"]
        x, s = t["rmsnorm_out"].float().to(dev), t["argmax_in"].float().to(dev)
        ref = (x @ w.T).bfloat16().float()
        wrong = (s - ref).abs() > 0.05 + 0.02 * ref.abs()
        rows = []
        for r in [r for r in range(s.shape[0]) if s[r].abs().max() > 0]:
            w0 = wrong[r, first_block].view(TASKS, BLOCK)
            tasks_wrong = w0.any(1).nonzero().flatten().tolist()
            row = {"row": r, "first_block_tasks_wrong": len(tasks_wrong),
                   "first_task_wrong": 0 in tasks_wrong,
                   "first_block_max_error": round(float((s - ref)[r, first_block].abs().max()), 3),
                   "other_blocks_values_wrong": int(wrong[r, ~first_block].sum()),
                   "other_blocks_max_error": round(float((s - ref)[r, ~first_block].abs().max()), 3),
                   "first_block_equals_sentinel": round(float((s[r, first_block] == 512 + 16 * r).float().mean()), 3)}
            if len(tasks_wrong) * BLOCK >= 2 * x.shape[1]:
                sel = (torch.tensor(tasks_wrong, device=dev)[:, None] * TASK_COLS
                       + torch.arange(BLOCK, device=dev)[None]).flatten()
                vals = s[r, sel]
                fit = torch.linalg.lstsq(w[sel], vals[:, None]).solution[:, 0]
                row["wrong_values_near_zero"] = round(float((vals.abs() < 1e-3).float().mean()), 3)
                row["stale_input_fit_residual"] = round(float((w[sel] @ fit - vals).norm() / vals.norm()), 4)
                row["stale_input_norm_over_dumped_input_norm"] = round(float(fit.norm() / x[r].norm()), 3)
                row["stale_input_cosine_with_dumped_rows"] = [
                    round(float(torch.nn.functional.cosine_similarity(fit, x[q], dim=0)), 3)
                    for q in range(x.shape[0])]
            pv = t["argmax_part_value"].float().to(dev)[r]
            chunk_max = torch.stack([s[r, j * TASK_COLS:min((j + 1) * TASK_COLS, vocab)].max()
                                     if j * TASK_COLS < vocab else pv[j] for j in range(TASKS)])
            row["task_maxima_not_matching_scores"] = int((pv[:TASKS] != chunk_max).sum())
            rows.append(row)

        with open(os.path.join(exp, "tables", run, "output_layer_scores_excerpt.csv"), "w") as f:
            f.write("row,task,column,mpk,pytorch\n")
            for r in (0, 1):
                for j in (0, 1):
                    for c in range(j * TASK_COLS, j * TASK_COLS + 3 * BLOCK):
                        f.write(f"{r + 1},{j + 1},{c},{float(s[r, c]):g},{float(ref[r, c]):g}\n")

        tokens, plen = d["tokens"], d["prompt_lengths"]
        gens = [tokens[q, plen[q]:plen[q] + SAVED_TOKENS].tolist() for q in range(len(plen))]
        agree = []
        for q, g in enumerate(gens):
            seq = tokens[q, :plen[q] + len(g)].to(dev)[None]
            pick = model(seq).logits[0, plen[q] - 1:plen[q] - 1 + len(g)].argmax(-1).tolist()
            agree.append(sum(int(a == b) for a, b in zip(pick, g)))
        weights = None
        if "lm_head_check" in d:
            lc = d["lm_head_check"]
            fb = lc["first_block_rows"].float().to(dev)
            weights = {"rows_changed_during_run": len(lc["rows_changed"]),
                       "padding_rows_nonzero": len(lc["padding_rows_nonzero"]),
                       "first_block_rows_differing_from_model_files":
                           int((fb != w.view(TASKS, TASK_COLS, -1)[:, :BLOCK]).any(-1).sum())}
        out = {"run": run, "last_step_rows": rows, "output_layer_weights": weights,
               "requests_identical_to_first": sum(g == gens[0] for g in gens), "requests": len(gens),
               "agreement_with_pytorch_per_request": agree, "positions": len(gens[0])}
        with open(os.path.join(exp, "tables", run, "output_layer_dump_check.json"), "w") as f:
            json.dump(out, f, indent=2)
        worst = max(rows, key=lambda q: q["first_block_tasks_wrong"]) if rows else {}
        print(f"VERDICT {run}: requests identical {out['requests_identical_to_first']}/{len(gens)}; "
              f"agreement with PyTorch {agree}; last step rows {[q['row'] for q in rows]}, "
              f"first blocks wrong in {[q['first_block_tasks_wrong'] for q in rows]} tasks, "
              f"other blocks wrong {[q['other_blocks_values_wrong'] for q in rows]} values, "
              f"task maxima off {[q['task_maxima_not_matching_scores'] for q in rows]}; "
              f"fit residual {worst.get('stale_input_fit_residual')}, "
              f"cosine with dumped rows {worst.get('stale_input_cosine_with_dumped_rows')}; "
              f"first block equal to the sentinel {[q['first_block_equals_sentinel'] for q in rows]}; "
              f"output-layer weights {weights}", flush=True)
    if baseline is not None:
        load = lambda r: torch.load(os.path.join(exp, "traces", r, "output_layer_dump.pt"))
        b = load(baseline)
        with open(os.path.join(exp, "tables", "output_layer_probe_comparison.csv"), "w") as f:
            f.write(f"run,scores_identical_to_{baseline},maxima_identical,tokens_identical,"
                    "first_block_scores_differing,other_scores_differing\n")
            for run in runs:
                d = load(run)
                s, sb = d["tensors"]["argmax_in"], b["tensors"]["argmax_in"]
                diff = (s != sb).view(s.shape[0], TASKS, TASK_COLS)
                maxima = all(torch.equal(d["tensors"][k], b["tensors"][k])
                             for k in ("argmax_part_value", "argmax_part_index"))
                f.write(f"{run},{torch.equal(s, sb)},{maxima},{torch.equal(d['tokens'], b['tokens'])},"
                        f"{int(diff[:, :, :BLOCK].sum())},{int(diff[:, :, BLOCK:].sum())}\n")


if __name__ == "__main__":
    main()
