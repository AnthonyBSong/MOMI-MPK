"""Check MPK's generated tokens against the PyTorch model, to locate wrong output-layer scores.

Requires: the Limo env (torch, transformers), the model files, no GPU (runs on CPU in bfloat16). Usage:
    python check_output_layer.py <experiments/<model>_<MMDDYY>>
Reads tables/pt_eager/output.json (prompt token ids), tables/mpk_proto_128tok/output.json (MPK, one request) and
tables/fix_b8_128tok/output.json (MPK, 8 identical requests, token_ids_per_request). Writes
tables/output_layer_check/:
  agreement.csv     per request: positions (of the saved tokens) where MPK's token equals the PyTorch model's best
                    token, when nothing is excluded, when token ids 0-63 are excluded, when the first 64 columns of
                    every one of MPK's 96 output-layer tasks (1,600 columns each) are excluded, and when only those of
                    tasks 2 to 96 are; plus how many of MPK's tokens fall in a first-64-column block.
  divergence.json   the first position where the second request leaves the single-request tokens: both tokens,
                    their score difference in bfloat16 and float32, and PyTorch's choice when the prompt is filled
                    in the chunk sizes the second request gets (1, 7, 7, 7, 7, 7, 3) instead of all at once.
Each request's own MPK tokens are fed to the PyTorch model (teacher forcing), so every position is judged in the
context MPK actually had.
"""
import csv
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, DynamicCache

TASK_COLS, BLOCK = 1600, 64          # MPK output layer on the A100: 96 tasks x 1,600 columns, 64-column blocks


def main():
    exp = sys.argv[1]
    t = os.path.join(exp, "tables")
    model_name = "Qwen/" + os.path.basename(os.path.normpath(exp)).split("_")[0]
    prompt = json.load(open(os.path.join(t, "pt_eager", "output.json")))["prompt_token_ids"]
    single = json.load(open(os.path.join(t, "mpk_proto_128tok", "output.json")))["token_ids"]
    batch = json.load(open(os.path.join(t, "fix_b8_128tok", "output.json")))["token_ids_per_request"]
    torch.set_grad_enabled(False)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).eval()
    ids = torch.arange(model.config.vocab_size)
    first_block = (ids % TASK_COLS) < BLOCK
    masks = {"nothing": torch.zeros_like(first_block), "ids_0_63": ids < BLOCK,
             "first_64_of_every_task": first_block, "first_64_of_tasks_2_96": first_block & (ids >= TASK_COLS)}

    def scores(gen):
        return model(torch.tensor([prompt + gen])).logits[0, len(prompt) - 1:len(prompt) - 1 + len(gen)].float()

    out_dir = os.path.join(t, "output_layer_check")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for label, gen in [("single request", single)] + [(f"request {r + 1} of 8", g) for r, g in enumerate(batch)]:
        lg = scores(gen)
        row = {"run": label, "positions": len(gen)}
        for name, mk in masks.items():
            pick = lg.masked_fill(mk, float("-inf")).argmax(-1)
            row["agree_excluding_" + name] = sum(int(p) == g for p, g in zip(pick, gen))
        row["mpk_tokens_in_a_first_block"] = sum(1 for g in gen if g % TASK_COLS < BLOCK)
        rows.append(row)
        print(row)
    with open(os.path.join(out_dir, "agreement.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    k = next(i for i, (a, b) in enumerate(zip(single, batch[1])) if a != b)
    div = {"position": k, "single_request_token": single[k], "second_request_token": batch[1][k]}
    seq = prompt + single[:k]
    for dtype in (torch.bfloat16, torch.float32):
        lg = model.to(dtype)(torch.tensor([seq])).logits[0, -1].float()
        div[f"score_difference_{str(dtype)[6:]}"] = round(float(lg[single[k]] - lg[batch[1][k]]), 3)
    model = model.to(torch.bfloat16)
    for name, chunks in (("all_at_once", [len(prompt)]), ("second_request_chunks", [1, 7, 7, 7, 7, 7, 3])):
        cache, pos = DynamicCache(), 0
        for c in chunks + [len(seq) - sum(chunks)]:
            if c == 0:
                continue
            lg = model(torch.tensor([seq[pos:pos + c]]), past_key_values=cache, use_cache=True,
                       cache_position=torch.arange(pos, pos + c)).logits[0, -1].float()
            pos += c
        div[f"pytorch_choice_prompt_{name}"] = int(lg.argmax())
    print(div)
    with open(os.path.join(out_dir, "divergence.json"), "w") as f:
        json.dump(div, f, indent=2)


if __name__ == "__main__":
    main()
