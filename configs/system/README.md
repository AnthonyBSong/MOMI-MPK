System settings for MPK and the systems it is compared with: tokens and requests per step, KV page and pool size,
and checks of MPK on the A100. Run any of them with `scripts/experiments/run_config.py <config>`; each file's
`description` field says what it measures.

| Config | What it runs |
|---|---|
| `tensor_guids.json` | MPK once, recording its tensor guid-to-name list for the per-tensor table (week 1) |
| `tokens_per_step_sweep.json` | MPK's task graphs and buffer sizes at 64 and 512 tokens per step (week 1) |
| `split_kv.json` | the size of the split-KV attention scratch buffers (week 1) |
| `baseline_mpk_protocol.json` | MPK under the shared baseline protocol, 1 and 8 requests |
| `baseline_pytorch.json` | the PyTorch ladder: eager, fusion only, CUDA graph only, both |
| `baseline_pytorch_profile.json` | the same PyTorch modes again under the profiler |
| `baseline_vllm.json`, `baseline_sglang.json` | vLLM and SGLang under the protocol: as shipped, with MPK's KV pool size, without CUDA graphs |
| `mpk_batch_probe.json` | which batched MPK configurations crash on the A100 without the driver's fix |
| `mpk_batch_fix.json` | 1, 2 and 8 requests with the driver's attention parameter fix, all three models |
| `mpk_output_layer_probe.json` | the output-layer probes: 8 identical requests, each run with one MPK header patch |
