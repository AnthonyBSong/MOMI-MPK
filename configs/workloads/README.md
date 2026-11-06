Inference workloads: request counts, prompt lengths, generated tokens, and samples of real traffic.

| Config | What it runs |
|---|---|
| `week1_baseline.json` | the week-1 GPU baseline: one request with the demo prompt, PyTorch path and MPK, three models |
| `burstgpt_qwen.json` | BurstGPT replays: vLLM and SGLang on the GPU, MPK's KV policy in the CPU simulator, and the real MPK KV page log runs that check the simulator (data/burstgpt/README.md) |
