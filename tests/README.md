Tests that run on a CPU (no GPU, no model files): `python -m pytest tests/`.

| File | Tests |
|---|---|
| `test_analyze_task_graph.py` | `scripts/analysis/analyze_task_graph.py` on a small synthetic task graph |
| `test_burstgpt_replay.py` | the BurstGPT conversion (`scripts/analysis/burstgpt_to_qwen.py`), the KV policy simulator of `scripts/experiments/replay_burstgpt.py`, and its check against MPK's KV page log |
| `test_compare_baselines.py` | the tables of `scripts/analysis/compare_baselines.py` on synthetic run folders |
