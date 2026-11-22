# MPK Original Projection Weight Release Results

## Configuration

- Model: Qwen/Qwen3-0.6B
- GPU: NVIDIA A100 40GB
- World size: 1
- Prompt length: 39 tokens
- Generation length: 128 tokens
- KV page size: 256 tokens
- Maximum KV pages: 1
- Maximum batched requests: 1
- Maximum batched tokens: 8
- Original projection weights released after MPK initialization
- PyTorch allocator: expandable_segments:True

## Optimization

After MPK initializes shuffled QKV and gate/up projection
representations, release the original projection parameters.

- Parameters released: 140
- Original tensor storage released: 560 MiB

## Memory Results

| Metric | Standard allocator + release | Expandable allocator + release |
|---|---:|---:|
| PyTorch allocated | 0.9075 GiB | 0.9075 GiB |
| PyTorch reserved | 1.7402 GiB | 1.5254 GiB |
| GPU memory after inference | 2.8223 GiB | 2.6075 GiB |

Physical GPU memory reduction: 220 MiB (7.61%).

## Five-Run Validation

| Run | Latency (ms/token) | GPU Memory (GiB) | Tokens Match |
|---|---:|---:|---|
| 1 | 1.7546 | 2.6075 | Yes |
| 2 | 1.7540 | 2.6075 | Yes |
| 3 | 1.7541 | 2.6075 | Yes |
| 4 | 1.7540 | 2.6075 | Yes |
| 5 | 1.7585 | 2.6075 | Yes |

Mean latency: 1.7550 ms/token
Sample standard deviation: 0.0020 ms/token

All five runs matched the 100 saved generated tokens
from the reference output.

## Findings

The standard PyTorch allocator retained the freed weight
storage in partially occupied segments, preventing a decrease
in overall GPU memory usage.

Using expandable segments allowed 220 MiB to be returned
to CUDA after the original projection weights were released.

The optimization preserved the tested output tokens and
achieved comparable per-token inference latency.

## Limitations

- Results are from one model and one inference workload.
- Only 100 of the 128 generated tokens were saved and compared.
- The measured GPU memory reduction is post-inference,
  not a reduction in peak initialization memory.
- The standard-allocator comparison has not yet been repeated
  five times.
- A control using expandable segments without weight release
  is still needed to isolate the contributions.
