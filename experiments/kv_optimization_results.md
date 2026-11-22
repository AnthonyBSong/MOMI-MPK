# MPK KV-Cache Memory Optimization Results

## Configuration

- Model: Qwen/Qwen3-0.6B
- GPU: NVIDIA A100 40GB
- World size: 1
- Prompt length: 39 tokens
- Generation length: 128 tokens
- Maximum sequence length: 167
- Maximum batched requests: 1
- Maximum batched tokens: 8
- Repetitions: 5 per configuration

## Results

| KV Pages | Page Size (tokens) | GPU Memory (GiB) | Mean Latency (ms/token) |
|---|---|---|---|
| 16 | 4096 | 9.7950 | 1.75193 |
| 1 | 4096 | 3.2325 | 1.74966 |
| 1 | 256 | 2.8223 | 1.75279 |
| 2 | 128 | 2.8223 | 1.75217 |

## Findings

### Demand-Sized KV Pool

Reducing the number of reserved KV pages from 16 to 1,
while retaining a 4096-token page size, reduced GPU memory
from 9.7950 GiB to 3.2325 GiB.

### Workload-Appropriate KV Page Size

Reducing the page size from 4096 to 256 tokens with one
reserved page reduced GPU memory further to 2.8223 GiB.

A configuration with two 128-token pages produced the
same measured GPU memory usage.

### Overall Improvement

The best configurations reduced post-inference GPU memory
from 9.7950 GiB to 2.8223 GiB, approximately 71.2%.

Mean per-token latency remained around 1.75 ms across
all four configurations.

## Correctness

Optimized runs matched the reference's first 100 saved
generated tokens in the tested comparisons.

One baseline repetition exhibited token divergence,
so complete determinism was not established.

## Limitations

- Results are specific to Qwen3-0.6B and this workload.
- Only the first 100 of 128 generated tokens were saved.
- Memory measurements represent whole-device GPU usage
  after inference rather than peak initialization memory.
- Smaller KV configurations must still provide sufficient
  capacity for the target workload.
