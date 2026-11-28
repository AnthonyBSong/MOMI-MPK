
# Week 3 Progress Report: MPK GPU Memory Optimization

**Project:** Memory Utilization Analysis and Optimization of Mirage Persistent Kernel (MPK)  
**Hardware:** NVIDIA A100 40 GB GPU (NERSC Perlmutter)  
**Model:** Qwen3-0.6B

## 1. Overview

During Week 3, we investigated two sources of GPU memory inefficiency in Mirage Persistent Kernel (MPK): oversized KV-cache allocations and redundant model-weight storage. Our objective was to reduce GPU memory consumption while preserving inference correctness and maintaining comparable per-token latency.

We implemented and evaluated two optimization approaches:

1. **Workload-appropriate KV-cache sizing:** Reduce the number and size of allocated KV pages based on the actual workload requirements.
2. **Release redundant model weights:** Free original QKV and MLP gate/up projection weights after MPK initializes its shuffled weight representations.

Our experiments demonstrated a **71.2% reduction in post-inference GPU memory usage** through KV-cache configuration improvements relative to the original 16-page configuration. Additionally, releasing redundant projection weights with PyTorch's expandable-segments allocator reduced post-inference GPU memory by a further **220 MiB (7.61%)**, with comparable inference latency and matching saved output tokens.

## 2. Optimization 1: KV-Cache Page and Pool Sizing

### Motivation

MPK allocates a KV-cache pool consisting of a configurable number of pages, each with a fixed token capacity. The original configuration reserved 16 pages containing 4096 tokens each, substantially exceeding the capacity required for our small-sequence workload.

This leads to memory waste because allocated KV-cache capacity is much larger than the memory needed for active requests.

We hypothesized that reducing the number of pages and selecting smaller page sizes would significantly decrease GPU memory consumption without substantially affecting inference latency.

### Experimental Setup

We evaluated four KV-cache configurations using Qwen3-0.6B on one NVIDIA A100 GPU.

The workload consisted of a 39-token prompt followed by 128 generated tokens, with a maximum sequence length of 167 tokens. We used one active request, a maximum of eight batched tokens, and greedy decoding. Each configuration was tested five times.

We measured whole-device GPU memory usage after inference, per-token latency, and saved output-token consistency.

### Results

| KV pages | Page size (tokens) | GPU memory (GiB) | Mean latency (ms/token) |
|---|---:|---:|---:|
| 16 | 4096 | 9.7950 | 1.75193 |
| 1 | 4096 | 3.2325 | 1.74966 |
| 1 | 256 | 2.8223 | 1.75279 |
| 2 | 128 | 2.8223 | 1.75217 |

![Bar chart of post-inference GPU memory for four KV-cache configurations](../../figures/week3/kv_gpu_memory_bar.png)

*Figure 1. Post-inference GPU memory for four KV-cache configurations. The best configurations reduced memory from 9.7950 GiB to 2.8223 GiB.*

Reducing the number of pages from 16 to 1 while retaining a 4096-token page size lowered GPU memory usage from 9.7950 GiB to 3.2325 GiB.

Further reducing the page size from 4096 to 256 tokens lowered memory usage to 2.8223 GiB. A configuration with two 128-token pages produced the same measured GPU memory usage.

Overall, the best configurations achieved a **71.2% reduction in post-inference GPU memory usage** relative to the original configuration.

Despite these significant memory reductions, average per-token latency remained close to 1.75 ms across all configurations.

![Mean per-token inference latency across KV configurations](../../figures/week3/kv_latency_comparison.png)

*Figure 2. Mean per-token latency remained comparable across the four KV-cache configurations.*

### Interpretation

These results indicate that oversized KV-cache allocations are a major source of GPU memory inefficiency for small workloads.

The substantial reduction from 16 to 1 page demonstrates the importance of sizing the KV pool according to the expected concurrent workload demand. The additional reduction achieved through smaller pages suggests that page granularity also contributes to memory waste.

For this workload, both the 1 × 256 and 2 × 128 configurations provided sufficient token capacity with much lower memory consumption.

The results support workload-aware KV-cache allocation rather than relying on a large fixed-size pool. However, configurations must still reserve sufficient capacity for the expected number of concurrent requests and their sequence lengths.

## 3. Optimization 2: Releasing Redundant Projection Weights

### Motivation

During MPK initialization, the original QKV and MLP gate/up projection weights are transformed into shuffled representations used by the persistent kernel.

However, the original PyTorch parameters remain allocated in GPU memory even after the shuffled copies have been initialized.

This results in redundant storage: both the original projection weights and the shuffled representations occupy GPU memory, although the persistent kernel uses the shuffled representations for the corresponding computations.

We hypothesized that releasing the original parameters after successful MPK initialization could reduce memory usage without affecting inference.

### Implementation

We added an optional `--release-original-weights` flag to the Qwen3 experiment driver.

After MPK compilation and initialization, the release function identifies the following five original projection parameters in each decoder layer:

- Attention query projection (`q_proj`)
- Attention key projection (`k_proj`)
- Attention value projection (`v_proj`)
- MLP gate projection (`gate_proj`)
- MLP up projection (`up_proj`)

For Qwen3-0.6B, this corresponds to **140 original parameters across 28 decoder layers**.

The implementation verifies that the targeted parameters correspond to MPK's registered inputs. It then replaces the original PyTorch parameters with empty meta-device parameters, removes MPK's Python references to the originals, performs garbage collection, and attempts to release cached CUDA memory.

The release occurs only after MPK initialization, when the shuffled representations have been materialized.

The original PyTorch model cannot be used for ordinary forward inference after this operation. The optimization is therefore intended for the tested MPK execution path.

### Initial Results

The first experiment successfully released 560 MiB of original parameter storage.

| Metric | Before release | After release |
|---|---:|---:|
| Active PyTorch memory | 1,489 MiB | 929 MiB |
| PyTorch reserved memory | 1,782 MiB | 1,782 MiB |
| Total GPU memory | 2.8028 GiB | 2.8028 GiB |

Although live PyTorch allocations decreased by 560 MiB, total GPU memory usage remained unchanged.

This suggested that the released allocations were still held inside PyTorch's CUDA caching allocator rather than being returned to CUDA.

## 4. Investigating CUDA Allocator Fragmentation

To understand why the original weight-release experiment did not decrease total GPU memory usage, we collected PyTorch memory summaries and an allocator snapshot.

### Memory Snapshot Findings

After releasing the original projection weights, the snapshot showed approximately **852.7 MiB of inactive memory** remaining inside reserved allocator segments.

Two segments accounted for most of this unused storage:

| Segment | Total size | Active memory | Inactive memory |
|---|---:|---:|---:|
| Segment 2 | 1,134 MiB | 576.8 MiB | 557.2 MiB |
| Segment 4 | 298 MiB | 16.1 MiB | 281.9 MiB |

Segment 2 contained a 296.75 MiB active allocation, consistent with the model's tied embedding weight, alongside other active allocations.

Segment 4 retained only approximately 16 MiB of active memory, but still occupied a 298 MiB allocator segment.

These observations explain why `torch.cuda.empty_cache()` did not reduce reserved memory. The freed blocks were located within segments that still contained active allocations, preventing the standard allocator from releasing those segments.

![GPU memory composition after weight release with standard and expandable allocators](../../figures/week3/weight_release_memory_composition.png)

*Figure 3. After weight release, active PyTorch allocations were the same for both allocators, but expandable segments reduced reserved-but-inactive memory.*

### Expandable-Segments Experiment

We tested PyTorch's experimental expandable-segments allocator by setting:

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

This allocator configuration can release unused physical memory pages more flexibly.

With expandable segments enabled, freeing the same 140 original projection parameters reduced both PyTorch-reserved memory and total GPU memory consumption.

| Metric | Standard allocator + release | Expandable segments + release |
|---|---:|---:|
| PyTorch allocated after inference | 0.9075 GiB | 0.9075 GiB |
| PyTorch reserved after inference | 1.7402 GiB | 1.5254 GiB |
| Total GPU memory after inference | 2.8223 GiB | 2.6075 GiB |

The expandable-segments configuration returned approximately **220 MiB of GPU memory to CUDA**, reducing post-inference device memory usage by **7.61%** compared with the standard-allocator weight-release configuration.

![Post-inference GPU memory after weight release using standard and expandable PyTorch allocators](../../figures/week3/weight_release_gpu_memory_bar.png)

*Figure 4. Expandable segments lowered post-inference GPU memory from 2.8223 GiB to 2.6075 GiB after original-weight release.*

These findings demonstrate that freeing redundant PyTorch tensors does not necessarily translate into lower total GPU memory consumption. The allocator's ability to reclaim the freed storage is also important.

## 5. Correctness and Performance Validation

To evaluate the stability of the optimized configuration, we repeated the weight-release experiment with expandable segments five times.

Each run used the same Qwen3-0.6B model, prompt, generation length, and KV-cache configuration (one 256-token page).

### Five-Run Results

| Run | Latency (ms/token) | GPU memory (GiB) | Saved tokens match |
|---|---:|---:|---|
| 1 | 1.7546 | 2.6075 | Yes |
| 2 | 1.7540 | 2.6075 | Yes |
| 3 | 1.7541 | 2.6075 | Yes |
| 4 | 1.7540 | 2.6075 | Yes |
| 5 | 1.7585 | 2.6075 | Yes |

**Summary:**

- Mean latency: **1.7550 ms/token**
- Latency standard deviation: **0.0020 ms/token**
- Mean post-inference GPU memory: **2.6075 GiB**
- Saved-token correctness: **5/5 runs matched the reference**

For comparison, the reference configuration recorded approximately 1.7533 ms/token in one run.

The latency difference was small, approximately 0.1%, suggesting that the optimization preserved comparable inference performance under the tested workload.

All five optimized runs matched the first 100 saved generated tokens from the reference output.

![Per-token latency over five repeated optimized runs](../../figures/week3/weight_release_repeat_latency.png)

*Figure 5. Per-token latency remained consistent across five independent optimized runs (mean 1.7550 ms/token; sample standard deviation 0.0020 ms/token).*

## 6. Key Findings

Our Week 3 experiments produced three main findings.

**First, KV-cache capacity has a substantial impact on overall GPU memory utilization.** Reducing oversized KV-page and pool allocations lowered post-inference GPU memory usage from 9.7950 GiB to 2.8223 GiB, a 71.2% reduction, without a substantial change in per-token latency.

**Second, MPK retains redundant original projection parameters after creating shuffled representations.** We successfully released 140 original QKV and gate/up projection parameters, reducing live PyTorch allocations by 560 MiB.

**Third, CUDA allocator behavior determines whether freed tensor storage translates into lower device memory usage.** With the standard allocator, fragmentation prevented the 560 MiB reduction in live allocations from reducing overall GPU usage. Enabling expandable segments reclaimed 220 MiB, lowering post-inference GPU memory to 2.6075 GiB.

Together, the two optimization approaches reduced post-inference GPU memory usage from 9.7950 GiB in the original large-KV configuration to 2.6075 GiB in the combined small-KV, weight-release, expandable-segments configuration. This represents an overall reduction of approximately **73.4%** across the tested configurations.

## 7. Limitations

Several limitations remain.

**Workload coverage.** Our experiments focused on Qwen3-0.6B with one active request and a relatively short sequence. The results may differ for larger models, longer sequences, and higher-concurrency workloads.

**Correctness validation.** We compared the first 100 saved generated tokens, rather than all 128 generated tokens. One earlier baseline repetition also exhibited token divergence, so complete determinism has not been established.

**Peak memory.** The reported GPU memory reductions were measured after inference. The original weights must still be available during MPK initialization, so releasing them afterward does not reduce the observed peak memory during initialization.

**Allocator comparison.** We have not yet evaluated expandable segments without original-weight release. Therefore, additional testing is needed to isolate the effects of allocator configuration and weight release.

**Performance variation.** Although five optimized runs showed consistent latency, the standard-allocator configuration has not yet been evaluated with the same number of repetitions for a fully controlled comparison.

## 8. Next Steps

Our next priority is to evaluate whether the observed memory improvements generalize beyond the single-request Qwen3-0.6B workload.

Planned work includes:

1. **Establish controlled baselines.** Compare expandable segments with and without original-weight release, and repeat the standard-allocator baseline to evaluate latency overhead more reliably.

2. **Evaluate different workloads.** Test longer sequences, additional active requests, and larger KV-cache requirements to determine how workload characteristics affect memory savings.

3. **Investigate earlier memory reclamation.** Explore whether original projection weights can be isolated in more independently releasable allocations, potentially allowing more of the 560 MiB to be returned to CUDA.

4. **Integrate findings into the final evaluation.** Document memory savings, latency tradeoffs, correctness checks, and implementation limitations for the project's final report and poster.

## 9. Conclusion

During Week 3, we implemented and validated two complementary MPK memory optimizations: workload-appropriate KV-cache allocation and redundant projection-weight release.

The KV-cache experiments demonstrated that adjusting pool capacity and page size to actual workload requirements can eliminate substantial GPU memory waste. The weight-release experiments identified another source of redundancy and showed that allocator fragmentation can prevent freed tensor storage from reducing physical GPU memory consumption.

By combining smaller KV-cache allocations with original-weight release and PyTorch expandable segments, we reduced post-inference GPU memory usage from 9.7950 GiB to 2.6075 GiB for the tested workload, while maintaining comparable per-token latency and preserving the saved generated outputs.

These findings suggest that optimizing MPK memory utilization requires considering both **what memory is allocated** and **how that memory is managed and reclaimed**.
