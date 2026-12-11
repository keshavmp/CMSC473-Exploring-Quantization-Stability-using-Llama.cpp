# Findings

## Smaller weights can change the answers

In the original Llama 3.2 1B sweep, the 16-bit model (BF16) took about
2,365 MiB. The Q4 version took 671 MiB, a **72% reduction**. On the same
1,000 GSM8K math questions, its score fell from **20.2% to 15.8%**. In the
three-model sweep below, math and instruction-following scores fell more
sharply at the lowest precision than sentence-completion scores did.
[Original Llama sweep](../results/weight_quantization/Pure_Sweep/summary.csv) · [Three-model findings](../results/weight_quantization/family_sweep_analysis/FINDINGS.md)

![Mean scores across the three model families. Math and instruction-following scores fall sharply at Q2.](../media/weight-accuracy-by-task.png)

## Example prompts can help guide compression

An **importance matrix** (imatrix) uses example prompts to guide how
`llama.cpp` rounds the weights. In a separate Llama test using the Q3_K_M
recipe, math examples raised the GSM8K score from **14.5% to 19.9%** at
the same precision. We also tested whether the imatrix could tell us which
weight blocks to protect. In the chart, the red dot is **block 1**.
Compressing it changed the model's predictions the most at Q2, Q4, and Q6.
Other blocks had higher imatrix-based error scores.
[Calibration scores](../results/imatrix%20recovery/imatrix_recovery_tables/benchmark_by_task.csv) · [Block measurements](../results/weight_sensitivity/Block_Sensitivity_Differences/block_sensitivity.csv)

![Imatrix-based error versus measured prediction changes at Q2, Q4, and Q6. Block 1 is highlighted in red and has the largest measured change in all three panels.](../media/imatrix-vs-block-sensitivity.png)

## Long inputs can expose differences in the KV cache

We asked the same Llama model to find information in inputs of different
lengths. At about 16,000 tokens, the **F16 and Q8_0 caches scored 98%** and
the **Q4_0 cache scored 90%** on 50 retrieval questions per setting. This
study changed cache precision while keeping the weights fixed. In a
separate study that varied weight precision, the gap between BF16 and
Q4 widened with input length on one retrieval task.
[Cache results](../results/kv_cache/task15_long_context_results/statistics/task15_long_context_summary.csv) · [Long-input weight findings](../results/weight_quantization/Llama_Long_Context/findings/LONG_CONTEXT_FINDINGS.md)

![Line chart of retrieval scores at 4K, 8K, and 16K tokens for F16, Q8_0, and Q4_0. At 16K, F16 and Q8_0 score 98%, and Q4_0 scores 90%.](../media/kv-cache-retrieval.png)

## Sensitive layers depend on what we compress

The layer-by-layer tests found that the most sensitive weight blocks and
KV-cache layers only partly overlapped. In the heatmap, red marks layers
whose next-token predictions changed more than the average for that
column. Each column is a different workload and compression target.
[Layer rankings](../results/kv_layer_sensitivity/task31_kv_layer_sensitivity/aggregated/layer_rankings.csv) · [Weight and KV comparison](../results/analysis/task35_weight_kv_comparison/comparison_statistics.csv)

![Q4 sensitivity heatmap for weights and the key and value caches. The layers with the largest prediction changes differ across columns.](../media/weight-vs-kv-sensitivity.png)

## Saved data and verification

Use the [raw pure sweep](../results/weight_quantization/Pure_Sweep/) and
[published summary tables](../results/weight_quantization/published/README.md).
Verify existing tables with `python -m src.analysis.published_results`.

The imatrix exporter and weight reconstruction command create the numerical
inputs for local analyses. See the [repository guide](../README.md) for setup.
