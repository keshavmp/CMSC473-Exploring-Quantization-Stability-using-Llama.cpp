# Findings

Quantization makes language models easier to run locally by storing their weights and cached values at lower precision. We used `llama.cpp` to study how weight compression affects model quality, whether calibration examples help preserve it, and which layers are most sensitive to compression.

## 1. The cost of lower-precision weights depends on the task

We compared six weight presets from Q2 to Q8 across Llama, Gemma, and Qwen. Q4 cut model file sizes by **67–72%** across the three checkpoints. For Llama 3.2 1B, the file shrank from **2,365 MiB to 671 MiB**, while accuracy on 1,000 GSM8K math questions fell from **20.2% to 15.8%**. At Q2, math and instruction-following scores fell more sharply than sentence-completion scores on average.

![Average scores across Llama, Gemma, and Qwen. Math and instruction following decline more sharply at Q2 than sentence completion.](../media/weight-accuracy-by-task.png)

In a separate Llama test, we held the cache at full precision and varied weight precision and input length. On a task that asked the model to retrieve the right value among similar keys, Q4 fell **5 percentage points behind BF16 at 4K tokens** and **40 points behind at 32K**. The 32K result comes from ten questions.

[Original Llama sweep](../results/weight_quantization/Pure_Sweep/summary.csv) · [Three-model sweep](../results/weight_quantization/family_sweep_analysis/FINDINGS.md) · [Long-input weight study](../results/weight_quantization/Llama_Long_Context/findings/LONG_CONTEXT_FINDINGS.md)

## 2. The importance matrix helped on math and missed the most sensitive block

The importance matrix (imatrix) measures how active different parts of the model are on example prompts. `llama.cpp` uses those measurements to guide how it rounds the weights during quantization.

### Which blocks were most sensitive?

We lowered the weight precision of one Llama block at a time and measured how much the model’s next-token probabilities changed. **Block 1** caused the largest change at Q2, Q4, and Q6. Several other blocks had higher imatrix-based error scores.

![Imatrix-based error versus measured prediction changes at Q2, Q4, and Q6. Block 1 is highlighted in red.](../media/imatrix-vs-block-sensitivity.png)

### Did calibration improve accuracy?

We compared versions of the same Llama checkpoint compressed with and without an imatrix using the same Q3_K_M preset. With math examples as calibration data, GSM8K accuracy rose from **14.5% to 19.9%**, a gain of **5.4 percentage points**. Results varied by benchmark and calibration data.

[Block sensitivity measurements](../results/weight_sensitivity/Block_Sensitivity_Differences/block_sensitivity.csv) · [Calibration scores](../results/imatrix%20recovery/imatrix_recovery_tables/benchmark_by_task.csv)

## 3. Weights and the KV cache are sensitive in different layers

The KV cache stores keys and values from earlier tokens so the model can reuse them as it generates a response. We lowered the precision of keys or values one layer at a time and compared the changes in next-token probabilities with those from weight compression. The most sensitive layers **only partly overlapped**. Block 1 stood out for weight compression, while layer 3 was among the most sensitive for key-cache compression.

![Q4 sensitivity by layer for weights and the key and value caches. Red marks larger-than-average prediction changes within each column.](../media/weight-vs-kv-sensitivity.png)

In a separate whole-cache test with weights held fixed, the **F16 and Q8_0 caches scored 98%** on single-fact retrieval at 16K tokens. The **Q4_0 cache scored 90%**. Each setting used 50 questions.

[Layer rankings](../results/kv_layer_sensitivity/task31_kv_layer_sensitivity/aggregated/layer_rankings.csv) · [Weight and cache comparison](../results/analysis/task35_weight_kv_comparison/comparison_statistics.csv) · [Whole-cache retrieval results](../results/kv_cache/task15_long_context_results/statistics/task15_long_context_summary.csv)

## Scope and verification

The weight sweep covered three small checkpoints. The long-input, calibration, and layer sensitivity experiments focused on Llama 3.2 1B, so the layer rankings apply to that checkpoint under the tested settings.
