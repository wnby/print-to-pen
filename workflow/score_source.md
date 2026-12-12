# Does the print advantage depend on the model providing the scores?

## Status

This is an **exploratory** follow-up. The six initial encoders, three additional encoders, ConvNeXt and both Qwen phases are known. On Qwen, its own print margin outperforms its own blank margin. The historical print list recovers fewer failures than the historical blank list on both collections. The comparisons use different eligible pools and quotas. We write down this diagnostic during the first SmolVLM run, before examining any of its answers. The original shortlist, event rule and scoring remain fixed.

## Hold the outcome, pool and quota constant

Define target `t` by its blank-correct cases and its failures on handwriting in those cases. Give every source `s` the same eligible IDs, the same failures, and the same quota `ceil(N_t/5)` on a collection. This conditions on the target blank answers, so it cannot serve as an upfront choice for a completely new model. Rank by the source's margin on every eligible case, even if the source answered its own blank incorrectly. Use both orders' average signed margin for a decoder and the ensemble prompt for each encoder. Allocate any cutoff tie fractionally. Define the gain in percentage points as

```text
G(s,t) = 100 [ recall of failures on t using print scores from s
             - recall of failures on t using blank scores from s ].
```

Compute all ordered cells in both collections. Include every model with aligned full-scene scores on all three views under the main scoring conditions. These are the original six encoders, the additional three, ConvNeXt and the two decoders. The timing-only checkpoint lacks a full matching print pass and is excluded. Use the saved endpoints of the ten encoder grids, and require every primary diagonal to reproduce the original result and both decoder diagonals to agree with their within-model analyses.

## Comparisons

1. For the six initial targets, compare the mean of the six diagonal gains with the mean of the 30 ordered off-diagonal gains among those same six models. Average *gains*, with equal weight per directed cell. Report both estimates and the paired difference.
2. For each decoder separately compare its diagonal gain with the gain using the original six-encoder aggregate **on the very same target pool**. Filter the fixed orderings by the target's positive blank margin without changing the order of the surviving cases. Use the committed total ranks with the original hash tie order for the historical scores. Report both estimates and the paired difference.
3. Show every individual cell, including the reverse directions, remaining targets, and unfavorable results. Display the comparison changes by collection. Do not pool Qwen and SmolVLM.

Use the 4,000 word and 4,000 object cluster count vectors from the original analysis. Share a draw over all cells, recompute eligible counts and quotas and keep source scores fixed. Calculate 2.5th and 97.5th percentiles of paired differences, omitting a draw only for a contrast with undefined recall. Save the individual draws and number omitted. The intervals describe case-mix sensitivity on these fixed checkpoints. They are not a population test across models.

This is a descriptive check on the role of the score source. Querying a target on print costs extra. The comparison cannot identify training effects, diagnose a reading mechanism or show a deployment speedup.
