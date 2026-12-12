# Experiment completion register

**Status describes stored artifacts and checks.** Commit order records project history. Only the basic ranking protocol was fixed before looking at the original panel data. Later comparisons are labeled in their linked plans.

| Experiment | State | Scope | Plans and data |
|---|---|---|---|
| Primary ranking | DONE | Six checkpoints, two paired collections and two prompt conditions | [Plan](protocol.md), [inventory](../results/data.json), [ranking](../results/ranking.csv), [contrasts](../results/intervals.csv) |
| Implementation | DONE | Three OpenAI ViTs, four tower activation pairs, two precisions | [Plan](implementation_check.md), [rates](../results/activation.csv), [historical comparison](../results/reference_check.csv) |
| Dependencies | DONE | Leave-one-word, leave-one-object and crossed resampling | [Checks](../results/stress.csv) |
| Binary paths | DONE | Six original and three additional models at 32 opacities | [Plan](bisection.md), [paths](../results/grid_paths.csv), [cost](../results/grid_depth.csv), [contrasts](../results/grid_intervals.csv) |
| Single pilot | DONE | 256 draws per size per pool | [Plan](pilot.md), [means](../results/pilot.csv), [draws](../results/pilot_draws.csv) |
| Sampled split | DONE | Fixed roots and 256 pilots per setting | [Plan](pivot.md), [means](../results/split_pilot.csv), [draws](../results/split_draws.csv) |
| Direct B/32 checks | DONE | OpenAI CLIP B/32 on both collections | [First check](../results/live.json), [sampled split](../results/live_split.json) |
| Larger vocabulary | DONE | Six checkpoints, all scenes and correct-blank subsets | [Plan](vocabulary.md), [scores](../results/vocabulary_scores.csv) |
| Layout controls | DONE | Alternate cards, original and moved patches, matched references | [Cards](card.md), [patches](relocation.md), [card contrasts](../results/card_intervals.csv), [patch contrasts](../results/patch_intervals.csv) |
| MetaCLIP B/32 timing | DONE | 24 measured pairs plus two warm-up pairs | [Plan](timing.md), [recorded boundaries](timing_deviation.md), [measured pairs](../results/timing_pairs.csv) |
| Exact filter | DONE | Nine dense models, four sample sizes, 18,432 draws | [Plan](exact.md), [draws](../results/exact_draws.csv), [fixed roots](../results/exact_fixed.csv), [means](../results/exact_summary.csv) |
| Filter cost decomposition | DONE | Post hoc, using the same 18,432 draws | [Definitions](filter_accounting.md), [ledger](../results/filter_costs.csv), [calculation](../filter_costs.py) |

## Exact filter

The exploratory [plan](https://github.com/wnby/print-to-pen/commit/4d30f9d) and [results](https://github.com/wnby/print-to-pen/commit/e4e33e7) specify 18 pools, four sample sizes and 256 draws per combination. The selector received a binary callback. The grid was used to supply answers and independently compute the reference probabilities.

- Across [all draws](../results/exact_draws.csv) the maximum absolute probability error against full-first selection was 0. Each case comparison counts once per draw, including cases assigned zero. There were 19,642,368 such comparisons. Repeated appearances of the same scenes do not create new data.
- For `a=32`, [pool summaries](../results/exact_summary.csv) have `saved>0` in 14 of 18 rows. The four negative means are SigLIP and SigLIP 2 on SCAM, SigLIP 2 on RTA, and DataComp on SCAM. The very small positive value for SigLIP on RTA is included.
- Giving each checkpoint the same weight, for `a=32` the six-model mean costs are 2.04 and 2.56 queries per eligible case. The corresponding full-first costs are 2.30 and 2.99. The separate three-model means are 2.25 and 2.68 versus 2.50 and 3.08. Each mean includes the sample overhead and excludes the common blank query.
- [Independent checks](../verify_exact.py) reconstruct the query sets and minimum certificates with separate code. [Tests](../test_exact.py) also enumerate small instances, all completions for two binary levels, overshoot and undershoot, exact ties, and arbitrary paths. Every cost claim about the exact filter is based on a fixed table of responses. The sampled split in the timing experiment is a distinct policy.
