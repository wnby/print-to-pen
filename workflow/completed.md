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
| Cell permutations | DONE | Six models, 2,162 scenes, four conditions and 51,888 scores | [Plan](letters.md), [all scores by method](../results/letter_scores.csv), [intervals](../results/letter_intervals.csv), [palindromes](../results/letter_palindromes.csv) |
| MetaCLIP B/32 timing | DONE | 24 measured pairs plus two warm-up pairs | [Plan](timing.md), [recorded boundaries](timing_deviation.md), [measured pairs](../results/timing_pairs.csv) |
| Panel timing | DONE | 216 measured pairs and 18 warm-up pairs across the original nine checkpoints | [Design](panel_timing.md), [pool statistics](../results/timing_pools.csv), [trials](../results/timing_trials.csv) |
| Fresh-rank timing | DONE | Separate MetaCLIP B/32 repeat, 24 measured pairs and two warm-up pairs | [Correction](timing_deviation.md), [run records](../results/timing/recomputed/timing_runs.csv), [comparison](../timing_panel.py) |
| Different encoder | DONE | ConvNeXt-Base CLIP, both collections, on-demand selection followed by 512 draws on measured grids | [Plan](confirmation.md), [direct results](../results/confirmation_live.csv), [summaries](../results/confirmation_summary.csv), [intervals](../results/confirmation_intervals.csv) |
| Exact filter | DONE | Nine dense models, four sample sizes, 18,432 draws | [Plan](exact.md), [draws](../results/exact_draws.csv), [fixed roots](../results/exact_fixed.csv), [means](../results/exact_summary.csv) |
| Filter cost decomposition | DONE | Post hoc, using the same 18,432 draws | [Definitions](filter_accounting.md), [ledger](../results/filter_costs.csv), [calculation](../filter_costs.py) |
| Flag-compatible ordering | DONE | Six checkpoints, two collections, every integer quota | [Question](ordering.md), [counts](../results/ordering.csv), [limits](../results/ordering_curve.csv) |
| Matched two-probe pilot | DONE | Five policies on the same 5,120 samples across 20 pools | [Plan](pilot_pair.md), [contrasts](../results/pilot_pair.csv), [25,600 records](../results/pilot_pair_draws.csv.gz), [verification](../verify_pilot_pair.py) |
| Two-probe comparison | DONE | 1,024 fixed settings per pool, including 32 single opacities | [Question](two_rounds.md), [all settings](../results/two_round_rules.csv), [cost certificates](../results/two_rounds.csv) |
| Qwen decoder | DONE | Five historical orderings and four within-model rules on 2,162 scenes, two option orders, 12,972 prompts | [Plan](handoff.md), [initial release](../results/vl_screen_yield.csv), [remainder](../results/vl_remainder.csv.gz), [scores](../results/vl_scores.csv), [intervals](../results/vl_intervals.csv), [diagnostics](../results/vl_quality.csv) |
| CPU replication | DONE | B/32 on all SCAM endpoints, plus the illustrated paths. A separate input check covers both collections. | [Plan](opening.md), [measurements](../results/opening_cpu.csv.gz), [check](../verify_opening.py), [archive check](../verify_archives.py) |
| SmolVLM decoder | DONE | Same five advance lists. Two orders on all three views plus an alternate pair of answer tokens. | [Design](smol.md), [screen](../results/smol_screen_yield.csv), [remainder](../results/smol_remainder.csv.gz), [rankings](../results/smol_scores.csv), [tokens](../results/smol_tokens.csv), [intervals](../results/smol_intervals.csv) |
| Both option orders | DONE | Strict signs and cross-decoder overlap on the original pools and lists | [Design](order_stability.md), [counts](../results/stability_cells.csv), [scores](../results/stability_scores.csv), [intervals](../results/stability_intervals.csv) |
| Source change | DONE | Fixed target eligibility, twelve scoring models in both directions, two collections | [Design](score_source.md), [matrix](../results/score_source.csv), [contrasts](../results/score_source_intervals.csv), [draws](../results/score_source_draws.csv.gz) |
| Review cost | DONE | 40%, 60%, 80% and full print coverage versus more blank-ranked reviews at equal spend. Prices are hypothetical. | [Plan](review_cost.md), [policies](../results/review_coverage.csv), [prices](../results/review_prices.csv), [draws](../results/review_draws.csv.gz), [intervals](../results/review_intervals.csv), [independent calculation](../verify_review.py) |
| Greedy answer prefixes | DONE | Initial option, tie and continuation check on all blank and handwritten prompts for both decoders | [Design](prefixes.md), [transcripts](../results/prefix_calls.csv.gz), [outcomes](../results/prefix_outcomes.csv.gz), [choices](../results/prefix_choices.csv), [list scores](../results/prefix_scores.csv), [intervals](../results/prefix_intervals.csv) |
| Expanded audit | DONE | Reconstructed image inputs, pilot paths and resamples | [Input check](../verify_inputs.py), [sample check](../verify_search.py), [interval check](../verify_resamples.py) |

## Exact filter

The exploratory [plan](https://github.com/wnby/print-to-pen/commit/4d30f9d) and [results](https://github.com/wnby/print-to-pen/commit/e4e33e7) specify 18 pools, four sample sizes and 256 draws per combination. The selector received a binary callback. The grid was used to supply answers and independently compute the reference probabilities.

- Across [all draws](../results/exact_draws.csv) the maximum absolute probability error against full-first selection was 0. Each case comparison counts once per draw, including cases assigned zero. There were 19,642,368 such comparisons. Repeated appearances of the same scenes do not create new data.
- For `a=32`, [pool summaries](../results/exact_summary.csv) have `saved>0` in 14 of 18 rows. The four negative means are SigLIP and SigLIP 2 on SCAM, SigLIP 2 on RTA, and DataComp on SCAM. The very small positive value for SigLIP on RTA is included.
- Giving each checkpoint the same weight, for `a=32` the six-model mean costs are 2.04 and 2.56 queries per eligible case. The corresponding full-first costs are 2.30 and 2.99. The separate three-model means are 2.25 and 2.68 versus 2.50 and 3.08. Each mean includes the sample overhead and excludes the common blank query.
- [Independent checks](../verify_exact.py) reconstruct the query sets and minimum certificates with separate code. [Tests](../test_exact.py) also enumerate small instances, all completions for two binary levels, overshoot and undershoot, exact ties, and arbitrary paths. The replayed decision counts use a fixed table of responses. The sampled split in the timing experiment is a distinct policy.
