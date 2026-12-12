# ARIS experiment audit | Main panel

The primary protocol is commit 2c136cf. The default native reviewer route resolved to gpt-6-astra at ultra reasoning depth. A fresh same-family model session read the primary files without editing them. This is provisional internal review. It carries no external peer-review status.

| Check | Finding |
|---|---|
| Ground truth | The dataset supplies both labels. The event is a checkpoint's two-choice mistake on the photographed note among cases correct on the edited blank. |
| Target isolation | Target handwriting is withheld from scoring. Both fitted baselines use labels or margins from the other collection. The generic control uses other word strings. |
| Normalization | Per-embedding normalization precedes projection. Recall and precision use the actual event count and number reviewed. |
| Evidence | All 48 pinned primary files had matching hashes. The reviewer checked the two ledgers against the twelve feature caches, recomputed nine derived tables including 1,568 interval rows, and re-encoded one example per collection on CPU for all six encoders. Maximum feature difference in this spot check was 0.00000190. |
| Tests | The public standard-library verifier covers 288 rankings across prompts and supports. The separate unit tests cover ties, cluster multiplicities, label isolation, reversal paths and call accounting. |
| Scope | Review order and query costs are simulated. The six models are fixed. Unknown photographer and scene dependence cannot be reconstructed. |

## Warnings and actions

1. The original caches did not contain full software metadata. A [retrospective inventory](run_manifest.json) records the environment while the experiment environment was still available. It includes normalized source hashes, versioned inputs and the byte-level digests of arrays in each primary cache. No local user paths or weights are published. The inventory is explicitly distinguished from a contemporaneous system log.
2. Word and object clustering separately cannot address crossed label dependence. An exploratory follow-up in stress.py independently resamples the two sets of labels, multiplies the multiplicities of each case (Owen, 2007, doi:10.1214/07-AOAS122), and recomputes the original fixed-budget contrast. A second check removes each distinct object or word in turn. See results/stress.csv. These are sensitivity checks only. The theory for means does not establish nominal coverage for the selected ranks.
3. A clean analysis environment installed from requirements-analysis.txt regenerated all nine primary analysis outputs using only the two public score ledgers. Eight files agreed byte for byte. The transfer table differed by at most 0.0000000063 in the fitted logistic coefficients. All rankings and interval endpoints agreed. The independently verified completion concerns the six-model main experiment. The implementation and dense-grid extensions have their own records.


## Additional checks on image edits and implementation

A separate fresh ARIS experiment-audit review covered the expanded vocabulary, card, relocation and activation experiments. It verified all 51 primary and activation files against their pinned hashes, rebuilt the primary projection and the full-vocabulary predictions from cached features, and checked distinct compressed bytes and decoded RGB digests for 6,486 images. The reviewer reconstructed all 2,162 crop geometries and 12,972 card glyph records, repeated the 4,000-draw interval analyses and reconciled 739 numerical table entries. An independent CPU spot check covered 20 primary, fixed-card and crop margins plus 24 activation margins.

The only reported wording issue was that a reconstruction difference below 0.1 percentage points applies to the six-model mean. Individual deviations reach 0.64 points. The manuscript now specifies the mean explicitly. No change to any score was made. This is a same-family internal review and remains provisional.


## Binary paths and pilot selection

A fresh reviewer reconstructed the B/32 policies in request order, supplying only logged responses to each policy. All 10,972 entries from the search and single-opacity pilot run and all 5,829 from the sampled first-split run agreed with the corresponding grid signs. These totals include both blank passes. The reviewer regenerated 13,824 single-pilot choices and 23,040 sampled-split membership sets from their recorded random number streams. A separate check recomputed 40 B/32 interval rows using 4,000 draws each and checked 72 draw–method combinations against explicit row replication.

The review flagged a denominator issue in the [pilot notes](pilot.md). The bound on the number of hits that can change uses no handwritten outcomes. Expressing it as recall requires the observed number of failures. A dated clarification and the formula in the paper specify this distinction. A second warning concerned the shared photographs and repeated pilot draws. Uncertainty about a different set of photographs cannot be inferred from changing the pilot draw.

## Initial timing run

A fresh review of [the separate MetaCLIP B/32 series](https://github.com/wnby/print-to-pen/commit/f814be5) verified the pinned inputs, all 52 run entries, 82,946 decisions and 55,432 inclusion weights. The two warm-up pairs account for 6,033 decisions. Every measured pair is included. This is direct local inference. The independent transcript check is a replay.

The review found that the original plan's timing boundary was inaccurate. The measured trials looked up the integer pilot rank computed on warm-up. We retained all data, marked the arithmetic as cached and specified a [repeat with fresh arithmetic](timing_deviation.md). In the original series, the sampled rule finished first in four of twelve pairs on each collection. A change in run time cannot be attributed to sequential rounds alone.

## Exact filter

A fresh review independently reconciled all 18,432 draws, 108 fixed-screen runs and 72 summaries. It checked the declared sample streams, distinct queries, certificate calculations, cost bounds and probability vectors. The maximum absolute inclusion error was zero on the stored tables. Four of the 18 pools used more queries on average at sample size 32. The reviewer flagged incomplete tracking of this post hoc extension. The [completion register](completed.md) now links the fixed inputs, study plan and outputs. The target here is a mathematical function of the stored answer table. It is distinct from the photographed outcome used to evaluate recall.

The [follow-up accounting](filter_accounting.md) decomposes the exact cost without new inference. It is an exploratory comparison on these same grids. The three nonnegative terms are checked by integer arithmetic for every draw. Neither certificate cost nor a best target screen selected in hindsight is an available on-line rule.


## Ordering and two fixed probes

A separate CPU reviewer enumerated the 18,432 settings, traced 4,608 pilot costs and 13,824 single-probe records, checked the fixed-flag extremes, the source choices, the hindsight certificates and the claims in the rendered tables. The transferred rule is allowed to use source outcomes only. The mixtures use target outcomes. The adjacent diagnostic is given the target cutoff. Neither target-informed calculation describes what must be achievable by an on-line selector.

An injection test exposed a missing nonfinite-value check at two analysis entry points. A missing handwritten margin could have passed the sign test as a nonfailure. All original measurements are finite. The [loader](../analyze.py) now validates identities, both outcome classes and finite margins before turning scores into signs. Both independent checks reject invalid records. The new [regression test](../test_two_rounds.py) exercises corrupt inputs including an ineligible row. Re-running both analyses left all four output files byte-identical.

## Extended timing comparison

A fresh audit checked all measured and warm-up runs in the [timing records](../results/timing/) against their individual transcripts. It reconstructed 286 paired samples, 572 method calls, 609,596 inclusion weights, 22 pool summaries and 308 numeric table entries. The nine-model grid subset provided 1,091,815 independent sign comparisons, all matching. The original and repeated timing-only runs agreed on all decisions and inclusion probabilities. The warm-up arithmetic cache remains a recorded deviation. The [session notes](timing_deviation.md) describe limitations of the timing records. This single-device study has no uncertainty guarantee about small speed differences.


## ConvNeXt-Base

A fresh reviewer checked both archives, the [frozen model revision](../confirmation_inputs.json), the timing of the archived steps, direct transcripts, grid, selectors and printed values. A separate reconstruction reproduced all 512 PCG64 draws, 17,981 live decisions, the four word intervals and all four supplementary tables. On SCAM the exact filter was more expensive than Search in 20 of 256 draws, including 15 fallback draws and five starting at full strength. The paper reports this exception alongside the lower average. The false-positive rate of a screening flag and the efficiency of a query scheme cannot be inferred from each other.

The initial check saw the transcripts before commit. All ConvNeXt measurements are archived in [2874514](https://github.com/wnby/print-to-pen/commit/2874514). Commit order, local logs and matching paths are evidence of the measurement sequence. They are not an independent timestamping service. The new model used the same scenes as its predecessors.


## Letter order and orientation

The [letter check](letters.md) passed the six experiment-audit questions. The reviewer reconstructed all 8,648 tile images and verified the RGB digests and histograms, 51,888 predictions in the stored ledgers, 72 summary rows, 16,000 paired draws and 196 intervals. The eight `DVD` cases provide a direct check of the order manipulation. All 96 comparisons with unchanged glyph order match exactly. No additional GPU run was part of the audit. A reversal changes which letter appears where. These comparisons do not isolate reading as a cognitive mechanism.

## Two decisions after a common pilot

The [comparison](pilot_pair.md) reuses 5,120 archived samples across 20 pools. The auditor traced the selector's inputs, reconstructed the ranks and costs, and checked each of the 27,276,800 inclusion weights across [25,600 records](../results/pilot_pair_draws.csv.gz) with no discrepancy. The 408 numeric table entries were checked against those records. The original review flagged the missing separate entry in the [completion register](completed.md). That entry has been added. The fixed settings and the comparison using identical pilot samples remain distinct experiments. All images and grid decisions were already available before this analysis.
