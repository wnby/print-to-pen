# ARIS experiment audit

## Main panel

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


## The opening examples from raw images

The [standalone CPU replication](opening.md) passed all six questions in the additional ARIS check. The local sources had the expected lengths and hashes. All 6,486 views matched both the archived file bytes and the decoded RGB hashes. The reviewer checked the SCAM labels against the archive and reran B/32 from pixels in a fresh process. All 3,610 recomputed margins were numerically identical to the [saved CPU results](../results/opening_cpu.csv.gz). All signs agreed with the GPU results, with an absolute margin difference of at most 0.00000101.

The independent calculation found 328 true flags, 278 false flags, 15 missed failures and 513 true negatives. Each ranking has a unique cutoff. The blank and print rankings each preserved all 642,411 pairwise comparisons on the eligible scenes. The four-photo mode recovers the same 136 scores as the corresponding rows in the complete CPU calculation. The original labels apply to real photos. Interpolated views are synthetic diagnostics. The code uses the same Transformers implementation of the model on the same computer. This check covers the illustrated encoder on SCAM.

## First published shortlist and the complete Qwen test

The Qwen audit found no arithmetic, eligibility or rank-order discrepancy. It was a CPU reconstruction from the released scores. It matched all 12,972 prompted records, 60 score rows, 32,000 draws, 20 intervals and the seven Qwen table bodies under review. The historical print ranking trails blank on both collections. Restricting the comparison to the target's own correct blanks changes both the eligible rows and the quota. These checks cover the [initial questions](handoff.md) through [c48a4ad](https://github.com/wnby/print-to-pen/commit/c48a4ad). The further option-order and score-source analyses have separate protocols.

**Provenance warning.** That reviewer had no independent copy of the original image archives, tokenizer or weights in the paths it examined. Separate checks by the project used [the hashes of the downloaded files](../verify_sources.py) and [the pinned tokenizer](../verify_vl.py) to check the inputs and every prompt's token sequence. Neither procedure constitutes an independent rerun of model inference. The [Git sequence](../verify_timeline.py) and [line-ending record](line_endings.md) support the internal order of measurement. They cannot establish third-party timestamps for GitHub publication or rule out unrecorded activity.


## SmolVLM, option order and changing the score source

A separate reviewer verified both dataset archives against all 6,486 view records, hashed the 23 pinned files for the two decoders and checked 25,944 prompt records. SmolVLM contributed 1,732 prompts on selected pairs, 6,916 on the remaining pairs and 4,324 on printed images. The checks cover 60 SmolVLM performance rows, 32,000 paired draws and 20 intervals. The [two-order analysis](order_stability.md) adds 32,000 draws. The [source comparison](score_source.md) adds 48,000 draws and 12 intervals. Each draw reuses a recorded model response.

An independent implementation recovered all 292 score-source cells from raw scores including tied cutoffs. The 288 labels in the two heatmaps matched those cells after rounding. The other four cells use the historical lists. All twelve table bodies then in use matched their regenerated versions. For space the two stability tables were subsequently combined, after checking that no paired interval had an undefined draw. The check recovered 162 of 452 and 115 of 349 errors using print. Blank found 157 and 104. For both collections, the two interval estimates for the difference include zero. This review covers the committed measurements in [ce21a1e](https://github.com/wnby/print-to-pen/commit/ce21a1e). It does not independently authenticate publication dates, rerun inference or cover the later answer continuations.


## Reading an answer prefix

The [greedy follow-up](prefixes.md) received an interpretation warning. It covers just two checkpoints, the original scenes and a single question template. Its purpose is to test two decision rules on the same inputs. It gives no estimate of performance on free-form generation.

The auditor checked both archives, 6,486 file and RGB hashes, pinned SmolVLM files and 12,972 SmolVLM prompt hashes. A separate implementation recovered 17,296 outcomes, 12 allocation rows, eight intervals, 32,000 resamples and all three table bodies exactly. All 4,390 repeated first winners and the five recorded scores per prompt matched, and the tokenizer check verified the saved strings after 5,250 additional tokens. This does not independently repeat later argmax decisions or compare whole-vocabulary logit vectors.

For Qwen, every change in the strict event is attributable to tie resolution. Qwen already emitted A or B in every first position. For SmolVLM, 241 choices reversed a strict initial preference, 215 on the handwritten inputs and 26 on blanks. Both replies with no recognized choice say `Bottle.` followed by an end token on the second ordering of two blanks, SCAM 0727 and RTA 0091. Both handwritten orders are correct in those scenes, so neither blank can alter the event count. All 2,622 initial occurrences of `Answer` in this follow-up give a letter by token three. The other two extensions reached the end token at four. No run reached the six-token limit. Both SmolVLM intervals over object labels cover zero.

## Fewer printed calls and more handwritten reviews

The [partial-print calculation](review_cost.md) is retrospective. The first reviewer recovered all 60 policy points, 336 paired price comparisons, 16,000 draws and eight intervals. The upstream blank and print comparisons also reproduced. The reviewer tested 2,488 rational-price boundaries and 400 changes to scores outside the gate. Neither the original review probabilities nor the resampled recalls depend on scores outside the gate. The fast bootstrap implementation presorts the stored print ledger. It then assigns zero mass to excluded scores. The verifier sorts the requested subset alone. The intervals in this first calculation apply to the fixed number of reviews. The blank competitor can afford different numbers of reviews in different rows of the price table.

A fresh reviewer examined the [common allowance](common_budget.md) separately. All 60 callback request sets, 420 policy allocations, 63,970 case records, 447,790 rational review probabilities, 16,000 draws and 12 intervals matched. A separate run regenerated the four output ledgers byte for byte. The threshold for a print advantage uses whole reviews. The common allowance can leave units unspent because the next review would not fit or the pool is exhausted.

Both reviews flagged interpretation. The underlying errors use real photographs with released labels. The price layer is simulated using stored scores. We did not measure human costs or acquire images on demand. The price of ten was chosen after inspecting the earlier comparisons. The intervals describe changes in the case mix on six fixed encoders at that price. They do not adjust for selecting the price. The 40% policy loses to blank on average at prices of 1, 2 and 5 in both collections. At 20 on SCAM, 60% beats 40%. No optimum over alternative policies follows.

## Timed exact selection

A fresh ARIS experiment-audit session passed all six checks for [Filter versus Search](filter_timing.md). The auditor read the evaluation code and used a separate standard-library implementation of the selection and pilot steps. The raw records were retained in [the first measurement commit](https://github.com/wnby/print-to-pen/commit/b58fb97). The [replication notes](replications.md) distinguish the 240 measured pairs from 20 excluded warm-ups.

| Check | Finding and evidence |
|---|---|
| A. Source and access | The released labels determine the alternatives. [Loading](../live_check.py#L27-L29) drops handwriting from the inputs to the timed selectors. [Eligibility and live calls](../time_filter.py#L83-L167) use neither target handwriting scores nor stored grid answers. |
| B. Arithmetic | The auditor reproduced every trial and the [ratio of sums](../filter_clock.py#L232-L266), including alternative batch sizes. Median paired ratios estimate a different quantity. |
| C. Records | All 100 raw files agreed with their first commit. The reconstruction matched all 520 calls to a selector, 260 pilot samples, 1,404,588 image queries, 554,060 weights, 260 numeric table entries and 180 plotted cells. |
| D. Execution | [Counter checks](../filter_clock.py#L167-L231) compared the live transcripts to the external grids and recovered the number of calls and review probabilities. The two live selectors received fresh within-call caches. |
| E. Scope | One RTX 5060, 20 fixed pools. Four time comparisons change direction between order groups. For SigLIP on both collections and MetaCLIP B/16 on SCAM, all fallbacks occur when Filter runs first. The two order groups have different pilots. There is no isolated causal estimate of order. |
| F. Type | Wall times are observed directly. Matching review probabilities is an algorithmic consistency check without a semantic labeling oracle. Changing the hypothetical capacity is a calculation on the recorded rounds. The measured capacity is 32. |

The audit reproduced the numerical consequences of the recorded callbacks. It did not rerun inference or establish the machine's load independently.

## Fixed lists on new photographs

Two separate ARIS checks covered the original writer test and the equal-call comparison. Both returned **PASS** for their respective scopes. The first checked input archives, regenerated all composites and reviewed rankings, score normalization, resampling, illustrations and tables. The second used separate quota calculations and reconstructed the costs and uncertainty estimates. Neither reviewer ran new neural inference.

| Check | Result and limitation |
|---|---|
| A. Labels and chronology | The [design](writers.md) fixes the Caltech category and CVL word independently of the models. The same archive word region appears on 96 photos. The first check reproduced the local release identities. A separate [online test](../verify_list_release.py) checked the public tag, digest and download against GitHub. The release predates logged word retrieval by 26 seconds. This record cannot rule out earlier access to public data. |
| B. Scores | Label features and image features are normalized. A strictly positive blank margin admits a case and a strictly negative handwritten margin is a failure. Uniform selection at the cutoff preserves a common quota even for a binary flag. The [rank file](../results/writer_ranks.csv.gz) fixes the sampling weights. |
| C. Arithmetic | Separate calculations recovered all 221,184 handwritten margins as ledger entries, all 192 writer results, the 12,000 resampling draws, the rates in the strip for *paper* and the contrast between averaging over encoders and pooling failures. The checks reconstructed the statistics from the saved scores. |
| D. Execution | The [image check](../verify_writer_inputs.py) rebuilds the issued views and composites without calling the measurement renderer. The [score check](../verify_writers.py) reconstructs ranks, inclusion weights, outcomes, pair counts, one-writer baselines and hindsight bounds. |
| E. Scope | For F+B, 3 of 6 model contrasts favor print. All three intervals for the mean gain include zero. Scanning, segmentation and box fitting can affect these results. The digital test is conditional on 12 words and 32 writers. |
| F. Evaluation | The model choices have external category labels on constructed inputs. There is no human judgment of a new composite. The sample intervals quantify sensitivity to changing multiplicities of the observed units. |

## Reusing a list

The [policy check](../verify_reuse.py) covers all 108 policy rows and the 192 ways to choose a first writer separately at each encoder with 32 writers. A blank-only policy spends the savings on additional handwriting. Testing a first writer in full credits every failure it finds and leaves fewer calls for everyone else. Calls for print receive no credit as handwritten discoveries. The [enumeration tests](../test_reuse.py) compare the formulas with small ordered panels.

The separate audit reproduced the 8,000 resamples at 32 writers and the paired intervals. The largest discrepancy in that check, including its reconstruction of the fixed-list draws, was below 2 × 10⁻¹⁵ on the proportion scale. No draw was omitted. Each of the two mean comparisons favors print on three models and the alternative on three. Both word intervals span zero. The arithmetic prices a score as one call, after the common blank queries. This is a simulation on measured responses. It does not measure collection time, communication or human effort.

## Resizing, averaging and a repeat on CPU

Three further ARIS sessions returned **PASS**. One reconstructed the geometry and paired resamples, one checked weighting and exclusions, and one compared the B/32 inference paths. They share the first panel's underlying photographs and scans.

| Check | Finding |
|---|---|
| A. Inputs | The geometry review verified all 384 selected TIFF hashes, the class and word assignments, and the two sets of 36,864 composite digests. The [Fit renderer](../fit_pixels.py) changes both aspect ratio and coverage relative to Box. The comparison uses the original, public priorities. |
| B. Scores | The same signed margin determines the outcome in both layouts. Model averages give each encoder a weight of one sixth. Pooling weights by the observed number of failures on each encoder. All rules use the same denominator within each comparison. |
| C. Records | The checks matched all 12,000 paired draws and 1,039 quantitative fields in the [weighting](weighting.md) summaries. The CPU review compared all 76,032 B/32 views and regenerated 198 of those scores independently on CPU. |
| D. Execution | [Pixel reconstruction](../verify_fit_pixels.py), [resampling](../verify_fit.py), [weighting](../verify_weighting.py) and the [repeat comparison](../verify_writer_cpu.py) run separately from the scoring code. There are 480 identical Box and Fit inputs. They occur in both layouts. |
| E. Scope | The alternative fit follows inspection of the scans. We chose the two weighting summaries after seeing the Box reversal. Both decisions preceded the relevant Fit results. Omitting L/14 changes the pooled comparison on Box from a loss of 325 discoveries to a gain of 59. |
| F. Outcome | The real scans and photographs form new digital composites. The outcomes are model choices between two supplied labels. CPU agreement measures repeatability on the same inputs. |

## Scoring with another model

A separate retrospective ARIS check returned **PASS** for the [decomposition](components.md).

| Check | Finding |
|---|---|
| A. Reference | Change only the scorer. The target supplies eligibility, failures and the quota. The frozen historical lists keep their original access conditions. |
| B. Scale | The intermediate rule puts printed errors first, then sorts by the scorer's blank margin within each group. All differences use the same target denominator. |
| C. Records | The reconstruction matched 292 comparison cells, 2,162 additional ranks, 80,000 resample records, 180 intervals and 20 comparisons of component losses. |
| D. Execution | [Independent code](../verify_components.py) reconstructs the rankings from the source scores. The review also checked the plotted locations and the printed table. |
| E. Scope | The flag component loses 5.00 points more than the ordering component on SCAM. Both intervals exclude zero there. Both intervals on RTA span zero. The split depends on the choice of intermediate rule. |
| F. Outcome | Recovery of model failures under a fixed budget is a retrieval measure. The two differences add to the total by construction. |

## Timing through the last handwriting call

A separate ARIS session returned **PASS** for the [live trials](direct_clock.md). The review used the ordered call records, model inputs, local archives, prior scores and timing records. A subsequent comparison with the completed second panel is recorded separately.

| Check | Finding |
|---|---|
| A. Inputs | The check realigned all 2,162 original triplets and reconstructed the second panel from the selected photographs and word crops. The new lists precede the recorded scan retrieval. |
| B. Scores | All rules in a block share the text features and the blank decisions. Scoring each vocabulary separately changed the SCAM text-feature digest relative to the earlier joint pass. All 25,296 paid queries on the original two sets agreed in sign with their earlier scores. |
| C. Records | The audit recovered all 48 trials, 116,400 paid queries and 3,676 batches. The selections, hits, individual durations and medians agree with the [paper table](../paper/tables/direct.tex). |
| D. Execution | The [checker](../verify_direct.py) reads the question order, reconstructs the permitted selections and checks the timing arithmetic. The reported duration uses the monotonic timer throughout. The separate [UTC step](clock_event.json) affects a wall-clock cross-check on one trial. We kept that trial unchanged. |
| E. Scope | The timing comparison covers one warm B/32 model on one RTX 5060. Four balanced orders are also four different writer rotations on the new photographs. |
| F. Outcome | Counts measure recovery of observed errors. Seconds measure local execution after the common blank pass. They exclude collecting photographs or scans. |

## Second group of writers

The [new panel](second_panel.md) and the [replay of the timed decisions](../results/direct_agreement.csv) passed a separate ARIS experiment check. The review used original scores, cached input files, source programs, records and Git history. It reconstructed the results on CPU without repeating GPU inference.

| Check | Finding |
|---|---|
| A. Chronology and identity | The [chronology check](../verify_second_timeline.py) places the six choices before the new ranking calls. The rank publication precedes logged scan retrieval. The timing program ran before the complete handwriting pass. The reviewer checked that the selected photographs, object categories, competing words and writers are disjoint from the earlier panel. |
| B. Margins | The reviewer recovered all 18,432 rank and weight pairs. There are 4,592 positive blanks among 4,608 photograph–model pairs. This leaves 146,944 eligible decisions among 147,456 handwriting scores. No margin is zero. |
| C. Completeness | The [30 policy outcomes](../results/second_policies.csv), 192 first-writer cases, 384,000 fields for the models in all 8,000 draws, 28 paired intervals and 48 live comparisons agreed. The last check includes 13,612 calls on SCAM, 11,684 on RTA and 91,104 on the new group. |
| D. Execution | The check followed the [measurement](../second_infer.py), [analysis](../second_summary.py), [countercheck](../verify_second.py) and [tables](../second_tables.py). Separate code expanded sampled classes and words into repeated photos, mixed adjacent integer quotas, and counted the paid writer's hits only once. |
| E. Scope | Print leads First by 4.38 points on average. The class and word intervals are [1.37, 6.72] and [0.55, 6.94]. Pooling reduces the lead to 0.45 points, with intervals [−1.63, 2.22] and [−3.40, 3.06]. These comparisons use the same six models. All four dimensions of the new data change together. |
| F. Outcome | The responses are measured on digital composites. Fractional counts are expectations over the allocation rules. Agreement with a separate run of B/32 checks repeatability. The reference comes from that same model. |

## What the shared list ranks

For the first layout, group the [handwritten outcomes](../results/writer_hand.csv.gz) by encoder and eligible photograph. Only five groups have 32 failures. Thus 19,481 − 5 × 32 = 19,321 failures share a scene with a correct answer on another rendering. This is 99.18% of the failures. Every version of a given word and photo receives the same print score. Comparing a correct and an incorrect version within that group always yields a tie. The measured 90.22% concordance compares *different* photographs with the same class and word. The [writer counts](../paper/tables/writerswitch.tex) and Supplement O.2 give the calculation.
