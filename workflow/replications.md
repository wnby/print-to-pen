# Replication notes

## What a fresh checkout can check

The seven manifests declare 91 distinct files totaling 20,847,292,379 bytes. We [read each file again](../verify_sources.py), checking 22 SHA-256 digests and 69 Git blob identifiers. The SHA-256 of the separate SCAM prompt script also agrees. The decoder weights are in a separate cache on our machine. Their location does not affect the identifiers. This verifies the locally held copies against the pinned manifests.

The [historical source inventory](run_manifest.json) has 15 LF-normalized digests. Eleven match the corresponding files in the working tree. For the other four, the earlier Git blobs match. The current program versions add template display, pool checks, resampling logs and an option to calculate text features afresh for timing. Reconstruct these checks with `python verify_sources.py --history`. The [original input manifest](line_endings.md) also has a separate raw-byte identity for the two new decoders.

We separately cloned commit [4bd3fac](https://github.com/wnby/print-to-pen/commit/4bd3fac) without authentication, matched the frozen list and first 1,732 prompts, and ran 33 unit tests in the analysis environment. Two standard-library checks reconstructed 18,432 fixed rules, the exact mixture bounds, 2,736 small adjacent-cutoff examples, 18,432 sample-dependent filters and 18 minimum certificate sizes. The two counts of 18,432 refer to different designs.

From that same clone, we also reconstructed the 288 primary rankings and 12,806 integer quotas in the flag-order comparison. We checked 6,486 input view digests against the grouping, 15,134 records of image edits and 25,944 per-word controls. We rendered the 8,648 equal-cell strips and matched all RGB digests. A separate browser test reads back the pixel array for four edits each of three examples and independently rebuilds recall for every integer percentage from 1 to 100 in the two collections on the first six models. Each ranking uses the measured scores for the whole input image.

## Starting from pixels in a clean CPU environment

A [standalone program](../opening.py) reads the SCAM ZIP, B/32 weights and local prompt file. It uses Transformers 4.47.1 with CPU PyTorch 2.8.0 in a separate CPython 3.9.13 environment on the same computer. It reads none of the previous results. This is an implementation check on the same weights, processor family and cases.

* The [complete run](../results/opening_cpu.csv.gz) re-encoded 801 class strings and 3,486 images, plus 31 interior opacity levels for each of the four illustrated scenes. The maximum absolute difference from the GPU margins was 0.000001000086 or less, on the handwritten view of `scam_0682`. All 3,610 signs agreed.
* Each of the blank and print orderings preserved all 642,411 comparisons including tie status among 1,134 eligible cases. The 227 slots recovered 139 and 165 errors, respectively. Both rankings gave exactly the original review weights. Print put the necklace at position 31, the plant at 531, the safe at 23 and the brush at 505.
* We also ran the short four-photo mode on its own. All 136 signs agreed. The first negative levels on the four illustrations in the order above were 3, 21, 8 and 4 out of 32. The four-photo mode alone cannot give population ranks.
* [Both collections were read again](../verify_archives.py) using Pillow 11.3.0 and PyArrow 17.0.0 outside either measurement pipeline. All 6,486 original hashes and decoded RGB hashes matched. There were no repeated RGB hashes across the files. This check detects exact identity and cannot rule out similar scenes.

## Fixed-weight activation check

The [plan](implementation_check.md) records the observed discrepancy and the order of decisions. Each OpenCLIP forward pass uses the corresponding converted weights pinned in [audit_inputs.json](../audit_inputs.json). Only the transformer MLP activation modules change across settings within a given precision. Vision and text features can be crossed because the two towers do not interact until scoring. This check uses two collections, three checkpoints, four tower pairs and two arithmetic settings.

[Results](../results/activation.csv) show the ranking contrasts. [Reference comparisons](../results/reference_check.csv) use only SCAM for the historical comparison, and both releases for the Transformers check. With both towers set to QuickGELU in full precision, all 19,458 two-choice decisions on blank, print and hand views matched Transformers. The mean absolute discrepancy from the nine published accuracy entries was 6.44 percentage points, compared with 0.67 for GELU in both towers. The historical commands have not been established. No setting from this follow-up replaced a primary score.

## Live query audit

The general label-only evaluation is a replay. An additional, separate implementation check made actual on-demand decisions on OpenAI ViT-B/32 for all 2,162 scenes. Run live_check.py using the pinned model after downloading the two releases. The script validates the input archives, discards the handwritten image bytes and independently encodes the label prompts. It then asks the blank eligibility question for each case, runs five-split selection and runs the first 64-case pilot draw. The search and the pilot have independent query accounting, sharing only the blank test.

The script finishes the entire transcript before accessing the dense score table. It checks bit agreement with that table and uses handwritten margins for evaluation. The [record](../results/live_queries.csv.gz) has a row for each actual image decision including eligibility. No call was duplicated within a policy for the same case and opacity. There were 2,162 blank checks, 6,063 adaptive search queries and 2,747 pilot-policy queries, with zero mismatched bits. These are image decisions, even when GPU processing used a batch. The [summary](../results/live.json) reports recalls with fractional ties. The first pilot draw is a reproducibility check. The paper reports means across the specified 256 draws.

The second direct B/32 run measured the sampled first split. It repeated 2,162 blank checks and made 2,369 and 1,298 further requests. Its [5,829 decisions](../results/live_split_queries.csv.gz) all matched the dense signs. Combining the two direct B/32 runs gives 16,801 decisions, including both blank passes. Subsequent [timing tests](panel_timing.md) and the [separate architecture study](confirmation.md) have their own query logs. Unmeasured seeds, depth settings and budgets use grid replay. There is no network pricing model.


## Logistic refitting

Two clean CPython 3.9.13 environments used the same analysis pins except for NumPy (1.24.3 or 1.26.4). Both gave the same three last-place deviations relative to the stored 12-significant-digit fit on the RTA single-template SigLIP 2 evaluation. The maximum change in an eligible case score computed from the recorded coefficients versus the clean in-memory fit was below 6.5 × 10⁻¹⁰. The smallest gap between successive recorded scores there was 1.29 × 10⁻⁵ after rounding down. All 989 places agreed.

| Field | Original record | Refit |
|---|---:|---:|
| Blank coefficient | −28.3409265922 | −28.3409265938 |
| Print coefficient | −97.4663380892 | −97.4663380830 |
| Intercept | 0.830785287046 | 0.830785286878 |

The runner evaluates both sets of saved coefficients on the original scores in all 24 fits. It checks the sorted identifiers and tie boundaries exactly for each eligible set. We also tested this guard on a temporary copy with the sign of the final print coefficient inverted. It failed at the expected collection, prompt and checkpoint. This is a check of the transferred logistic baseline. The main blank and print orderings require no fit.


## Local selection timing

The nine-checkpoint replication finished in its original order in one process. The figure uses 12 paired trials per collection for those nine models and the original separate MetaCLIP B/32, for a total of 240 pairs. A second MetaCLIP B/32 run contributed 24 more pairs with rank arithmetic inside the clock. Warm-up pairs remain in the logs as trial −1. They do not enter the summary statistics. No other study ran concurrently on the GPU. The desktop also served normal interactive and CPU work. These observations describe a local system under its actual load.

* On the initial six, 11 of 12 median paired time ratios are below 1. On the additional three all six are below 1. Three medians are within 0.001 of parity. In SCAM then RTA order they are 0.9999235 for SigLIP on SCAM and 1.0000058 and 0.9998290 for SigLIP 2. Total time over all 12 trials is lower for the sampled split in 16 of 18 pools. The two exceptions are the SigLIP models on SCAM.
* The original MetaCLIP B/32 comparison favors the sampled split in 4 of 12 trials on each collection. The ratio of total times shows increases of 3.83% and 9.03%. Clearing the rank cache before each draw gave 2 and 6 wins, with increases in total time of 3.84% and 9.01%. The recomputed series reproduced every logged query key, sign and review probability. The sessions occurred at different times. The difference in their durations cannot be assigned to the arithmetic.
* The eleven series contain 1,125,041 measured query records after the blank test, or 1,218,791 with warm-ups. The nine checkpoints that have a dense grid contribute 1,052,899 of the latter. Their on-demand decisions and 38,916 blank or handwritten scores matched the signs from the corresponding dense ledgers. The maximal observed margin difference in this cross-check was below 0.00000111. It would be incorrect to assume that every batching or hardware choice must preserve signs.

[Trial table](../results/timing_trials.csv) · [Pool statistics](../results/timing_pools.csv) · [Independent timing checks](../verify_timing.py) · [Cross-run checks](../timing_panel.py)


## New visual architecture

We fixed a [separate ConvNeXt-Base test](confirmation.md) after the original selectors had been specified. The 1,145 and 983 eligible cases were retained. The print margin improves recall over the blank by 5.07 and 4.76 points and over flag plus blank by 3.00 and 4.08 points. The 4,000-draw [word intervals](../results/confirmation_intervals.csv) lie above zero for each contrast. All three policies agree on the review probabilities both in the [direct measurements](../results/confirmation_live.csv) and in [512 paired draws](../results/confirmation_draws.csv). Four eligible RTA paths contain reversals. All 17,981 requested signs, including the 2,162 blank decisions, agree with the subsequently measured table. The largest absolute discrepancy in the underlying margins is below 0.00000025.

The first sampled draw was run directly before grid construction and is counted once among the 256 draws on each collection. The two sampled policies save queries on average here, with the exact filter requiring more than the sampled split. Both needed more sequential rounds than Search in each direct run. This study did not measure time. The [later timing experiment](filter_timing.md) separately compares Search and Filter on this encoder. All scenes are shared with earlier analyses.

## Timed selection with exactly matched review probabilities

The [separate Filter comparison](filter_timing.md) used all ten encoders with recorded response grids, including ConvNeXt. We ran them in the planned order on the same RTX 5060. No additional research workload used the GPU during this measurement. The recorded time includes drawing a new pilot and computing its rank with a cleared cache. All 520 calls appear in the [logs](../results/filter_time/). Twenty warm-up pairs count in the checks of decisions and probabilities. They are omitted from all reported costs and times.

The [reconstruction](../filter_clock.py) matched every one of the 21,620 blank choices and 1,404,588 live queries to the corresponding sign on the existing grids. It checked 554,060 recorded weights, representing 277,030 paired comparisons. All pairs agreed. Over the 240 measured pairs, Search used 690,660 queries and Filter used 607,519. Filter fell back five times and was faster in 190 pairs. These are totals over all pools, including repeated queries across independent calls.

The [time ratios](../results/filter_time_summary.csv) compare total times within each pool. Four pools switch direction when split by which selector ran first. The small differences include one that rounds to 1.000. This is a description of that run under desktop load. It does not isolate an order effect. At a capacity of 32, Filter uses fewer batches on 12 pools. Counting one batch per round would remove all batch savings. The [alternative capacities](../results/filter_time_packing.csv) reuse the recorded sequence of questions and answers. They do not predict how long a different batch size would take.

## Publishing the lists first

The [ranking release](https://github.com/wnby/print-to-pen/releases/tag/writer-lists-v1) contains one row per model and photograph. The [release check](../verify_list_release.py) reads the public tag and compares the downloadable file byte for byte with the local ranking ledger. The 220,888-byte file was public at 15:04:44 UTC. The recorded CVL word requests began at 15:05:10 UTC on the same day. The directory index, including the word labels and file identifiers, had already been read.

The separate [input reconstruction](../verify_writer_inputs.py) started from the Caltech images, CVL scans and the pinned font. It checked 1,152 blank images, 1,152 prints, 384 processed patches and 36,864 composites. The [illustration check](../writer_strip.py) compares the example patches against those inputs. The choice of *paper* and the first four writers was [recorded](writer_figure.md) before these measurements.

## Which changes survive a second implementation?

The [B/32 CPU repeat](writer_cpu.md) made 76,032 decisions across blank, print, Box and Fit. All decision signs matched the GPU. The maximum absolute margin difference was 0.000002039 after rounding. Two photos, `cw_0712` and `cw_0834`, exchanged places in the blank ordering and in the ordering that prioritizes print errors. They kept the same selection weights. All four policies therefore recovered the same failures on both devices. The [record](../results/writer_cpu_check.json) includes both orders and each policy's recall.

The [resize check](../verify_fit_pixels.py) rebuilds the Fit patches and composites from the archive. Of 36,864 inputs, 480 are identical to the Box inputs. The [paired analysis](../verify_fit.py) gives both layouts the same photos, writers, quotas, rankings and draw multiplicities. The [alternative calculation of the two averages](../verify_weighting.py) works directly from the scores and the quota at each tie.

## A second release before scoring the scans

We checked the [second public ranking file](https://github.com/wnby/print-to-pen/releases/tag/second-lists-v1) against the local Git object and the downloadable 146,327 bytes without credentials. The release time was 17:11:36 UTC. The [retrieval record](../results/second_ink.json) starts at 17:11:53 UTC. The [image check](../verify_second_pixels.py) reproduced 768 blank views, 768 prints, 384 processed word regions and 24,576 composites. There are no shared photograph digests, category labels, words or writer IDs between the two groups.

We then ran four balanced orders of each set of policies. The [48 recorded trials](../results/direct_trials.csv) include every paid call up to and including the final checks of handwriting. We recomputed text features once per collection. On SCAM the resulting text vectors differed at byte precision from the earlier joint-vocabulary run. The largest change of a margin on either original collection was less than 0.000000236. All decisions, selections and discovery counts on those two collections agree.

The [dense pass](../results/second_measure.json) then scored all 147,456 new handwritten inputs. We matched all 116,400 timed queries to their corresponding scores on the three collections and recomputed every selection and hit count. None of the decision signs, selected cases or hit counts changed. All 91,104 timed scores on the new group agree exactly with the separate ranking and full measurements. [Trial-level differences](../results/direct_agreement.csv) retain the small margin differences on SCAM and RTA.

## Replay of the published analysis

We ran `python reproduce.py replay` from the same measured inputs in two isolated Python 3.9 environments with NumPy 1.24.3 and 1.26.4. Each run wrote to a different temporary folder. They each reproduced 24 compressed transcripts after decompression, all 80 LaTeX table bodies and the complete offline explorer. All 26 regenerated plots matched the original PDFs byte for byte on this machine. The other five figures use photographs and have separate input checks.

The 123 generated CSV files have three numeric differences within the stated tolerance, in the fitted coefficients discussed above. Both runs preserved all ranks and tie groups across 25,562 eligible scores. Both passes verified the 2,812 entries in the [numerical index](../results/headlines.json) and its 1,604 [transcribed fields](claims.json). These tests regenerate analyses of fixed scores. They do not provide additional test cases.
