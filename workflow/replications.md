# Replication notes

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

The first sampled draw was run directly before grid construction and is counted once among the 256 draws on each collection. The two sampled policies save queries on average here, with the exact filter requiring more than the sampled split. Both needed more sequential rounds than Search in each direct run. There is no timing comparison on this encoder. All scenes are shared with earlier analyses.
