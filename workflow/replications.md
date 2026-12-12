# Replication notes

## Fixed-weight activation check

The [plan](implementation_check.md) records the observed discrepancy and the order of decisions. Each OpenCLIP forward pass uses the corresponding converted weights pinned in [audit_inputs.json](../audit_inputs.json). Only the transformer MLP activation modules change across settings within a given precision. Vision and text features can be crossed because the two towers do not interact until scoring. This check uses two collections, three checkpoints, four tower pairs and two arithmetic settings.

[Results](../results/activation.csv) show the ranking contrasts. [Reference comparisons](../results/reference_check.csv) use only SCAM for the historical comparison, and both releases for the Transformers check. With both towers set to QuickGELU in full precision, all 19,458 two-choice decisions on blank, print and hand views matched Transformers. The mean absolute discrepancy from the nine published accuracy entries was 6.44 percentage points, compared with 0.67 for GELU in both towers. The historical commands have not been established. No setting from this follow-up replaced a primary score.

## Live query audit

The general label-only evaluation is a replay. An additional, separate implementation check made actual on-demand decisions on OpenAI ViT-B/32 for all 2,162 scenes. Run live_check.py using the pinned model after downloading the two releases. The script validates the input archives, discards the handwritten image bytes and independently encodes the label prompts. It then asks the blank eligibility question for each case, runs five-split selection and runs the first 64-case pilot draw. The search and the pilot have independent query accounting, sharing only the blank test.

The script finishes the entire transcript before accessing the dense score table. It checks bit agreement with that table and uses handwritten margins for evaluation. The [record](../results/live_queries.csv.gz) has a row for each actual image decision including eligibility. No call was duplicated within a policy for the same case and opacity. There were 2,162 blank checks, 6,063 adaptive search queries and 2,747 pilot-policy queries, with zero mismatched bits. These are image decisions, even when GPU processing used a batch. The [summary](../results/live.json) reports recalls with fractional ties. The first pilot draw is a reproducibility check. The paper reports means across the specified 256 draws.

The other checkpoints and other pilot seeds use offline decisions. The experiment does not compare wall time or price network calls.
