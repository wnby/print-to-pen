# Checking the final paper against the measurements

**PASS** · [8,644 individual checks](claim_ledger.csv) · [Evidence manifest](PAPER_CLAIM_AUDIT.json)

A fresh ARIS reviewer received the two PDF editions, manuscript, figures and 408 files of results and settings. The packet excluded code, prior reviews and the headline index. The check is internal to the same model family and provisional. A row counts a reported item. Multiple rows can refer to the same trial.

| Status | Checks |
|---|---:|
| `exact_match` | 2,917 |
| `rounding_ok` | 5,727 |
| `ambiguous_mapping` | 0 |
| `missing_evidence` | 0 |
| `config_mismatch` | 0 |
| `aggregation_mismatch` | 0 |
| `number_mismatch` | 0 |
| `scope_overclaim` | 0 |
| `unsupported_claim` | 0 |

The ledger gives source locations from the paper folder. Result paths start at the repository root. The manifest instead resolves each path from this folder, including `../results`. It identifies the paper by [its PDF](full.pdf) and its SHA-256 digest `0f68384b9a613a60dd2a979a5438e00beaac359d5f0126744afcdba5c1e46d76`.

---

# Independent claim reconciliation

**PASS** — 8,644 checks reconcile. Of these, 2,917 are exact and 5,727 round to the displayed precision. No material mismatch, denominator switch, unsupported generalization or caption conflict was found in the reported results.

## What was checked

The audit used the frozen paper and its accompanying results, settings, input manifests and workflow records. Both PDF editions, all 31 figure PDFs and the full source tree were examined. The ledger contains 7,433 table checks, 696 figure-label checks, 404 prose or scope checks and 111 caption comparisons. Table entries include individual interval endpoints, revision checks and categorical policy choices. Repeated values in different locations are counted again. Related scope statements or derivations are grouped. Counts measure checks, not statistically independent findings.

- **Paired images.** The 6,486 digests identify 2,162 matched triplets. I recomputed all 1,008 ranking rows from margins and fitted parameters, including alternate prompts and common pools, ties, AUC and AP. Six of 38,916 primary endpoint margins have magnitude below 0.00001. None is zero. B/32 on SCAM yields 343 failures among 1,134 eligible cases, with 165 found in 227 print-ranked slots.
- **Costs and selectors.** I reconstructed dense search bins, the dyadic prefix identity, matched label pairs, 420 budget allocations, the opening examples, live B/32 signs and the ConvNeXt comparison. I checked the deterministic maxima and mixture upper bounds against all 18,432 two-probe rule rows. The separate Filter experiment has 18,432 replay records across four sizes and 18 pools. No weight error was recorded. At 32 pilot cases, 14 pools have lower mean costs.
- **Timing.** I recomputed trial ratios and time summaries, compared all 277,030 Search and Filter probability pairs including warm-ups, and checked the separate 48-trial direct comparison. Fewer calls, batches and seconds occur in 16, 12 and 14 of 20 Filter timing pools respectively. The direct runs retained every trial including the UTC adjustment. The recorded monotonic counters supply the reported times.
- **Writers.** The two rank-file digests match the supplied release records. Their timestamps precede recorded scan retrieval by 26 and 17 seconds. I recomputed allocations from the scores, including all 32 first-writer choices. On the new panel Print finds 7,436 failures versus 7,379.633 expected with First. The six-model mean gain is 4.37954 points. Pooling 12,665 failures gives 0.44506 points. The two estimands and their intervals are distinguished correctly.
- **Decoders.** I reconstructed signed gaps from both answer orders on all 12,972 prompts per decoder. The six-encoder rank sums and hash tie order reproduce the two shortlists. All individual source-target cells agree. Qwen on SCAM gains 26.11448 points on its own rankings but loses 6.66667 points on the restricted historical lists.
- **Uncertainty and scope.** I checked the stored draw counts and recomputed percentile endpoints from supplied draws for primary macro contrasts, writer policies, model transfers, decoder comparisons, and review budgets. Pilot means use all 256 trials per condition. Fixed checks, exploratory comparisons, retrospective references and equal-model versus pooled estimates remain distinct. The evidence supports the specified closed-set tasks, fixed score tables, checkpoints, image edits and timed device.

## Limits and issues

No correction to the displayed empirical results is indicated. The release and commit records support the recorded chronology. For score transfer and Fit weighting, the corresponding plan timestamps fall during inference, before recorded completion. These records cannot independently certify when an analyst first viewed interim results. The paper describes those checks in terms of first reading the outcomes. Treat them as exploratory.

This was a CPU audit of supplied records. No new model run, source-image download, network check, independent re-rendering of all image edits, or external citation review was performed. Processor evidence includes retrospective records. External reference numbers were reconciled to the provided transcriptions. Some interval families were checked against supplied interval files and point estimates rather than regenerating the original draws. Unlabelled figure geometry was compared visually to result patterns. Exact matches for captions concern the comparisons, units, data and scope they describe. The verdict does not establish independent provenance, absence of earlier access, or performance outside these settings.
