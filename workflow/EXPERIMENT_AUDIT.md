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
