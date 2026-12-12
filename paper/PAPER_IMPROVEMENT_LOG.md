# Revision history

Each reading used a new model session and a copy of the manuscript and figures. The reader received no earlier ratings. These are provisional ARIS checks carried out within one model family. The ratings describe different drafts. They are neither external review scores nor predictions of publication.

The page count includes references and supplementary material. The last column counts issues in the internal reports by severity. Each row describes the input to that reading, before the changes discussed below.

| Version read | Pages | Assessment | Confidence | Ready | Critical / major / minor |
|---|---:|---:|---:|---|---:|
| Original | 24 | 6/10 | 4/5 | Almost | 0 / 3 / 4 |
| After revision 1 | 30 | 6/10 | 4/5 | Almost | 0 / 2 / 4 |
| After revision 2 | 46 | 6/10 | 4/5 | Almost | 0 / 1 / 6 |

## Reading 1

The first version omitted outcomes for the new architecture and the timing trials.

### Revisions and decisions

* Reported the separate ConvNeXt checkpoint with its own denominators, decision-level runs and repeated sample draws (Supplement O).
* Stated what a review slot buys and which queries have a separate cost. The images already exist in the archive. The task hides the handwritten outcome during ranking.
* Moved the exact-preservation result and its fixed-response assumption into the article. Added a short argument for why the verification works and linked the detailed bounds and examples.
* Added the observed trial distributions, warm-up issue and repeated timing comparison in Supplement N. Distinguished the timing experiment from the exact filter.
* Added a checkpoint table, processor settings, linked revisions and explicit references from the article. The matched-pair graphic includes checkpoint marks, ranges and a warning that pairs reuse cases. The ranges are descriptive.
* Shortened the discussion and moved implementation and chronology details into the supplement.

## Reading 2

The second review called for a closer pilot control and a clearer primary question.

### Revisions and decisions

* Added the [matched pilot comparison](../workflow/pilot_pair.md). It holds the sampled scenes and the two initial decisions of Sample fixed, with a separate adjacent-setting control. Supplement V covers both. The evidence includes an instance where early stopping helps.
* Centered the opening on how many failures are missed when a binary flag leaves a long queue. The abstract reports the advantage over the flag plus blank baseline and separates ranking quality from exact recovery of review probabilities.
* Distinguished calls from execution time and labeled the sensitivity checks with pointers to the underlying tables.
* Reduced the inventory of numbers in the abstract. Named the complete [32-template file](../workflow/templates.json) in the supplement.
* Extended the tests to two image-to-text decoders using the same [frozen list](../workflow/handoff.md), and quantified the effect of the source model at a common quota. These tests answer the earlier concern about how to choose a list before asking a new model any questions. They do not test new photography.
* Added checks of the two alternative token spellings, order-sensitive outcomes and bounded answers. The [chronology](../workflow/ARIS.md) separates advance decisions from checks motivated by observed responses.

## Reading 3

The third reader asked which comparison survives a change of encoder. The baseline used for the main gain differed from the one used to describe transfer.

### Revisions and decisions

* Decomposed score transfer on fixed pools into prioritizing flags and breaking ties. Added the paired difference of losses on the same cluster samples and a comparison of individual and combined donor ranks (Supplement Z.3).
* Identified flag plus blank as a retrospective control. Added the interval for each mean contrast to Table 1 and the paired resizing result to Section 4.
* Added the sampling rule, exact list and CPU repeat to Supplement O.1. Specified the two-label, fixed-response interface for the opacity search. Updated the abstract and discussion to focus on transfer.
* A [separate adversarial reading](adversarial_first.md) of the 47-page revision identified the cost of the final reviews as the main omission. Added the direct comparison, charged the final calls in Table 4 and reported the losses for full printing alongside the gains for partial printing.
* Fixed an equal-call comparison on a [second writer panel](../workflow/second_panel.md), including a rule selected from the first panel. Posted the lists before requesting the scans. Added measured total costs as a separate result.

## Final version

The first page asks how to choose between two print errors. A [second adversarial assessment](adversarial_second.md) identified an ambiguity about the unit of prediction. The title, abstract and conclusion now name scene–word pairs. Section 4.4 and Supplement O.2 distinguish ranking different scenes from distinguishing writers within one scene. The main comparison separates flag priority from the ordering of cases within each group. The paper reports both the value of that ranking at a fixed review quota and the cost of obtaining it. For a single available handwritten version, direct testing recovers every failure with fewer calls than printing every case and then testing a fifth.

* Table 4 includes the final handwriting calls for every selector. Supplement AA gives all 48 measured trials. The reader can compare the printed shortlist with a partial screen, the blank order and direct testing.
* Supplements AB and AC follow the choices from the earlier photographs through a second set of classes, photographs, words and writers. Both per-model and pooled summaries include every selected rule, all four alternatives and both sets of paired intervals.
* The [evidence guide](../EVIDENCE.md) links figures and tables to the measured scores. The [citation record](CITATION_AUDIT.md) distinguishes the prior results from our comparisons. The [proof checks](PROOF_AUDIT.md) include the lower bound on the price of a full screen. The [claim audit](PAPER_CLAIM_AUDIT.md) and [adversarial assessment](KILL_ARGUMENT.md) refer to the final edition.

The final edition contains eight pages of main text, two of references and forty of supplementary material. It has no assigned external review score.
