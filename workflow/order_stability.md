# Which new errors survive a swap of the options?

The [decoder protocols](handoff.md) keep the average of the two signed gaps as the main score. This extra diagnostic follows inspection of the [selected Qwen pairs](https://github.com/wnby/print-to-pen/commit/ad79a2d) and the design of the [SmolVLM replication](smol.md). In the Qwen shortlist, 54 SCAM and 71 RTA pairs are new errors for each answer ordering separately. Another 62 and 48 fail only with the object listed first, and two per collection fail only with the object listed second. We have seen the first-phase Qwen labels. The remaining Qwen run is in progress. We have not inspected its unfinished output or evaluated SmolVLM. Treat this as an exploratory sensitivity check for both models.

## Definition

For each scene let A and B be the two tests with the object listed first and second. A test fails when its signed object margin is positive on the blank and negative on the handwritten photograph. Define a **stable failure** as a failure in both tests. Equivalently the smaller blank margin must be positive and the larger handwritten margin negative. A tie in any of those four comparisons excludes the scene from this event. It is necessarily a failure under the mean-gap rule. A mean-gap failure need not be a stable failure. This event diagnoses an effect that is present under both option orders for one exact question. It does not establish invariance to another prompt.

Do not drop any case, change the review quota or change any rank. Record the four cells (both, only A, only B, neither) for the selected pairs and for each full collection. Also cross-tabulate the original mean-gap events of the two decoders on the committed print lists, using the same four cells with the models as axes instead of option orders. No additional inference is needed.

## Evaluation

Use the same historical source rankings as the main new-model test. For the stable event report counts, recall for all five lists, and the uniform expectation. For print rank minus blank rank repeat the 4,000 word and 4,000 object resamples, holding list scores and within-tie order fixed. Report the two percentile intervals separately and count resamples without stable events. Recall is undefined whenever its denominator is zero. If no draw is usable, report that interval as undefined. Save the draws. The comparison is descriptive and should accompany the main result regardless of its sign. No score or claim in the original panel experiment changes.
