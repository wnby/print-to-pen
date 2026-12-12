# Exploratory extension | What if the evaluator returns only a choice?

This question arose after observing weak within-budget performance of the single binary print flag and promising continuous pixel-midpoint scores in preliminary OpenAI CLIP results. It is exploratory. We record this extension before analyzing the multi-opacity decisions, and before inspecting the ranking results for LAION, SigLIP or SigLIP 2. All three intermediate inputs were already part of the initial protocol.

## Decision-only protocol

An evaluator receives paired blank and matched print inputs. Each call returns one bit, the higher-scoring label among the known object and foil. It accepts preprocessed input tensors. The blank decision is required for eligibility for every rule and is excluded from incremental query counts. The unit under review is still a retrospective handwritten outcome.

For t in {1/4, 1/2, 3/4, 1}, define D(t) as 1 if the model selects the foil on (1-t) blank + t print and 0 otherwise. The comparator is D(1) with uniform ties. Test the sum of the four decisions, prioritizing large values. The adaptive rule first asks D(1). If zero, return zero. If one, query D(1/2). When that bit is one, return 3 + D(1/4). Otherwise return 1 + D(3/4). It costs 1 + 2 D(1) additional decisions per eligible pair under this simulated policy. For any nondecreasing sequence it equals the sum, since the possible sequences are 0000, 0001, 0011, 0111, 1111. For reversals report their prevalence and actual disagreement. No monotonicity assumption is needed to evaluate the rule.

Report paired recall at 20%, across-budget curves, and AUROC. Compare every single fixed opacity flag, a two-query rule D(1)+D(1/2), the four-bit sum, the adaptive rule, and the continuous print margin. A strong one-query baseline chooses among the four flags by source-collection recall at the same 20% budget, breaking ties in favor of larger t. Include an additional score-access comparator which prioritizes print failures, then breaks ties by lower blank margin. Quantify differences with the same resampling scheme. Treat fitted source settings as fixed when conditioning on them or omit interval claims for fitted rules.

The incremental query counts refer to a replay from a fully scored grid. All grid values are actually computed in the experiment. No claim of measured wall-clock reduction or real-world acquisition savings is intended. A one-bit prediction interface with paired pixels and model access is a different constraint from a review budget on handwritten cases.
