# Pay for a printed score or review more handwriting?

This is an exploratory calculation on the already analyzed six-model panel. The baseline, endpoints and full-print effects are known. The original task fixes a number of handwritten reviews. It assumes access to both edited images. That task need not make economic sense if every call costs the same. This note fixes a different comparison before computing its partial rankings or exchange rates.

## Full and partial print tests

Use the original two datasets, each of the six primary checkpoints separately, the 32-template margins, positive blank eligibility, negative handwritten margin as failure and the ceiling 20% quota K. Charge no additional cost for the shared blank scores. Keep every failure in the original denominator. Do not use handwriting or any print outside the requested subset when computing a ranking.

- With no prints, review the K smallest blank margins. Break cutoff ties uniformly.
- Ask for prints of the first m cases in ascending blank order. Use m = ceiling of 40%, 60%, 80% or 100% of the eligible pool. For the preliminary cut only, break any blank tie by ascending scene ID. Report whether that affects any cut. Within this subset, rank by increasing print margin and take K with uniform ties. At 100% this must recover the original printed-score result.
- For all five rules, report failure recall and hits. At a fixed K compare 40% and 100% print coverage using paired intervals. Also compare 40% versus blank and keep the 60% and 80% point estimates. Reuse the original 4,000 common word and object bootstrap multiplicities, with recomputed eligibility counts, quotas and subset sizes. Replicas of the same ID have identical margins. Average recalls equally over the original six models, separately by collection. All choices in this extension follow examination of the full-print results.

## A different budget

Suppose a printed score costs one unit and reviewing one handwritten outcome costs c units. The price is a hypothetical exchange rate. Neither data collection, wall time nor human time is estimated by this exercise.

- Each printed policy spends m + cK units. Give the blank-only ranking the same amount. It reviews min(N, K + floor(m/c)) whole items. Compare the two failure recalls at c in {1, 2, 5, 10, 20, 50} and also at the fixed-K limit (prints already available). These comparisons match each printed policy to its own cost. Costs differ between policies with different m.
- For each model and collection find the smallest integer J at least K for which the blank ranking matches or exceeds the printed policy's expected hits at K. The difference D = J − K counts extra reviews needed. If D is positive, print is strictly better than that baseline at equal budget exactly when c > m/D. At equality the baseline can afford J. If D is zero there is no strict win. Check the threshold by direct enumeration including tied cutoffs. No optimum over more general adaptive policies is claimed.
- Publish all model-specific thresholds and the two full sets of price comparisons, including unfavorable outcomes. Verify a fresh implementation against the aggregate results and test small tables with ties. This comparison assumes any unit of review capacity can be reassigned to the next photograph and scores are already available for the blank images. It is a sensitivity analysis of one audit decision.
