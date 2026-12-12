# What gets one vote in an average?

We are adding this descriptive check after seeing the original six-encoder results on SCAM, RTA and [the Box composites](https://github.com/wnby/print-to-pen/commit/6a6981e). We saw a reversal on Box. Print gained 1.20 points on average over the flag followed by blank order but found 325 fewer failures in total. We identified this before any Fit response file was written. The primary average across six encoders remains the one specified in the plans. This diagnostic uses the same scores, quotas, lists and outcome definitions.

## Two questions

* If we pick a model uniformly and then pick a failure of that model uniformly, how often is the failure in the list? This is the unweighted mean of six recalls.
* If we pick a failure uniformly from every model's failures combined, how often is it in the list? Divide total expected hits by total failures. A model with more failures gets more weight. This does not change the number of reviews allocated to it.

Both quantities count failures of a particular model on a particular input. The second quantity does not deduplicate a photo when two models fail. Neither average represents a population of unseen models.

## Fixed calculations

For each of SCAM, RTA, Box and Fit, keep the six original encoders and the main prompt ensemble. Maintain each model's own eligibility set and ceiling quota at 20%. On SCAM and RTA the observation is one paired scene. On Box and Fit the same list applies to 32 versions of each eligible photograph.

1. Give numerator, denominator and recall by model for blank, flag, flag then blank, and print. Compare print with blank and with flag then blank. Report both averages and the range after leaving out each of the six models in turn. These ranges are a sensitivity analysis, without a sampling interpretation.
2. Use both weighting rules for the existing equal-call estimates. For Box use all six panel sizes of [the original cost comparison](reuse.md). For Fit use only 32 writers as specified in [the Fit plan](fit.md). For a random panel, sum expected hits and expected failures separately before dividing. The original lists and prices are unchanged.
3. Verify from raw case scores on all four sets. Compare every aggregate against the saved summary tables and recompute the actual review expectations from raw margins with separate code. Include exact ties. Preserve the full six-model panel and all omissions even if one aggregation gives a less favorable ranking.
