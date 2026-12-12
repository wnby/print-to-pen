# What if a printed score costs the same as a handwritten one?

The [32-writer design](writers.md) fixes the number of reviews per writer. This additional test fixes the total number of image scores, including those needed to choose the list. It follows the hypothetical prices on SCAM and RTA and precedes the first model call on the new photographs. We have inspected the background images computationally and used filenames and archive metadata from CVL. The word images have not been retrieved. Nothing here changes the four lists or the primary comparison.

## Same number of calls

Assume that each of several people can provide a rendering for each of the same eligible photographs, with the word and box fixed. Scoring a rendering yields a margin and reveals the outcome on that input. Print yields a margin but no handwriting outcome. Charge one unit in either case. Charge no method for the shared eligibility check. This counts how many responses a policy would use on the recorded images. It puts no value on making or acquiring an image and measures no time.

Take one encoder at a time. Let `N` be the number of eligible backgrounds, `K = ceil(N / 5)` and `w` the number of writers in a panel. Give each plan `B = N + w K` units. Reuse the same order for all the writers it serves. If the remaining quota is indivisible, give each person the floor and give one extra slot to a uniform subset of the required size. If all remaining cases fit, leave the balance unused. Use the same uniform tie handling as in the main analysis.

1. **Print.** Obtain all `N` printed scores. Spend exactly `K` on each of `w` writers in increasing order of printed margin.
2. **Blank.** Go straight to handwriting in increasing order of blank margin. Allocate `min(B, w N)` reviews over the `w` writers.
3. **First writer.** Choose one of the `w` people uniformly. Use `N` calls on that person's handwriting. Count every failure found there. Order the other writers' reviews by this first person's handwritten margin, smallest first. Spread `min(w K, (w − 1) N)` remaining reviews across those `w − 1` writers. When `w = 1`, simply check the entire pool.

All methods decide whom to check without using the unseen outcomes. The first-writer policy can start ranking others only after observing a complete writer. It is a stronger information condition for choosing the remaining reviews. There is no extra allowance for this pilot. In the [fixed-quota reference](writers.md) the pilot person's hits are excluded and every other person receives exactly `K` slots. Here both change.

## Average over panels without sampling them

Report `w = 1, 2, 4, 8, 16, 32`. Choose an ordered panel of distinct writers uniformly from the 32. For each method divide expected hits by expected failures, then give the six encoders equal weight. This pools hits and failures over panels. Do not average recalls with possibly empty denominators. With `R = 32` and `F` total failures on all writers, the expected denominator is `w F / R`.

* For print or blank each person is included with probability `w / R`. Within the panel their review probability for a scene equals the fraction of slots going to its score group, averaged over the quota rounding.
* For the first-writer policy each person is first with probability `1 / R`. Each ordered pair of distinct people has probability `(w − 1) / (R (R − 1))` of appearing with the first as reference and the second among the others. Sum the first person's own hits and these ordered contributions. Retain every possible first person's result at `w = 32`.

## Reporting and checks

* Give the pooled numerator and denominator, charge and unused units for every encoder, rule and panel size. Report the six-model means for all six panel sizes. Focus the comparisons on `w = 32`. Report print minus blank and print minus first writer, even if the gains change sign. For each encoder also show the range across the 32 possible first writers and how often print does better. Use no target-dependent choice of reference or panel size.
* For `w = 32`, report paired percentile intervals from 4,000 object and 4,000 word draws. Reuse the [writer study's](writers.md) multiplicities, rebuild the eligible pools with copies, recompute the quotas, including the remainders, rerank all three policies and keep the 32 writers distinct. Omit and count a draw with any empty model denominator. These intervals are conditional on these writers. Resampling the writers with replacement could put a reference scan among its own targets.
* Independently check the per-case allocation, quota totals and every point estimate. On small constructed panels enumerate the ordered subsets, recipients of extra slots and boundary ties. Check that direct review gets every failure at one writer, and that print recall equals the fixed-list result at every panel size. Keep the release and test code separate from any measurement process.

This is an additional budget comparison, conditional on a rectangular set of versions. It does not establish the best adaptive strategy, a real-world price advantage or a required number of writers for a new task.
