# Where do the remaining queries go?

This is an exploratory diagnostic after all fixed-screen and pilot replays in [the exact-filter study](exact.md). It uses the 18 original model–collection pairs only. No changes to any policy, sample or answer were made. It excludes both the timing-only model and the separate architecture study.

For fixed responses, let C be the minimum certificate, let Q(j) be the cost of running the filter with fixed first screen j and no pilot, and let B be the minimum Q(j) over the six prespecified powers of two. Given the pilot's chosen index J, the subsequent questions are the same as those of the fixed filter Q(J), with cached answers skipped. The exact filter's total cost T pays for the union of that set and the pilot set. Therefore

`T - C = (B - C) + (Q(J) - B) + (T - Q(J))`.

The three terms measure the residual cost of even the best fixed screen, the price of choosing the screen, and the cost of pilot entries that are never used again. Each is nonnegative. The last term is at most the raw number of pilot queries. B and C are diagnostics that use hindsight. We aggregate over 256 samples, divide by the eligible population and give the checkpoints equal weight within each original panel. The integer counts in [the ledger](../results/filter_costs.csv) are totals over draws unless labeled as individual fixed-screen or certificate costs.

A second diagnostic transfers the least expensive of the six fixed screens for the **same checkpoint** from the other collection, preferring a higher opacity on ties. There is no target pilot. Source calibration uses the previously stored fixed-screen costs, with no charge for source queries against the target budget. We report the target cost even if it exceeds full-first search. This comparison illustrates dependence on the pool, with all six alternatives also shown. It is a post hoc analysis of the stored table.
