# How much information can a print flag retain?

This is an explanatory analysis added **after** the main results and algorithm design. It uses the original two panels of six-model results, one for each collection. It leaves all measurements and the two primary contrasts in [the original plan](protocol.md) unchanged. We know the confusion counts. The goal is to separate the constraints imposed by those counts from the quality of the ordering within each decision group.

## Fixed counts, varying orders

Use the primary 32-template setting and each checkpoint's blank-correct pool. For every integer quota K from zero to N, place all M flags before the N−M other cases. Keep J failures among the flags and F−J outside. The two groups must contribute k = min(K,M) and K−k selections respectively. For a group of size n with f failures, the largest and smallest possible yields in x slots are min(x,f) and max(0,x−(n−f)). Ordering failures first or last in each block attains the two bounds at every quota at once. These are hindsight limits conditional on counts. They cannot be used by a selector that is blind to handwritten outcomes.

Report both bounds, the uniform rule, flag then blank, print, and the unrestricted ceiling at K = ceil(0.20 N). Decompose the number of failures short of that ceiling into the loss from enforcing the flag order under the best within-group ordering, and the remaining loss from the actual within-group ordering. Express these differences per checkpoint as percentages of F before averaging. Record how many of the K identities change and how many failures enter or leave when switching from flag then blank to print. Check for ties at the two cutoffs before interpreting set differences.

## An identity over the full review curve

Any ordering that respects the flag makes at least (M−J)(F−J) inverted failure–success pairs. Every flagged success precedes every missed failure. The optimistic block order realizes exactly these inversions. Summing the difference in the two ideal failure counts over all K should equal this integer. The best AUC attainable with this block restriction is therefore 1 − (M−J)(F−J) / [F(N−F)] when both labels exist.

Verify the formulas on all small two-block binary sequences and on the released ledgers with independent count- and ranking-based implementations. For the paper, show the quota curves at the level of the initial panel, averaging each collection separately, and the per-model accounts at 20%. Make the comparison inspectable in the offline explorer. The bounds must stay separate from empirical accuracy, uncertainty intervals, query lower bounds and feasible selection policies.
