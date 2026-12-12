# Dependencies of the finite-pool arguments

All locations refer to LaTeX source. The only randomness in the ranking formulas is a uniform permutation for tie breaking. Pilot sampling adds a separate random choice. For fixed paths and a fixed draw, every ordering is deterministic up to ties.

| ID | Source | Assumptions and object | Obligation | Depends on |
|---|---|---|---|---|
| D | sections/design.tex, lines 15–32 | N positive, eligible b>0. Outcomes y in {0,1}^N. Integer F=sum y>0 and 1<=K<=N. | Inclusion vector in [0,1]^N with sum K. Expected recall has denominator F and ceiling min(K,F)/F. | None |
| F | sections/results.tex, lines 3–12 | M flags among N cases, J of F failures inside. | Expected hits for K<=M and for K>M, including no flags and all flags. | D |
| T | sections/search.tex, lines 6–14 | Fixed decisions D_i(j) in {0,1}, j=0,...,32. D_i(0)=0. Bin z_i in {1,...,33}. | Full-first bisection defines bins even with reversals. Crossing interpretation requires nondecreasing bits. | D |
| S | sections/search.tex, lines 17–27 | Total quota K. Conditional active sets A_s. | Sorted inclusion equals boundary traversal. Each lower child is earlier than its sibling. Check terminal ties and exact fits. Q=N+sum sizes and Q<=N+5M. | D, T |
| B | supp/bounds.tex, paragraphs 1–3 | W and T are subsets of cases. E is the size of the symmetric difference, u and v are inclusion vectors. | Bound the absolute recall gap by min(1,(abs(M_j-K)+E)/F) using two indicator distances and equal total mass. | D, S |
| H | supp/bounds.tex, final column | Integer 1<=a<=N, uniform without replacement. X counts sampled cases in the first K-1 of a fixed total order. Rank is in 1,...,a+1, with full opacity for a+1. | Hypergeometric tail for an undersized bin prefix below index 32. Empty sums and unsupported binomial terms are zero. Transfer to actual flag counts only on monotone paths. | D, T |
| V | sections/search.tex, final paragraph | V paths contain a reversal. Compare two fully refined trees using the same tie permutation. | Unchanged keys retain order, at most V members replaced. Bound V/F holds conditionally on each sampled split. | D, T, S |
| E | supp/exact.tex, Fig. and Proposition | Fixed independent entries of an arbitrary response table. Round up a sampled bin to a power of two, capped at 32. | The conjunction on the leftmost branch is the exact prefix predicate. Strictly more than K survivors permits local refinement. Otherwise fall back with caching. All inclusion probabilities match. | D, T, S |
| Q | supp/exact.tex, overhead | P_a distinct pilot decisions, Q original cost. Use K marked positions for a sample independent of the fixed order. | Q_f <= Q + P_a + N. With probability at least 0.90, Q_f <= Q + P_a + V. The favorable event does not imply savings. | H, V, E |
| C | supp/certificate.tex, row recurrence | All unseen bits can vary independently. The output is a complete probability vector for every input and seed. | A row certificate forces a bin into a set. Each node is either revealed or both disjoint subtrees must be certified. | T |
| I | supp/certificate.tex, combining cases | Tied cases share residual review slots uniformly. | Fractional membership fixes the tie bin. An integral cutoff requires a common separating gap. Minimize summed row costs. With K=N, zero answers suffice. | D, S, C |

The directed dependencies follow the displayed order. No asymptotic approximation is needed. The empirical resampling intervals have no claimed finite-sample coverage theorem. Tests cover omitted branches, exact hits, ties, sentinel returns, reversal patterns, enumeration of finite samples and duplicate-query checks.


## Additional retrospective diagnostics

| ID | Source | Assumptions and object | Obligation | Depends on |
|---|---|---|---|---|
| O1 | supp/ordering.tex | Binary failure and flag table, quota K. Flags must be reviewed first. | Both hit bounds are attained for all K at once. Summed lost hits at the upper bound equal the number of forced inversions. | Counting group capacity |
| O2 | supp/ordering.tex | As in O1 with both outcomes present. | AUC upper bound including ties. | O1 |
| T1 | supp/two.tex | Nonrandom 32-level binary response tables. A global pair of distinct indices or a single probe. Uniform final ties. | The specified two-step policy ranks by the lexicographic pair and has the charged cost. | Quota selection |
| T2 | supp/two.tex | An ex ante mixture of T1 rules for one fixed pool. | A feasible mixture and a nonnegative supporting slope certify maximum expected hits under a mean cost constraint. | T1 |
| T3 | supp/two.tex | The K-th full-first bin is given without charge. Fixed paths may reverse. | Adjacent probes suffice on monotone paths. Mismatch counts bound moved mass and recall change on arbitrary paths, including the sentinel edges. | T1 and a shared uniform tie order |
