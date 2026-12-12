# Finite-pool proof audit

**Scope** · Expected recall, tied selection, a single-opacity inequality, pilot calibration, reversals, exact filtering, minimum certificates, prices and reuse across writers. [Definitions and dependencies](PROOF_SKELETON.md) · [Selection proofs and corrections](proof_audit_report.pdf) · [Allocation proofs](ALLOCATION_PROOFS.md)

Nine fresh ARIS proof-checker sessions used the native Codex reviewer at the deep setting. A review and a recheck addressed the initial arguments. A second pair examined the exact filter and the minimum certificate, ending with a recheck of the combined argument. The fifth checked the later flag-order and fixed-pair analyses. The sixth examined all 16 obligations in the revised text. A seventh checked them again after cross-references were added. Its finite checks included 36,864 quota and screen combinations on a four-level grid and 6,000 on the 32-level grid. An eighth session checked all 16 selection arguments again after the description of the binary interface and comparisons changed. That session independently matched 12,288 minimum certificates by enumerating completions for three cases with four binary probes. A ninth session reviewed the revised setup and full costs. If the pilot has paid for t of the N entries at the chosen opacity, at least N − t remain. The implementation therefore spends at least N + K after including handwritten queries. The proof review covers the arguments. The numerical values of dataset-specific slopes are checked separately by [exact rational arithmetic](../verify_two_rounds.py). These are same-family internal checks with provisional status.

| Stage | Evidence and outcome |
|---|---|
| First review | One minor ambiguity. For N=2, K=2 and a=1, the upper-tail condition needs rank 2. A one-element sample has no second element. The policy already used full opacity for this case. |
| Resolution | Define r over 1 through a+1 and choose full opacity directly when r=a+1. Define unsupported binomial terms and empty sums as zero. In all 18 measured pools the 32-case rule uses rank 10, so the correction changes no recorded policy decision. |
| Adversarial example | Two paths and one slot can attain the reversal bound. Case A chooses the word only at level 1, B from level 2 onward. When only A fails on handwriting, the two first splits 1 and 32 change recall from one to zero. |
| Recheck | No remaining mathematical gap identified. Tests covered one-item pools, extreme quotas, ties, arbitrary paths, exact fits, the sentinel, and the saturated rank. |
| Filter and certificate | A minor ambiguity concerned the computational task. Two cases and one slot yield a counterexample to extending the transcript bound to procedures that only sample a set. See page 2 of the proof note. |
| Clarification | Require the exact vector of inclusion probabilities for each table and every seed. The filter already produces this vector. Equality of probabilities permits distinct realizations of a random tie. |
| Combined recheck | The reviewer reported no open defect after checking the definitions and algebra. Additional small-domain checks included 12,816 certificate instances, 1,800 filter cases, 2,400 cost bounds, 408 sampling tails and 1,512 exceptional-tie pilot replays. These are counts of checks within an internal review. |

The public [tests](../test_split.py) enumerate hypergeometric events for all population sizes 1 through 8, valid quotas and sample sizes. They exercise all 32 roots, tied thresholds, arbitrary paths, distinct call accounting, and the sharp two-case construction. The [independent implementation](../verify_split.py) reconstructs comparisons from terminal bins. These finite checks complement the proofs. None establishes that a printed test will predict handwritten failures on a new population.

The [filter tests](../test_exact.py) and [independent verification](../verify_exact.py) cover exact selection and certificate calculations. The latter consumes the recorded decisions for the nine original grids. The [separate architecture check](../verify_confirmation.py) also reconstructs the live query transcripts. The lower bound is instance-specific and permits arbitrary unobserved answers. It gives no lower bound on sampling time or on the effort needed merely to estimate recall.


## Later sharp bounds and simpler rules

The check of O1–O2 and T1–T3 found no mathematical error in the limits, cost certificate or adjacent-pair comparison. The reviewer asked for three clarifications. The allowance is the observed mean over 256 samples in each pool. The movement statistic is half the L1 distance between probability vectors. At full review the fixed-pair family pays only its fixed first probe. We changed the implementation to skip a redundant second probe in that endpoint case. The 20% results are unchanged.

[Order checks](../verify_ordering.py) enumerate every binary outcome sequence and block boundary through ten cases. [Fixed-pair checks](../verify_two_rounds.py) use exact fractions for the 18,432 yields and supporting lines, plus 2,736 small adjacent-cutoff examples. [Unit tests](../test_two_rounds.py) compare discrete upper hulls against enumeration of all two-point mixtures on a small instance, and cover the full-review endpoint.

The best fixed-pair mixture is a hindsight bound on a restricted class at the specified mean cost. The adjacent rule receives a cutoff from a grid that a real selector would need to acquire. Neither rule is a certificate lower bound for the original search.


## Adversarial checks of selection

An earlier mathematical review found no open issue. It included 13,596 small selection cases, 81,576 checks of the filter and its overhead, 512 certificate minima on a reduced tree, and 540,672 two-probe comparisons. These counts describe finite checks within an internal review. The proof of the mixture characterization was reviewed separately from its experimental certificates, which are checked by [the rational verifier](../verify_two_rounds.py).

Three boundary examples from that review are now [executable](../test_split.py).

* A sample of one can attain the full reversal bound. For two cases and one slot, case A chooses the word only at levels 1 and 2. Case B chooses the word from level 2 upward. Sampling B starts at 2. This puts A first after refinement, while Search puts B first. If only A fails on handwriting, recall changes by one.
* With 20 cases and two slots the 16 odd bins can each be realized by answering positively only when necessary along the corresponding full-first path. Add four cases that always choose the object. Among the 20 one-case pilots, one has an undersized prefix below full opacity, while 16 produce too few raw flags at their first split below full opacity. The flag-count guarantee needs monotonicity.
* A successful filter [can cost more](../test_exact.py) even before any pilot. With a single slot and three cases, the first chooses the word only at level 1 and the other two always choose it. Search makes 13 queries. Starting at 1 and verifying the prefix makes 14. Both return weights (0, 1/2, 1/2). This attains the one extra query allowed for one reversing case.

## Review costs and a list shared by several writers

Two further sessions covered the five calculations in [the allocation note](ALLOCATION_PROOFS.md). The first asked for explicit conditions in two places. A price of zero lies outside the domain of the strict comparison in A1. In W3 each tie must be uniform conditional on the panel, the reference and the assigned quotas. The second session rechecked both changes. All five calculations passed, bringing the total to 21 across eleven internal sessions.

The dependence condition matters even with two people, two tied photographs and three slots. Suppose both people share the same fair coin flip to order the photographs. Give the extra slot to the first person exactly when photo one comes first. Each person receives that slot half the time. Yet the first person always sees photo two and sees photo one only half the time. Independent assignment gives each photo probability 3/4.

The recheck included 440,640 strict price comparisons, 240 common budgets and a 32-writer example with three distinct response patterns at all six panel sizes. The public [allocation tests](../test_reuse.py) and [writer tests](../test_writers.py) check the implementation separately. These checks assume fixed responses, the stated accounting rules and a positive pooled failure count. They give no guarantee about the best adaptive policy or future writers.
