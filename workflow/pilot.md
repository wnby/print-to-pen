# Exploratory follow-up | Can one global opacity suffice?

This control was added after the full main experiment, the four-bit screen and inspection of early dense paths including B/32. It is not a new confirmation set. No pilot-screen results have been examined at the time of writing. We retain the original five-split rule and the source-selected single-probe control.

For the 20% budget draw 64 eligible cases uniformly without replacement, independently of handwritten outcomes. Ask all 64 at full strength. Starting with [0, 32], ask every pilot case at the integer midpoint five times. If the number choosing the written word at a step reaches at least 20% of the pilot, move the upper endpoint to the midpoint. Otherwise move the lower endpoint. Of the six visited strengths, choose the one whose fraction of flags is closest to 20%. Prefer a higher opacity on ties. Score the rest of the pool with only this choice, reuse the pilot bits at that strength and break ties uniformly. A run costs N + 5 times 64 decisions excluding shared eligibility. Report mean recall and calls over panels separately. Repeat with 256 fixed random samples, plus 16 and 128 cases as cost sensitivity. This variation probes pilot selection only.

For each grid index j, compare observed flags to the indicator that the independent search bin is at most j. Denote the number of mismatches by E and the observed number of flags by M. An outcome-free bound on the absolute recall gap to five-split search is min(1, (abs(M-K) + E)/F). It follows from the triangle inequality via the two flag vectors and equal review totals, including uniform ties. Check it on all 32 levels at every reported quota and every checkpoint. Measure its looseness. This is a finite comparison of two review orders, without a guarantee of either one's accuracy.


## Clarification after audit

The selection rule uses no target outcomes. In the original wording above, "outcome-free" applies only to counting disagreements in the numerator. Expressing the certificate in recall units also requires the total number of failures F. This is a retrospective bound. We retain the earlier wording as part of the dated record and give the corrected scope here and in the paper.
