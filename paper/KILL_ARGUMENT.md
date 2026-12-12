# Adversarial reading of Print to Pen

**WARN** · `unresolved_major_or_minor` · 2026-12-12 UTC

4 issues. 2 answered by the text, 1 partial, 1 unresolved.

Two separate ARIS model sessions reviewed the same [paper](full.pdf). Neither received the earlier reviews. The second received the first memo. Both used GPT-6-Astra at ultra effort within the same model family as the drafting assistant. This is a provisional internal check. It does not constitute external peer review.

| Role | Session |
|---|---|
| Rejection case | `adversary3` |
| Adjudication | `judgement3` |

## Rejection memo

> The paper leaves the value of spending a model call on print unresolved in the one measured setting where that investment could pay off. With one photograph per case, direct evaluation finds every failure for fewer calls than either full print screening or the exact filter (sections/primary-table.tex:3, sections/exact-filter.tex:25). The practical case therefore rests on the 32-writer comparison highlighted in the abstract (sections/intro.tex:2). Here the only baseline that learns from handwriting spends its entire initial budget on one writer and applies that writer’s ranking to everyone else (supp/reuse.tex:26). This discards the central opportunity created by the experiment itself. The second panel reuses each of 384 scans across 64 photographs, and every encoder has at least 763 initial calls (supp/new-panel.tex:15–16, tables/secondhits.tex:1–6). A direct policy can test each scan on one difficult eligible photograph, estimate its effect by subtracting the blank margin, and use that shift to rank the remaining photographs for each writer. Every pilot failure counts toward discovery. Print’s pooled lead over First amounts to 56.37 expected hits in 34,096 calls (tables/secondhits.tex:8). Without testing a policy that exploits this repeated use of each scan, the comparison cannot establish whether the printed proxy earns its cost.

## Adjudication

### Point P_1: Direct testing dominates full screening for one photograph
**Attack claim**: When each case has one handwritten photograph, direct testing finds every failure in fewer calls than either full print screening or the exact filter.
**Verdict**: answered_by_current_text
**Evidence (or lack of)**: On B/32 SCAM, direct testing finds 343 failures in 1,134 calls, while full screening finds 165 in 1,361 (`sections/primary-table.tex:3`). Filter requires at least N + K calls (`sections/exact-filter.tex:25`). The abstract states the disadvantage and the conclusion recommends direct testing (`sections/intro.tex:2`, `sections/checks.tex:11`).
**Severity if unresolved**: major
**If unresolved, recommended fix**: Retain the explicit distinction between the cost of reproducing Search and the cost of finding failures directly.

### Point P_2: First learns a shared ranking from just one writer
**Attack claim**: The only direct baseline that learns from handwriting spends all N initial calls on one writer, then applies that writer's ranking to every remaining writer.
**Verdict**: partially_answered
**Evidence (or lack of)**: First credits pilot hits and averages all 32 choices of first writer (`supp/reuse.tex:26`, `supp/new-recall.tex:18`). Blank uses no handwriting feedback and Pick selects among existing rules (`supp/new-panel.tex:19`). A shared list is an intentional, defensible restriction for ranking scenes (`supp/writer-change.tex:25`). It cannot establish how best to spend calls when priorities may vary by writer.
**Severity if unresolved**: major
**If unresolved, recommended fix**: State alongside the equal-call comparison that all evaluated rules reuse a common ordering across the writers still to be tested.

### Point P_3: A feasible pilot for every scan remains untested
**Attack claim**: A direct policy can test every scan on one difficult eligible photo, count those failures and transfer each scan's handwritten-minus-blank margin to other photos for that writer.
**Verdict**: still_unresolved
**Evidence (or lack of)**: Each of 384 scans appears on 64 photos before eligibility (`supp/new-panel.tex:16`). At most five photos are ineligible per encoder, so every scan has at least 59 eligible placements. A pilot costs 384 of 5,659–5,695 calls (`tables/secondhits.tex:1-6`). No reported rule tests this transfer. The related margin fit estimates one coefficient per checkpoint (`supp/attenuation.tex:12-16`).
**Severity if unresolved**: major
**If unresolved, recommended fix**: Replay one lowest-blank-margin photo per scan, count each pilot hit once, then split the remaining N + 32K − 384 calls evenly across writers and rank untested photos by increasing blank margin plus the corresponding scan's observed shift.

### Point P_4: The pooled advantage is small and uncertain
**Attack claim**: Across 34,096 calls, Print gains only 56.37 expected discoveries over First, leaving little evidence of a reliable increase in total discoveries.
**Verdict**: answered_by_current_text
**Evidence (or lack of)**: The reported totals give 7,436.00 − 7,379.63 = 56.37 (`tables/secondhits.tex:8`). Both pooled intervals include zero, while both intervals for the equal-model gain of 4.38 points exclude zero (`tables/secondcontrast.tex:7`). The abstract reports both estimates and the conclusion describes the overall yields as nearly equal (`sections/intro.tex:2`, `sections/checks.tex:11`).
**Severity if unresolved**: major
**If unresolved, recommended fix**: Include the pooled hit difference and its uncertainty beside any recommendation about total discoveries.

## Summary
Total rejection points: 4
- answered_by_current_text: 2
- partially_answered: 1
- still_unresolved: 1

## Net assessment
The paper would survive this attack as a study of how well print ranks scenes for review. The missing comparison matters directly to the abstract's 32-writer result if readers use it to decide whether to pay for print. The reported advantage over First stands, but the value of print against a direct policy that learns from every scan remains unknown. Feasibility alone cannot establish which policy would win.

## Top action items (in priority order, max 3)
1. Fix the pilot, tie and spare-slot rules before replay, then compare the scan-specific policy with Print and First at identical call budgets on both panels. Label this comparison retrospective.
2. Report per-encoder hits, equal-model recall and pooled recall with paired class and word intervals that recompute the pilot and subsequent allocations on each draw.
3. Separate the choice of a list before scans arrive from the spending decision once all scans are available.

## Response

The reported comparison asks how far one shared list goes. Before the scans arrive, a blank score or a printed score can order the photographs. Once scans are available, First learns one ordering from a single writer and earns credit for all of that writer's failures. It still gives each remaining writer the same ordering. The earlier choice among rules also preserves that restriction.

A separate ranking for every writer could use the repeated scans differently. The proposed scan-specific pilot is feasible. We did not evaluate it, so the results do not identify the best use of calls after all scans become available. The [prespecified comparison](../workflow/second_panel.md) and the [reported counts](../results/second_overall.csv) remain unchanged. A retrospective test of that pilot would have access to outcomes already examined.

On the second panel Print recovers 7,436 of 12,665 failures. First recovers an expected 7,379.63. The difference of 56.37 is 0.45 percentage points when pooled. Both pooled intervals include zero. The 4.38-point difference in the abstract gives each model equal weight. The two comparisons address different choices about whose errors to count.

The [machine-readable record](KILL_ARGUMENT.json) identifies the versions of the manuscript, figures and bibliography examined.
