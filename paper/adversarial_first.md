# Adversarial reading before revising the cost comparison

**FAIL** · `unresolved_critical` · 2026-12-12 UTC

6 issues. 0 answered by the text, 4 partial, 2 unresolved.

Two separate ARIS model sessions reviewed the same earlier manuscript (PDF SHA-256 cf4ab1bca128fd4c6f4bc38fdd6f536b79603c9719cf8cb1a4c2c9d3fbc3eee4). Neither received the earlier reviews. The second received the first memo. Both used GPT-6-Astra at ultra effort within the same model family as the drafting assistant. This is a provisional internal check. It does not constitute external peer review.

| Role | Session |
|---|---|
| Rejection case | `adversary1` |
| Adjudication | `judgement1` |

## Rejection memo

> I recommend rejection because the paper creates its review bottleneck by withholding a cheaper, decisive measurement. Each handwritten photograph already exists, both candidate labels are known, and one query to the same frozen model reveals whether the case failed (sections/design.tex:5–7,16–21). After the shared blank check, evaluating all N handwritten photographs therefore recovers every failure in N calls. The headline ranking spends those N calls on printed edits before reviewing a single photograph, then spends another K calls to recover 60.29% and 54.05% of failures (tables/primary.tex:9,19). The same dominance holds for every pilot draw in Proposition 1. Filter queries every case at its chosen opacity or starts with a full pass at 32, so even perfect cache reuse leaves at least N distinct screening calls (supp/exact.tex:14–17). Preserving Search’s inclusion probabilities merely reproduces a discretionary allocation that exhaustive evaluation makes unnecessary. To justify that allocation the authors need a setting where acquiring a handwritten outcome carries a separate, measurable expense. They supply no measured prices and chose a tenfold premium after inspecting results (supp/allowance.tex:22–23). Even at that premium, full printing loses 3.72 and 4.45 recall points to spending the same budget on blank-ranked reviews (tables/budgetci.tex:3,7).

## Adjudication

### Point P_1: The review limit is imposed
**Attack claim**: Both labels and every handwritten photograph are already available. One model response settles each eligible case, so withholding those responses creates the apparent scarcity of review slots.
**Verdict**: partially_answered
**Evidence (or lack of)**: `sections/design.tex:5–7,16–25` intentionally withholds outcomes to measure transfer. That purpose is defensible. Even within print decisions, changing the order gains 1.97 and 3.71 points (`sections/results.tex:18`). The lists published before retrieving scans concern separate composites (`sections/writers.tex:2–3`). Neither experiment establishes the time limit invoked for the original photos in `sections/intro.tex:8`.
**Severity if unresolved**: critical
**If unresolved, recommended fix**: Introduce the top fifth as a threshold for measuring how strongly failures concentrate in the ranking and remove the suggestion that reviewers can access only that many photos.

### Point P_2: Direct evaluation dominates full printing
**Attack claim**: After the shared blank check, direct evaluation recovers every failure in N calls. Full printing spends N calls before the K reviews that yield just 60.29% and 54.05% recall.
**Verdict**: partially_answered
**Evidence (or lack of)**: `sections/spending.tex:3` explicitly concedes the equal-price result. At the common allowance, `supp/allowance.tex:9–11` and `tables/allowance.tex:2–6,9–13` show 100% for direct review and confirm both reported print recalls. The intentional fixed-K comparison in `sections/intro.tex:2` measures ranking quality, but it cannot justify spending the extra calls to discover failures.
**Severity if unresolved**: critical
**If unresolved, recommended fix**: Put the direct comparison beside Table 1, showing that on B/32 SCAM direct review finds 343 failures in 1,134 calls while full printing finds 165 in 1,361 (`tables/primary.tex:2`, `tables/ordering.tex:2`).

### Point P_3: Every Filter draw pays for a full screen
**Attack claim**: Even perfect pilot reuse leaves Filter with at least one distinct screening call per case on every draw, exhausting the cost of direct evaluation before any handwritten review.
**Verdict**: still_unresolved
**Evidence (or lack of)**: At a lower index Filter asks every case there, and at 32 Search asks every case at full opacity (`supp/exact.tex:14–17`, `sections/search.tex:19`). Cached entries already cost calls. Thus Filter plus review costs at least N + K per draw. The observed mean screening costs alone are 2.04N and 2.56N (`tables/certcost.tex:1–2`).
**Severity if unresolved**: major
**If unresolved, recommended fix**: State the per-draw lower bound beside Proposition 1 and report total calls including K reviews for Search, Filter and direct evaluation in Table 4.

### Point P_4: The value of preserving Search
**Attack claim**: Reproducing every inclusion probability preserves a discretionary allocation. Exhaustive evaluation removes the need to choose among cases, so exact agreement alone offers no demonstrated benefit for finding failures.
**Verdict**: partially_answered
**Evidence (or lack of)**: The authors intentionally distinguish individual allocations from aggregate recall (`sections/exact-filter.tex:16–17,27`). Sample moves 1.28 and 2.25 slots on average at lower cost (`tables/certcost.tex:1–2`). Proposition 1 establishes a defensible guarantee for a fixed allocation (`sections/guarantee.tex:1–2`). The manuscript identifies no downstream decision requiring that allocation when every outcome is accessible.
**Severity if unresolved**: major
**If unresolved, recommended fix**: Limit the conclusion about query savings to computing a specified Search allocation and identify the practical consequence of allowing Sample's measured changes if exactness is claimed to matter in use.

### Point P_5: No measured review premium
**Attack claim**: The proposed exchange rate of ten print calls per handwritten review was chosen after seeing results, with no measurement of an extra expense for obtaining a handwritten outcome.
**Verdict**: still_unresolved
**Evidence (or lack of)**: `supp/allowance.tex:22–23` confirms both facts. `supp/review.tex:28–31` derives a break-even price. Selection timing excludes handwriting (`supp/timing.tex:11–12`). Reusing one list for 32 writers improves mean recall at equal call prices, though pooled recall falls (`tables/weightcost.tex:6`). That separate experiment assigns no collection cost (`supp/reuse.tex:25–26`) and supplies no measured premium for paired photographs.
**Severity if unresolved**: critical
**If unresolved, recommended fix**: For any real-world savings claim, measure the incremental cost of acquiring and scoring each handwritten view and fix the comparison budget before evaluating new cases.

### Point P_6: Full printing loses even at tenfold cost
**Attack claim**: Even under the selected premium, spending the full allowance on blank-ranked reviews beats the headline full-print policy by 3.72 and 4.45 recall points.
**Verdict**: partially_answered
**Evidence (or lack of)**: `tables/budgetci.tex:1–7` confirms both losses, with both word and object intervals below zero. The 40% policy gains 2.01 and 3.77 points. That distinct allocation leaves the objection to full printing intact. At fivefold cost blank leads every printed policy on average (`supp/allowance.tex:23`).
**Severity if unresolved**: major
**If unresolved, recommended fix**: Report the full-print losses alongside the partial-print gains in the main text and show how the preferred allocation changes at prices one, five and ten.

## Summary
Total rejection points: 6
- answered_by_current_text: 0
- partially_answered: 4
- still_unresolved: 2

## Net assessment
I would sustain the objection to using these methods to save calls when finding failures on the paired photographs. Direct evaluation wins on both cost and recall. The paper survives this attack as a study of transfer across renderings. Its headline recalls describe concentration at a fixed quota, and Proposition 1 concerns the cost of reproducing Search. Neither result establishes an economical review procedure. The introduction and conclusion leave that distinction too easy to miss.

## Top action items (in priority order, max 3)
1. Present the fixed-quota transfer question and the direct-evaluation baseline together in the abstract and first results table.
2. Show total calls for the binary selectors, including the per-draw lower bound, and name Search as the comparator for every savings claim.
3. Put the full and partial pricing results side by side and reserve practical savings claims for a prospective comparison with measured acquisition costs.

## Response

The criticism identifies an important boundary. The quota measures concentration. On a single already available handwritten view per scene, direct evaluation is decisive and uses fewer calls than a full print pass followed by review. The premium of ten was a sensitivity setting. No measured acquisition premium supports it.

We retain this finding and the rejected draft's digest. The next revision will put direct evaluation beside the headline, account for final calls in the binary comparison and give the full losses beside the partial gains. A [new test](../workflow/second_panel.md) has a shared budget across writers with choices fixed on the first panel. Its outcome is still unknown at the time of this response. The [timing design](../workflow/direct_clock.md) will include final scores and hit counts. It will not measure the price of human work or taking a new photograph.

The [machine-readable record](KILL_ARGUMENT.json) identifies the versions of the manuscript, figures and bibliography examined.
