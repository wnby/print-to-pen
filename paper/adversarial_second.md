# Adversarial reading before specifying the unit of prediction

**WARN** · `unresolved_major_or_minor` · 2026-12-12 UTC

4 issues. 0 answered by the text, 3 partial, 1 unresolved.

Two separate ARIS model sessions reviewed the same earlier manuscript (PDF SHA-256 85e1eb75d573764a8c7cee4be3fcfed54597a6bf1b1c21e67e2303de4809b1a1). Neither received the earlier reviews. The second received the first memo. Both used GPT-6-Astra at ultra effort within the same model family as the drafting assistant. This is a provisional internal check. It does not constitute external peer review.

| Role | Session |
|---|---|
| Rejection case | `adversary2` |
| Adjudication | `judgement2` |

## Rejection memo

> The paper asks which handwritten notes will fool a model (main.tex:43, sections/intro.tex:2), but its prospective test is mathematically insensitive to which handwritten note causes each failure. Print assigns one score to a photograph and word, then reviews the same K photographs for every writer (sections/spending.tex:5–8). Let f_i count the writers whose versions fool the model on photograph i. For a fixed shortlist S, recall is exactly the sum of f_i over S divided by the sum over all photographs. Independently permute the 32 handwriting outcomes within every photograph and Print retains exactly the same recall, even if the identity of every failing writer changes. This distinction affects virtually the entire experiment. Across the six encoders on the stretched scans, only five photograph–model pairs fail for all 32 writers (tables/writerswitch.tex:1–6). Thus 19,321 of 19,481 failures occur on pairs where other handwriting succeeds (tables/weightmeans.tex:3). Within each such pair the proposed score ties every failure with every success. The photographed collections supply only one handwritten realization per scene (sections/design.tex:5–10), so they cannot resolve this ambiguity. The evidence establishes that some scenes are susceptible across writers. The conclusion that the model identifies which handwritten notes to check first (sections/checks.tex:11) requires discrimination that the prospective design rules out by construction.

## Adjudication

### Point P_1: The prospective recall measure ignores which writer fails
**Attack claim**: Independently permuting writer outcomes within each photograph leaves Print's recall unchanged, even if every mixed photograph acquires a different set of failing writers.
**Verdict**: partially_answered
**Evidence (or lack of)**: The shared ranking is intentional (sections/intro.tex:14, sections/spending.tex:5–6). With common inclusion probabilities $u_i$, recall equals $\sum_i u_i f_i/\sum_i f_i$, including cutoff ties (sections/design.tex:25–31, supp/writer-list.tex:10,30). The invariance follows. This design is sound for measuring discoveries from a reusable list. It cannot establish which writer's version will fail.
**Severity if unresolved**: major
**If unresolved, recommended fix**: Give the shared-list recall formula beside the prospective results and state explicitly which changes to writer outcomes it cannot detect.

### Point P_2: Almost all failures on stretched scans have a tied success
**Attack claim**: On the stretched scans, 19,321 of 19,481 failures share their photograph, model and print score with at least one successful rendering, leaving nearly every failure ambiguous within its scene.
**Verdict**: still_unresolved
**Evidence (or lack of)**: Only five photograph–model pairs fail for all 32 writers (tables/writerswitch.tex:1–6). Subtracting their 160 failures from 19,481 leaves 19,321, or 99.18% (tables/weightmeans.tex:3). The 90.22% concordance compares different photographs (sections/writers.tex:6). Within a photograph, every failure–success pair ties, earning exactly 50% under the paper's convention (supp/writer-change.tex:10).
**Severity if unresolved**: major
**If unresolved, recommended fix**: Report the mixed-case count and within-photograph concordance beside the 90.22% result, identifying the stretched panel as the source of both statistics.

### Point P_3: Each photographed scene supplies only one handwritten outcome
**Attack claim**: The two photographic collections cannot distinguish susceptibility of a scene and word from susceptibility specific to the particular handwritten version photographed there.
**Verdict**: partially_answered
**Evidence (or lack of)**: The authors intentionally rank triplets with one handwritten image each (sections/design.tex:5–10). Print gains 10.06 and 10.24 points over blank across scenes (sections/results.tex:16). That comparison supports prioritizing the available images. Matching a word or object still compares different scenes (sections/results.tex:53–54), so the design cannot isolate rendering-specific risk.
**Severity if unresolved**: major
**If unresolved, recommended fix**: Describe the photographic findings as ranking observed scene–word pairs and reserve claims about individual handwriting for a test with multiple physical renderings per fixed pair.

### Point P_4: The headline leaves the unit of prediction ambiguous
**Attack claim**: The title and conclusion invite readers to infer that Print identifies the particular handwritten notes that will fail, although the prospective evidence supports choosing scenes for review across writers.
**Verdict**: partially_answered
**Evidence (or lack of)**: The broad framing is deliberate (main.tex:43, sections/checks.tex:11). The abstract specifies scene review (sections/intro.tex:2), and the supplement distinguishes shared and writer-specific hindsight ceilings of 87.00% and 92.06% (supp/writer-list.tex:10,30, tables/writerlist.tex:8). Prioritizing notes across scenes is defensible. Identifying a failing rendering among alternatives on one scene is unsupported.
**Severity if unresolved**: major
**If unresolved, recommended fix**: Name scene–word pairs in the title and conclusion and explain that each selected pair receives the same priority for every writer.

## Summary
Total rejection points: 4
- answered_by_current_text: 0
- partially_answered: 3
- still_unresolved: 1

## Net assessment
The paper would survive this attack as a study of which scenes to review first. The broader reading of its headline would fail senior review. A shared list can recover many actual handwritten failures even when every version of a scene receives the same score. The memo establishes a real limit on what that result predicts. It leaves the measured yield of the shared list intact.

## Top action items (in priority order, max 3)
1. Align the title, opening question and conclusion around selecting scene–word pairs before seeing handwriting.
2. Show the shared-list recall identity and put the 99.18% mixed-case share and 50% within-photograph concordance next to the between-photograph result.
3. If retaining a claim about individual renderings, evaluate a score with access to rendering-specific information on held-out writers and compare failures with successes on the same photograph and word.

## Response

The shared score belongs to a scene and its competing word. It has no access to penmanship. Every version of that pair receives the same priority. We confirmed the mixed-case count by grouping the [original responses](../results/writer_hand.csv.gz) by model and eligible photograph. Five groups fail for all 32 writers. Subtracting their 160 failures leaves 19,321 of the 19,481 on photos with at least one successful rendering.

The revision will name the ranked pairs in the title, abstract and conclusion. It will state what happens to shared-list recall when outcomes move between writers and report the tied comparison within one scene beside the 90.22% comparison between scenes. These are consequences of the recorded counts and the original procedure. No new model runs or choices are needed.

The [current report](KILL_ARGUMENT.md) evaluates the revised manuscript.
