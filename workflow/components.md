# Does print travel better as a flag or as a score?

**Status.** Retrospective. We have seen the completed paired study, the two decoder experiments and the [earlier fixed-pool comparison](score_source.md). A paper review identified an ambiguity. Scores beat a blank-margin ranking at home, but in some cases lose to it on a different model. Which part changes, the flag or the ordering within each decision? This check uses existing scores and adds no new images or model calls.

## Question

Let B order by increasing blank margin. Let T put negative print margins first, then sort each of the two groups by increasing blank margin. Let P order by increasing printed margin. Define R as recall at the original review quota. Compute the exact decomposition in points

```text
100 [R(P) − R(B)] = 100 [R(T) − R(B)] + 100 [R(P) − R(T)].
```

The first term measures how prioritizing flagged cases changes the blank list. For one source the second term changes only the order within the two groups. The identity is algebraic. No term estimates a causal effect on model predictions.

## Rules and scope

* For each dataset and target, keep only the target's correct blanks. Count its handwritten failures and set K to the ceiling of one fifth of that pool. Reuse all directed pairs among the twelve aligned models. A single source orders every target-eligible case, including those it failed with the blank. Split ties at the boundary equally.
* Repeat the original paired contrasts. For the six initial encoders take the mean of the six diagonal gains (own) and the mean of the 30 directed gains between different encoders (borrowed). For each decoder use its own scores or the aggregate of the original six encoders. Keep the historical B and P exactly as released.
* For **aggregate T only**, compute each encoder's twice-midrank by (`p >= 0`, `b`) over the complete collection. Sum the six twice-midranks and break ties by the original SHA-256 order. Filter the resulting list by the target's blank successes. This extra list was **never part of the advance forecast**. A sum of tiered ranks need not preserve the flags of any single encoder. For that reason also show the average of the six individual encoder contrasts on each decoder target. The average of recalls and recall of aggregate ranks are distinct.
* Keep all rankings fixed when resampling. Reuse the 4,000 word and 4,000 object count vectors per collection. Share counts across sources, targets and components within a draw. Recount N and failures, reassign K and reselect by multiplicity. Save own, borrowed and own minus borrowed for all components, both versions for each decoder, and the numbers of undefined draws. Report paired central 95% intervals, omitting only whole draws with an undefined contrast. Retain both collections, both decoders and both signs. No pooling across collections, model sampling or multiplicity adjustment.
* Verify that P minus B and its original paired draws agree with the published fixed-pool results. Rebuild all single-source counts and the new aggregate from raw scores with a separate implementation. Check that own T matches the earlier primary and decoder tables and that both components sum to the total change before rounding.

This check addresses performance under a change of source with the target pool held fixed. It does not evaluate advance selection on all scenes or give any strategy the target's handwriting at selection time.

## Additional comparison

After seeing the two changes, we added their **paired difference**. For each draw let A be T minus B and C be P minus T. For each term form a loss by subtracting the borrowed gain from the own gain. Subtract the loss in C from the loss in A using the same draw for all four gains. A positive difference means more of the drop occurs in the first step. See [component_balance.csv](../results/component_balance.csv). This exploratory comparison uses the same counts and intervals. Its purpose is to avoid inferring that two effects differ from their separate intervals.

On SCAM, the six-encoder contrast is +5.00 points with a word interval of [2.41, 7.65] and an object interval of [2.27, 8.03]. On RTA, the estimate is +2.04 and both intervals include zero. The terms depend on the chosen intermediate list T. Other paths through the same three rankings would answer different questions.
