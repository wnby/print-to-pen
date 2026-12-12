# Measuring selection time across the original panels

Written after the single-checkpoint check in [timing.md](timing.md) and before timing any of the nine earlier checkpoints with this procedure.

That check raised a specific problem. The sampled rule used at least as many image decisions on average for MetaCLIP B/32 on both collections. Its median time ratio near one cannot tell us whether query savings, when present, survive batching and extra sequential rounds. The earlier dense results give reasons to expect both directions. We will test all nine checkpoints to avoid choosing one favorable example.

## Fixed design

- Repeat the apparatus in [timing.md](timing.md) for each of the six original and three additional checkpoints. Use their exact encoders and preprocessing from the dense study. Recompute text features. Process a single model at a time, both collections, both policies, in the order B/32, LAION, B/16, SigLIP, SigLIP 2, RN50, DataComp, MetaCLIP B/16, L/14. Report any restart or system change.
- Keep identical seeds, 32 pilot cases, target rank from the same hypergeometric calculation, 12 measured pairs per pool, one warm-up pair and alternating order. No policy receives the dense ledger. Preserve raw times with run order, every additional query, marginal scores, inclusion weights and fresh endpoint scores. Compute handwriting only after the model's selections have been saved. Compare the signs to the dense ledger afterwards. Keep any discrepancies visible. Use live decisions for the timing comparisons.
- Report both median times, median paired time ratio, number of faster pairs, mean recall, mean absolute recall difference, mean cost and mean rounds for each model and collection. We also count the pools where the median paired ratio is below one in each panel. Inspect variation across pairs against the query ratio. Keep all 12 measured pairs, including slow trials. Do not pool MetaCLIP B/32 with the nine. This is an exploratory timing replication using previously studied images.
- Use the same timing boundaries and device. The timing unit is a complete local selection under the fixed batching rule. Absolute wall times can vary between runs. Repeated pairs on one system are not independent samples of hardware or new scenes. A ratio near one is descriptive, with no formal equivalence or speedup test.
