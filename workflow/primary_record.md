# Primary experiment | Completed

The frozen six-encoder, two-collection comparison in protocol.md is complete. Its plan is Git commit 2c136cf9f63ef25ecba283a2335ba8a04b1ae161. Public dataset annotations fix the two candidate texts. A review target is a model error against that annotation on the paired photographic view, conditional on the model choosing the object on the digitally blanked view. The target is model-specific. Review is simulated, with expected random tie breaking.

The two raw ledgers in results/ have 13,944 SCAM and 12,000 RTA-100-Triplet records across six frozen checkpoints and two prompt settings. No encoder is fitted. There is one deterministic evaluation per setting. Checks run in test_metrics.py and the independent verifier verify_primary.py. The latter checks 288 rankings. The analysis uses the released SCAM templates in Transformers and a new screening task. It is not a reproduction of all scores in the source paper.

Preliminary claims for checking (own eligible pool, 32 templates, macro across six fixed checkpoints):

- At 20% review, failure recall with the print margin versus blank margin is 60.29% versus 50.23% on SCAM and 54.05% versus 43.81% on RTA-100-Triplet. All twelve paired directions are positive.
- Word-cluster bootstrap intervals for these two differences in percentage points are [7.39, 12.78] and [7.69, 13.02]. These are descriptive sensitivity intervals for a fixed panel, not simultaneous tests.
- Equal weighting of blank and print reduces mean recall relative to print by 2.26 and 1.72 percentage points. The sign need not hold for each checkpoint.

Additional activation checks and fine opacity scans have separate protocols and ledgers. They are outside this primary record. The four-step hard-decision replay is an exploratory extension.
