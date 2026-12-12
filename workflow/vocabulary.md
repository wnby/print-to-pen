# Exploratory scope check | Removing the supplied label pair

This plan follows the original binary experiments. It precedes scoring a larger candidate set. The released label strings and counts have already been inspected. The encoders, scenes and feature caches are shared with the main experiment.

Each checkpoint sees a fixed, collection-specific candidate list, the sorted union of the exact object and word strings. This gives 801 distinct strings on SCAM and 100 on RTA-100-Triplet. Do not merge synonyms. No per-case class or word is passed to the screening function. Use the six primary checkpoints and the 32-template ensemble.

Let c be the top class on the blank, with cosine scoring. Rank by the printed cosine of c minus the largest printed cosine among the remaining classes, smallest first. The baseline is the gap between the best and second-best class on the blank. Include a binary print change indicator (a change of winner first) and the top-two gap on print as controls. No handwritten data may enter any ranking.

* Full pool. Rank all cases without knowing either individual label at scoring time. A new error requires a correct blank and an incorrect top class on the handwritten image. A pre-existing error has zero reward and consumes a review slot if selected. This is intentionally a difficult setting. Correctness against the exact object string is required only during evaluation.
* Verified blank. Restrict to correct blanks first. This filter requires the object label. Among these cases test all wrong handwritten predictions as failures. Report separately how many are specifically the written class. The printed score is otherwise unchanged.

Keep the 20% review quota, fractional boundary ties, recall, precision, ceiling, AUROC and average precision. Repeat the paired print-versus-blank bootstrap under word and object resampling with 4,000 draws. The vocabulary stays fixed. A new classifier or unseen vocabulary would be a different task. This probe is descriptive and does not replace the original results.
