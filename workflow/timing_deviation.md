# Timing audit and prospective correction

The first timing plan said the timed interval would include computing the rank. All calls to `pilot_rank` occurred within the clock, but this function memoizes an integer computed from `(N,K,a)`. After the warm-up, each measured pair therefore **looked up** the rank. This is a deviation from the stated timing boundary. It has no access to model outputs. No image decision or sample was reused across trials. The warm-up calls themselves were recorded as trial -1 and excluded from every summary.

The issue was identified after [the tenth checkpoint](https://github.com/wnby/print-to-pen/commit/f814be5) and during the first checkpoint of the nine-model timing replication. For comparability, retain every run as measured. All ten warm-rank series use an identical cache policy. The revised entry point adds support for the two OpenCLIP encoders. The original code for the tenth checkpoint is preserved in that commit.

## Separate measurement with the rank recomputed

After completing the nine-model run, repeat **only the originally planned tenth-checkpoint comparison** with the same apparatus and predetermined draws. Clear the arithmetic cache before starting the clock for each sampled call and verify a cache miss. The timed region includes drawing the sample and evaluating the hypergeometric tail from scratch. Keep the full-first method unchanged. Perform every pair even if it reverses the original trend. Save the output in `results/timing/recomputed/`, with the same pairing, raw data and checks. Compare timing summaries, decision signs and inclusion weights against the first run. Report both runs separately. Elapsed times come from different sessions, so their difference cannot isolate the cost of the arithmetic.

## Run records

The two MetaCLIP B/32 runs and the nine-model panel ran in separate processes. The published configurations, requests and weights cover all planned trials, including warm-ups. No contemporaneous log tracks process restarts, background GPU use or system changes throughout each session. Matching software versions cannot rule these out. Treat timings as descriptive for this machine. This matters especially for the three panel medians within 0.001 of parity.
