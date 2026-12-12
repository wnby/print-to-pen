# Does a short greedy answer give the same decision?

## Motivation and timing

The original [Qwen](handoff.md) and [SmolVLM](smol.md) measurements compare two specified next-token logits without generating text. Keep those measurements and the published lists unchanged. In the 1,732 prompt records from [SmolVLM's selected pairs](https://github.com/wnby/print-to-pen/commit/e01b145), 539 unrestricted winners are token 19842, which decodes as a space followed by `Answer`. Another 409 and 784 are the scored options. All Qwen results and the selected SmolVLM pairs are known. The remaining SmolVLM measurement is running. We have not read its intermediate answers or run a continuation. This is a separate **exploratory** follow-up.

## Fixed inputs

Use the 2,162 scenes, blank and handwritten views, both orders and both decoders. These are 8,648 prompts per model. Printed inputs have no role in the target event for a fixed historical list and receive no new calls. Keep the literal question, label pairs, released chat template, image processors, resolution, dtype, model revision and option-order batch fixed. Use the vocabulary argmax at each step, with the first ID in a tie. Take no samples and perform no beam search. Use the cached first winning token from the original run when it is already one of the choices. Where either order requires additional tokens, reprocess both orders in the original batch. Check the first winners against the original records and report any mismatch and any change in the recorded choice logits. A changed winner invalidates a continuation of that record. If needed, use an uncached full forward pass to recover the original first decision. Document technical deviations.

## Read a prefix

Allow at most **six new tokens including the first**. Decode the prefix with the checkpoint tokenizer after each token without removing special tokens or cleaning spaces. Stop at the first recognized prefix or the end token. Strip outer whitespace. Accept only an uppercase A or B standing alone, or after the literal `Answer` or `Answer is` followed by whitespace or a colon. The colon can have surrounding whitespace. The exact full-match expression after stripping is

```text
(?:Answer(?: is)?(?:\s*:\s*|\s+))?([AB])
```

Record every retained token ID, the successive greedy scores for extended answers, the recognized choice or an unresolved status and whether the first two scored logits tied. A recognized prefix answers a two-choice question. We make no inference about later words or unrestricted descriptions. We do not run this parsing rule over unseen alternative templates.

## Compare outcomes

A new error in one order requires an explicit object choice on the blank and an explicit word choice in handwriting. Require that outcome in both orders for the main diagnostic. Unresolved responses cannot establish a new error and never remove a scene or a review slot. Count them separately. Compare with [the stable event from signed gaps](order_stability.md) measured on these exact pairs. Report each direction of event change. Count changes in individual prompt choices separately for initially tied logits and non-tied logits. Break out each view, and show the distribution of first tokens and answer lengths in the data files.

For each decoder and dataset, report the number of failures and those found on the frozen print and blank lists at the original budget. Include first and second object slot separately and the strict intersection. Include failure recall on all five historical lists and the uniform expectation. Use the same 4,000 paired word and 4,000 paired object draws for the strict print-minus-blank contrast. Report any undefined draws. If some answers remain unrecognized, additionally give the number of cases that could still meet the strict rule under favorable resolution of the missing choices. Compare the conservative count to this upper limit. Report all signs and both models. This comparison does not change the mean signed gap as the primary decoder measurement.
