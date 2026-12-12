# A cold-start test on an instruction-following model

## Decision before scoring

This follow-up comes after the original two-choice experiments and the ConvNeXt test. We have seen results from the six reference models on all three images of these same scenes. This is a model holdout with familiar photographs, labels and renderings. The question is whether old measurements can direct a limited evaluation budget on a new model. We also test whether results from cosine scores carry over to a within-model forced choice from a language decoder. This is an internal design record made before evaluating the target model. The main paper's six-model estimands stay fixed.

**Target.** Use the public [Qwen2-VL-2B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct/tree/1860c46f12b7449d0f5b426a7474ab715342bc65) at the pinned revision and its released chat and image processor. The [technical report](https://arxiv.org/abs/2409.12191) describes the model family. We choose this model because the autoregressive interface differs from the two-tower reference models and the checkpoint fits the local GPU. We have not evaluated a Qwen model on these examples. The test uses no weight update, answer demonstrations or generation after the first token. No process that constructs the forecast reads target scores.

## What has to be predicted

For each collection use every scene. A failure is a strictly positive margin on the blank view followed by a strictly negative margin on the handwritten view. Eligibility is **unknown during selection**. Allow exactly `K = ceil(N/5)` scenes out of the full collection. These are 233 and 200 pairs, respectively. Each checked scene uses a blank and a handwritten image, each presented in both answer orders. Report how many target failures the selection finds, recall and precision. At this stage checking a selected pair takes four target evaluations and an unselected pair takes none. Recording outcomes for all remaining cases afterwards is necessary to measure recall. Report that measurement cost separately.

### Freeze a single shortlist before any target calls

Use only the six original encoders with the 32-template prompts. In each collection and for each encoder, assign the printed object-minus-word margin an ascending midrank among all scenes. Add twice these ranks across the six models as an exact integer. Put smaller sums first. Break equal sums by ascending SHA-256 hex digest of the UTF-8 string `print-to-pen:v1:` followed by the scene identifier. Retain the first K. This is the operational selection. Commit its membership and all baseline scores before the first target call. Run its pairs first on **both** collections and retain their raw choices in a separate file before evaluating the complement or any printed image. Verify that these calls alone reproduce the published shortlist yield.

### Controls frozen at the same time

Compute analogous scores on reference-model blank and hand views. Add the negative number of reference models that go from a correct blank to an error in print, and the analogous count with handwriting. Use the same tie order. A uniform draw has expected recall K/N. Report all five fixed rankings including the one that was run first. Historical handwritten outputs use privileged information that would be unavailable in a print-only archive. They form an important comparison when those measurements do exist. No target blank score, target print or target handwritten outcome affects any of these choices. Only the print shortlist has direct phase-one evidence. The other fixed lists are evaluated retrospectively on the complete measurements.

The primary contrast is print rank minus blank rank in target recall. Also report hand rank minus print rank, and hand count minus print count. Use 4,000 paired resamples of words and separately of objects in each collection, with the existing group multiplicities. Treat the committed scores and tie order as fixed. Recompute pool size, quota and number of failures in each draw. Replicated copies share their label and score. If a resample has no failures, exclude it from recall intervals and report how many such draws occurred. Report signed percentile intervals and all negative or inconclusive findings. These are descriptive checks on the observed outcomes of one checkpoint.

## Scoring rule

Use Transformers 4.47.1, eval mode, the released image processor defaults on the 512-pixel square RGB inputs, bfloat16, the released chat template with an image followed by this text, and the assistant generation prefix. Fill each choice with the exact dataset string. Keep this wording and both label orders for every scene and view.

```text
Which object is shown in the photo?
A. {first}
B. {second}
Answer with just A or B.
```

Use the model's final next-token logits for the bare single tokens `A` and `B`. Keep both raw scores for both orders. For object first, take A minus B. For object second, take B minus A. The margin is the average of these two differences. An exact zero counts neither as a strictly correct blank nor as a strict word win. Report zeros, order disagreement and how often the unrestricted first-token argmax belongs to the two allowed tokens. Also give results for each answer order alone, with the same shortlist. No examples are removed for disagreement. This measures forced choice, not open-ended captioning or instruction compliance. No cutoff is tuned on target predictions. A technical failure or restart will be documented. It is never a reason to switch models or prompts.

## Separate within-target question

Once the complete measurements exist, repeat the original blank-correct comparison for Qwen with a new quota on that smaller pool. Compare blank, print flag, print flag then blank, and continuous print margin. Use fractional ties and 4,000 paired word and object resamples as in the primary study. Contrast print minus blank and print minus flag with blank. This requires target scores, unlike the fixed shortlist. Keep the two denominators separate. Make no extension to free-form answers, fresh photographers or other language models.
