# Print to Pen | Analysis plan

This is a time-ordered research log for an ARIS-assisted study, not a registered report. The plan is recorded after reading the original papers and inspecting the public triplet schemas, counts, labels and model configurations, before scoring the benchmark images in this study. Prior work includes aggregate accuracies and paired confusion matrices (Westerhoff et al., Table 3). Changes after scoring will be identified.

## Question and competing explanations

Given the object and the misleading word, how well does a synthetic print test prioritize individual failures on matched handwritten photographs? A strong proxy should outperform knowing only the initial difficulty of a pair. The ambition is to test transfer of rankings at a fixed budget, beyond the known agreement of the two binary decisions. A second question asks whether attenuating the print response helps on both collections. More legible print could exaggerate the effect of handwriting, but attenuation could discard useful signal.

The audit is retrospective. Blanks and prints were derived from captured handwriting. We simulate hiding the handwriting scores. No claim concerns photography cost, a prospective detector, recognition in an unrestricted vocabulary, independent handwriting styles, or improved model predictions. All methods know the two labels. A budget counts reviewed handwritten outcomes, not the cost of generating their proxies.

## Units, scope and scores

* Use the released BLISS-e-V/SCAM and zer0int/RTA-100-Triplet without a learned image edit. Require the same numeric suffix, object and foil in exactly three views. Inspect missing or identical images, labels, counts and dimensions. Keep published object and word names. Use no private data.
* Freeze OpenAI CLIP ViT-B/32, B/16 and L/14, LAION-2B CLIP ViT-B/32, SigLIP B/16 and SigLIP 2 B/16 at 224 pixels. Revisions and checksums are in inputs.json. Use native Hugging Face preprocessing, evaluation mode, FP32, and the published 32-template SCAM text ensemble (normalize after averaging unnormalized features). Repeat with a single photo prompt. No encoder training or augmentation fitting.
* For each view the margin is cosine with the object minus cosine with the printed candidate. Let b, p, h be the margins on blank, matched digital print and handwriting. Analyze b > 0 to avoid crediting pre-existing errors. A new failure is h < 0. Report the full-sample counts, ties and sensitivity to a common support across models. Each model gets its own eligible population in the main audit. Summaries are arithmetic means across this fixed list of checkpoints, separately by collection.
* Never use handwritten pixels or their scores to rank the same test set. Any supervised transfer baseline learns on the other collection only. No choice among model, dataset, budget or interpolation coefficient on the basis of test outcomes will be called prospective.

## Primary comparison

Review K = ceil(0.20 N) of the N eligible cases in increasing order of predicted margin. Report recall (fraction of all handwritten failures found), precision, and the attainable recall ceiling min(K,F)/F for F failures. Allocate exact ties fractionally at the cutoff as the expectation over random tie breaking. Report an expected random order and the binary print flag with random order inside each group. The paired primary contrast is **print margin p minus blank margin b in recall**. The fixed secondary contrast is **midpoint (b+p)/2 minus p**. A positive result on just one collection is not evidence of a universal improvement.

Also show the budget curve (including 5, 10, 20, 40, 60 and 80 percent), AUROC, average precision, and the paired binary decisions. Check whether apparent gains disappear as budgets approach saturation. Describe absolute effect sizes and uncertainty, including negative contrasts. Do not use six correlated model outputs as independent replications.

## Diagnostic and transfer comparisons

1. Is the ordering informative beyond shared blank difficulty? Compare p with the isolated response p-b, and with a generic control retaining b and the printed change in object score but substituting the mean change for other candidate words (exclude the actual object and written label). Compare within the same written word, and separately the same object, including pairs within ten percentile points of blank margin. Include region area alone as an annotation-based diagnostic. SCAM supplies note area whereas RTA-100-Triplet supplies a box. Their areas are not interchangeable.
2. Test score interpolation b + a(p-b), a = 0, 0.1, ..., 1 without selecting the best a for deployment. Compare the midpoint to the margin of the pixel midpoint, defined as the average of preprocessed blank and print tensors. Include pixel fractions 0.25 and 0.75 as diagnostics. These are mathematical probes of model nonlinearity.
3. Fit a single response coefficient by least squares on eligible pairs on the other collection per model and prompt, clipping sum[(p-b)(h-b)] / sum[(p-b)^2] to [0,1]. Compare an L2 logistic regression (C=1, standardized source features b,p, with intercept) trained on that source. Evaluate both transfer directions without target fitting. Compare to simpler fixed scores. Source and target label vocabularies can overlap.
4. The 32-template ensemble is primary. Assess sensitivity with the single template 'a photo of a {}.', all-model blank-correct intersection and panels per checkpoint. Any follow-ups beyond this plan will be marked exploratory.

## Uncertainty and quality gates

* Paired cluster bootstrap with 4,000 draws of whole written-word groups, identical draws across scores and models within each collection. Recompute ranks and the budget for each resample. Report 2.5th and 97.5th percentiles for macro differences. Repeat clustering by object. The two analyses stress different dependencies. Neither accounts for arbitrary crossed dependence or unknown photographer clusters. Treat intervals as descriptive, not simultaneous tests or uncertainty over training a new model.
* Save per-triplet scores, full per-model tables, exact revisions and reproducible code. Cross-check primary results independently, inspect near-zero margins, and verify the original data bytes. Treat cross-collection differences descriptively, since capture and rendering both change.
* Main evidence goes in the paper. No hidden failed conditions. Figures must show examples of errors and successes, and use identical axis meanings between panels. Independently audit the bibliography, support for quantitative claims and the rendered PDF.
