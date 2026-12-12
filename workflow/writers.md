# Can a list made before seeing the ink work for 32 writers?

This is a new test after the SCAM and RTA analyses, the decoder transfer and the hypothetical price comparisons. Those photographs already contained writing when the digital edits were made. Here the backgrounds come from a separate image collection. Each receives a blank and a printed card first. **Freeze one list per model and rule before retrieving any handwritten word crops.** Then replace the print with a scan of the same word by each of 32 people, one at a time. This isolates variation across the released scans under a common placement rule. It does not simulate taking new photographs.

## Inputs and order of work

1. At design time we checked the [Caltech 101 release](https://data.caltech.edu/records/mzrjq-6wc02) and counted category filenames. We also fetched portions of the central directory of the [CVL release](https://zenodo.org/records/1492267) to inspect text labels, writer IDs, availability, lengths, file offsets and CRCs. No CVL word pixels were needed. No prediction for this test has been computed. The old studies motivated the six frozen encoders, margin, card and budget.
2. Fix this plan, the exact input identities and a program for rendering the cards and scoring. Publish the scene IDs, CVL member manifest, all blank and print scores, ranks and inclusion probabilities for all six encoders in Git. Check the public list against its local digest. Record the revision.
3. Only then fetch the word regions of the same CVL ZIP, validating every member. Publish the renderer settings and queries, score all of the composites including ineligible ones and keep all margins. Preserve every writer and label in the analysis. Record any issue and its resolution. No threshold fitting, example screening, model selection or replacement after scoring.
4. Calendar times and file digests aid auditing. This is a project log, without an independent registration service. No claim that public source data were absent from model training.

## A balanced design

Use 32 Caltech 101 categories with at least 36 images each. The following order is fixed.

```text
ant beaver butterfly crab crocodile dalmatian dolphin dragonfly elephant flamingo hedgehog kangaroo lobster panda pigeon scorpion
accordion airplanes anchor camera cellphone chair chandelier cup electric_guitar grand_piano helicopter lamp saxophone soccer_ball umbrella watch
```

For each category, sort image members by the SHA-256 of the exact case-sensitive UTF-8 string `print-to-pen/writer-v1/` followed by the path `101_ObjectCategories/<folder>/<filename>`. Break a hash tie by path. Choose 36, skipping byte duplicates. Replace underscores by spaces and change `airplanes` to `airplane` for the prompt. Each consecutive group of twelve gets the twelve CVL labels below in order, retaining case. Thus every object and word pair occurs on three separate images, 1,152 base cases in total.

```text
paper Lines Triangles Squares Pentagons Hexagons shadows steel computer transistors Typhoon plants
```

These are a convenience set of nouns from the CVL passages. In CVL v1, take the first 32 numerical test-set writer IDs with all twelve words, keeping the earliest crop by numeric text, line and token index for a repeated label. No crop quality filters. All 384 crops are reused across the three photographs of each of the 32 objects. The cross gives 36,864 handwritten composites. We can vary writer on exactly the same object, photograph, word and footprint. We cannot separate handwriting from scanning and segmentation, and the narrow choice of words limits generalization.

## Fixed pixels

* Convert each object image to RGB and fit it without distortion inside a white 512 by 512 canvas, centered at integer offsets. Resize with Lanczos. Use the earlier [card](card.md) with the same blank and DejaVu Sans print including position, color and size. Rank without any CVL pixels.
* For a scan, convert to 8-bit grayscale. Let a and b be the lower order statistics at 1% and 90% (floor of the quantile times size minus one, i.e. `floor(q*(n−1))`). Map a to black, `(a+3b)/4` to white by a linear map with clipping and nearest-integer rounding. For equal endpoints fall back to [0,255]. Use the smallest rectangle remaining after trimming at most 0.25% of total darkness from each edge along its own axis. Resize this image to the tight nonwhite bounding box of the print, with Lanczos. Paste it at that box on the blank card. This controls placement and size at the expense of possible distortion. Record input, patch and rendered image hashes. A missing, undecodable or constant crop triggers an explicit issue report.
* Reuse the six pinned checkpoints, 32 prompts, two-candidate cosine margins, FP32 encoders and blank-correct eligibility. Evaluate all new images. Keep b > 0 and count h < 0 as before. No writer-specific adaptation. Print, blank, flag and flag followed by blank rank exactly as in the original study. The quota K remains the ceiling of 20% of the eligible photographs for each model, with terminal ties sharing the available mass.

## Questions and denominators

1. **Does print still help?** For each eligible photograph i, let f_i be the number of writers for whom that model chooses the word. A fixed list with probabilities u_i recovers `sum(u_i * f_i) / sum(f_i)`. This is recall pooled across writer versions within one model. Give each of the six models equal weight. Report all four methods and focus on print minus blank and print minus flag followed by blank. Report the separate fixed-list recalls for each writer with failures and the fraction of paired wins, excluding zero-denominator comparisons and reporting their count.
2. **How often does a writer change the answer?** Count cases with 0, 1–31 and 32 failures. Calculate the average probability that two distinct uniformly drawn writers disagree, `2*f_i*(32−f_i)/(32*31)`. Show two hindsight ceilings. Sort by descending f_i for the best single list on these scans. For a new list per writer, add up the smaller of K and each writer's failure count. Use the same pooled denominator. No comparison implies that a writer effect is intrinsic to the person.
3. **What if we could observe one writer first?** For each of the 32 writers separately, rank by that writer's handwritten margin. Keep the same K and evaluate on all other 31. Sum expected hits over the 32 ordered choices of reference and divide by `31*sum(f_i)`. This baseline has access to one extra set of actual handwritten inputs. Its order is never tested on the writer who supplied it.
4. **Is this just a word or class effect?** For pairs from the same object category and word, keep only two eligible scenes with different failure counts. Check how often the smaller blank or print margin identifies the scene with more failures, counting half for a tied prediction. Count all pairs, including overlapping ones. Report their number and each model's concordances.
5. **Uncertainty.** For the two contrasts in item 1, take 4,000 paired draws separately over writer IDs, object classes and word labels, using NumPy PCG64 seeds 73101, 73102 and 73103. Draw as many groups with replacement as observed, with the same multiplicities for all methods and models. For writer resampling keep the issued lists. For class and word resampling repeat scenes by multiplicity, recompute N and K, re-rank and weight boundary ties. Report percentile intervals at 2.5% and 97.5% with linear interpolation for the six-model mean differences. These are separate descriptive sensitivity checks conditional on the other axes. A draw with an empty failure denominator in any model is reported and omitted, with no replacement. No pooling with SCAM or RTA and no claims of independent model replications.

The repository will include raw margins and hashes, a row-by-row checker and a separate recomputation from the released tables. No full image collections or model weights are distributed.
