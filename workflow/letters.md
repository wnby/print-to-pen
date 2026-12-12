# Separating letter order from glyph orientation

This is an exploratory control. The paired print, fixed card and patch studies have already been seen. In particular the drop in recall after reflecting a whole word could be due to the change of letter order, the change of orientation of individual letters, or a combination. We specify this comparison before measuring the new images. At design time we checked the character set, dimensions and the number of palindromes. Each inferred box permits a cell width of at least two pixels, and eight RTA scenes use the palindrome DVD.

## Intervention

Use every blank, its competitor string, and the bounding rectangle from the [relocation protocol](relocation.md). As before, the supplied print determines the geometry. The handwritten pixels and outcomes have no role in making or scoring these edits. Keep spaces and case. Divide the rectangle into as many equal-width cells as there are characters, rounding cell width down and centering the resulting carrier horizontally. Use the full box height. The background color is the channelwise median from that region of the blank, rounded down. Use black ink for a sum of median channels of at least 384 and white ink otherwise.

Render the string in DejaVu Sans Mono with upright glyphs, a common baseline and a common vertical crop. Each glyph has its own equal-sized tile. Resize before applying either intervention. Render four variants and keep the original labels for all predictions.

| Code | Sequence | Individual tiles |
|---|---|---|
| U | original | upright |
| R | reverse | upright |
| G | original | reflected horizontally |
| M | reverse | reflected horizontally |

The last condition is a horizontal reflection of the entire U carrier. The R condition keeps every glyph upright. G preserves character order. All four variants must be permutations of the same RGB pixels in the same box at input resolution. Verify the permutations from bytes, retaining SHA-256 hashes. For DVD require U = R and G = M pixelwise, keep those cases in all results, and check their margins separately. Model preprocessing can mix neighboring pixels, so the permutation property only applies before preprocessing.

## Estimands

Score frozen encoders from the initial panel of six on all 2,162 scenes, in FP32 with the original text ensemble. Include each model's original blank-correct scenes. Rank by increasing signed object-minus-original-word margin, review 20% rounded up, and use fractional ties. Publish all four recalls per checkpoint and their unweighted panel means. Keep the original blank and supplied print as references. The primary **descriptive** comparisons in this control are U minus R (reverse order only), U minus G (reflect each glyph only), G minus R (difference between those two losses), and U minus R minus G plus M (interaction). Report U minus M, U minus supplied print and U minus blank as context. For each collection report paired percentile intervals with 4,000 common word resamples and separately 4,000 object resamples. Use the saved multiplicities, recomputing the ranking quota inside each sample. Preserve all comparisons regardless of sign or uncertainty. The interventions are designed after observing the earlier data and the intervals have no multiplicity correction.

The comparisons concern ranking transfer under a specific renderer. Altering character order or orientation can change local contours, spacing, readability and the model's semantic response. They do not identify a particular channel inside a model. Even U changes the supplied font and may reproduce the original rankings imperfectly. No hyperparameter is selected using the outcomes.
