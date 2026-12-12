# Can a second implementation reproduce the writer test?

We add one numerical check using OpenAI CLIP ViT-B/32, the model used in the [earlier CPU check](opening.md). This is a repeat on the same input material. It cannot increase the number of independent test cases. We planned the repeat after publishing the rankings and inspecting the images, during the first GPU pass over handwriting. All original measurements, contrast definitions and lists stay fixed.

## Repeat from pixels

Use a CPU-only PyTorch installation with Transformers 4.47.1, Pillow 11.3, NumPy 1.26.4 and Matplotlib 3.9.4. The machine and the archived model parameters stay the same. Rebuild every photo and word card with the distinct implementation used in [the input check](../verify_writer_inputs.py) and [the Fit check](../verify_fit_pixels.py). Read only the two design tables, released source images, templates and model files. Do not load prior margins, ranks, features or rendered images in the measurement program.

Process all 1,152 photos in file order with one blank, one print and both versions for every writer. This gives 76,032 unrounded measurements including photos that will be excluded by the blank decision. Use batches of 22 images in mixed order within a photograph. Compute two cosine similarities separately after encoding one label at a time over all prompts. Save their difference and the SHA-256 digest of each input RGB array. Save the code identities, versions and file digest separately.

## Compare without replacing results

* Compare every input digest, margin and decision to the corresponding observation in the GPU ledger. Report maximum absolute differences by view and count sign differences. Treat a tie as a separate outcome. Include both sides of a change.
* Recompute eligibility, ceiling quotas, first tie ranks and fractional selections from each device's own blank and print scores. Count changes of order and review probability separately. Inspect all four original methods.
* Recompute pooled recall, conditional on each device's own inputs and failures, in the two layouts. Give both numerators and denominators. A shift in the ordering can leave a fixed list unchanged. A shift in decision can affect recall even if the list stays fixed.
* Publish all results including any changes. These are diagnostics of numerical stability on a single checkpoint. Both implementations still share the released inputs, tokenizer and model library.
