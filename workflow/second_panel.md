# When one score can be shared across writers

## Question and order

A reviewer raised a decisive objection to interpreting concentration as savings. On one existing triplet per scene, asking directly about every handwritten image costs N calls. Printing everything and testing a fifth costs N+K. This arithmetic holds regardless of how concentrated failures are in that fifth. The [earlier reuse test](reuse.md) suggests a different setting. When 32 writers supply the same set of words, one printed score can inform 32 tests. The value varied widely by encoder. Can the first panel tell us which source of information to pay for on different photographs, categories, words and writers?

This is a follow-up after studying the first panel, both layouts, all six checkpoints, and both paired collections. We have inspected archive indices for availability and chosen the new labels. We have not scored these new pairs or fetched their CVL crops. We will:

1. Publish this design. Determine a single rule for each of the same six checkpoints using only the earlier results. Release those choices and the deterministic sampling code.
2. Measure the new blank and print responses. Publish all score lists, selections, model choices and the exact word and photo identities. Download and verify the public release before requesting the selected handwriting files.
3. Retrieve the 384 word files. Before scoring the whole panel, run the [timed comparisons](direct_clock.md) for B/32. Keep and publish the raw trial records first. No method sees another method's answers in those trials.
4. Measure all 147,456 handwritten responses, including ineligible cases. Score all four rules as well as the advance choice at the fixed budget. Retain every case, subject only to positive blank margin. No substitutions or retuning. A failed source check will be documented and resolved before scoring.

## Disjoint material

Use the same [Caltech 101 and CVL archives](../writer_sources.json). The first **8,192,000 bytes** of the CVL central directory, starting at offset 4,200,741,290, have SHA-256 `ef4cc4ef3995aec7deed87ad6d436636821e6a0950294ec2232131baaf42af61`. The prefix used for the first panel matches byte for byte. Select the earliest occurrence by numeric text, line and token for test IDs 0182 through 0213 inclusive. Use the following twelve words, distinct from the first panel's vocabulary. They are a convenience set of nouns available to these writers.

```text
sheet figures surface edges country fortune passage Vienna University Technology speed builder
```

Use these 32 new Caltech categories.

```text
Leopards bass brontosaurus crayfish emu gerenuk ibis llama mayfly nautilus octopus okapi platypus rhino rooster starfish
barrel binocular bonsai ceiling_fan ferry gramophone headphone laptop mandolin metronome pagoda pizza scissors stapler strawberry wheelchair
```

Apply the [original selection procedure](writers.md) with the salt `print-to-pen/writer-v2/`. Skip byte duplicates within the new set and against the first panel. Take 24 photographs per category, two rounds of twelve labels. Replace underscores with spaces and map Leopards, binocular and headphone to leopard, binoculars and headphones for prompting. Confirm disjointness by category, source bytes, exact word and writer ID. This gives 768 backgrounds and 24,576 handwritten composites. The four axes change together. We cannot attribute a difference to one axis. No claim concerns model training overlap.

Keep the original background, blank and print procedure. Use the [Fit](fit.md) renderer for all scans, preserving proportions up to integer rounding. Keep the two-class outcome, 32-template ensemble, model identities and positive blank eligibility. Score all photos, including every ineligible one, in the complete pass. Store the same pixel and measurement digests. An object and word are just the two candidates. A generic noun may describe part of a picture.

## Four policies under one call ceiling

Let N be the number of eligible photos on a checkpoint. At w = 32, allocate N + 32K model calls after the common blank queries with K the ceiling of N/5. The same responses reveal the model's decision and its unrounded margin. Field acquisition and historical training costs are outside this accounting.

* **Blank** orders by blank margin and spends the whole budget on handwriting.
* **First** scores every eligible image for one uniformly chosen writer. Credit its failures. Allocate the remaining 32K reviews to the other 31, ranking by the first writer's margin.
* **Print** pays N for printing and takes the first K by print margin on every writer.
* **Tier** pays N for the same inputs and takes the first K by flag, breaking ties with blank difficulty, as in the first panel.

For Blank and First split the remaining slots as evenly as possible, with extras given to a uniform subset. Ties share the quota uniformly conditional on the allocation. Compute expectations over rounding, ties, and all 32 possible first writers, using [the earlier formulas](reuse.md). The primary analysis uses w = 32 only. For one writer, direct evaluation covers every case with N calls.

## Choosing before the new panel

For each encoder independently, compute each of the four rules' expected recall at w = 32 on the first panel, first on Box and then on Fit. Print and Tier have exactly K slots per writer. Blank and First use their larger allowances. **Pick** the rule with highest arithmetic mean over the two layouts, breaking exact ties in the order Blank, First, Print, Tier. Freeze all six choices before making any model call on the new panel. Training this selector used complete results for the earlier photos. It is only available for these encoders. It neither sees which writer ranks highest on the new photos nor incurs a new pilot beyond the cost of the rule chosen.

## Comparisons and limits

Report the six sets of calls, hits, denominators and recalls, the six-model mean and pooled recall. Predefine Pick minus each fixed rule and Print minus each of Blank, First and Tier. Make no claim of superiority if the policies differ little or sensitive choices reverse the ordering.

Use paired cluster draws for the 32 object categories and the 12 words separately. Use 4,000 multinomial draws over sorted labels with equal probabilities using NumPy PCG64 seeds 86301 and 86302. Hold the 32 writers and all six choices fixed. Use the same count vector for every model and policy. Recompute N, K, eligible multiplicities, ranks, quota shares, all 32 reference outcomes and both ways of averaging. Report the 2.5th and 97.5th percentiles of paired differences by linear interpolation. Count and omit a draw if a model has no failures. Preserve the full point estimates and every draw. These describe sensitivity on a fixed panel. They do not establish results on an arbitrary new word, writer, checkpoint or photograph.

We will report whether the order selected on the first panel transfers, including its losses. The timed checks measure the particular implementations and machine. Neither this design nor the existing photographs identify a price for human review or physical image acquisition.
