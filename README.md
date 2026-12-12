# Print to Pen

**Where Does Handwriting Fool a Vision–Language Model? Ranking Scene–Word Pairs with Printed Text**

wu hao yang · ARIS-assisted course project · CVPR 2026 author kit

[**Read the paper and supplement**](paper/full.pdf) · [Download PDF](https://github.com/wnby/print-to-pen/releases/latest/download/Print_to_Pen_wu_hao_yang.pdf) · [Article only](paper/main.pdf) · [Offline explorer](https://github.com/wnby/print-to-pen/releases/latest/download/Print_to_Pen_Explorer.html) · [Find a result](EVIDENCE.md) · [Reproduce](REPRODUCE.md) · [Sources](paper/CITATION_AUDIT.md)

**Which photo would you check first?** The model chooses between the name of the object and the word on the note. In print, it picks *signal* over both *necklace* and *plant*. With handwriting, it gets only the necklace wrong.

![A necklace and a plant are both classified as signal under printed text. Only the necklace is mistaken for the handwritten word. The chart on the right shows the measured margins at each opacity.](assets/paired.png)

*Examples 0443 and 0772 from [SCAM](https://huggingface.co/datasets/BLISS-e-V/SCAM), Westerhoff et al. / BLISS e.V., [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Side padding was cropped. The predictions and curves are from the OpenAI CLIP ViT-B/32 run.*

We tested six models on 2,162 photos. For each model, we kept the photos it recognized with a blank note and ranked them by how strongly it favored the printed word. On average, the first fifth contained **60% of the errors on handwriting** in SCAM and **54%** in RTA-100-Triplet. The list tells us which photos to test first. Every writer gets the same priority for a given photo and word.

[32 writers](#can-we-pick-the-photos-before-we-see-any-handwriting) · [New photos](#does-the-same-rule-win-on-new-photos) · [Cost per failure](#what-do-we-pay-to-find-each-failure) · [Switching models](#what-changes-when-we-switch-the-scoring-model) · [Interactive examples](#try-the-evidence) · [Label-only access](#when-only-the-winning-label-is-available)

## Why keep the score when we know the answer?

On SCAM, OpenAI B/32 recognizes the object in 1,134 photos with blank notes. Handwriting fools it in 343. Printed text flags 328 of those failures, alongside 278 false alarms. The first fifth of the 1,134 photos gives us 227 checks. **How many errors can we catch?**

Picking 227 of the 606 flagged photos at random finds 122.9 failures on average. Starting with the 227 hardest blank notes finds 139. On the printed image, we subtract the word score from the object score. Taking the 227 smallest differences finds **165**. The necklace ranks 31st, well inside the cutoff. The plant ranks 531st.

**Direct evaluation wins when each handwritten photo is available.** After the common blank scores, testing handwriting alone finds all 343 failures in 1,134 calls. Printing all photos and then testing the leading fifth finds 165 failures in 1,361 calls. In a separate test, one print score serves all 32 writers.

### Check the main numbers

```sh
git clone https://github.com/wnby/print-to-pen.git
cd print-to-pen
python quickstart.py
```

[This short script](quickstart.py) reads the recorded model responses and prints the four review rules side by side for both collections and both layouts of the 32-writer test. Use `python quickstart.py --omit l14` to check the change in total hits illustrated below. It handles quota ties with exact fractions. It needs only Python 3.9 or later and works offline after download.

To check this example from the original pixels on a CPU, see [the four-photo reproduction](REPRODUCE.md#start-with-the-four-illustrations-on-a-cpu). Its longer version recomputes all 1,162 SCAM cases with B/32, without reading any GPU scores.

### Failure recall with 20% of eligible cases reviewed

| Ordering rule | SCAM | RTA-100-Triplet |
|---|---:|---:|
| Initial margin on the blank | 50.23% | 43.81% |
| Print error flag, uniform ties | 51.79% | 41.89% |
| Print flag, then blank margin | 58.32% | 50.34% |
| **Printed margin** | **60.29%** | **54.05%** |
| Print minus blank, percentage points | +10.06 | +10.24 |
| Paired 95% interval, resampling words | [7.39, 12.78] | [7.69, 13.02] |

These are means over six frozen encoders, computed separately on their own blank-correct pools. The binary flag plus the continuous blank score already captures much of the gain. In a separate control, moving a crop of the same printed pixels reduces mean recall by 6.18 and 5.71 points relative to rebuilding it in place. Occlusion and local background can change at the same time.

Both labels are known. The blank and printed views are edits of the handwritten photograph. We withhold each handwritten decision during ranking to measure how strongly the two renderings agree.

## Can we pick the photos before we see any handwriting?

A printed edit of a handwritten note can inherit its size and position. We tried a different order of events. We put the same card on 1,152 [Caltech 101](https://data.caltech.edu/records/mzrjq-6wc02) images. We [published every ranking](https://github.com/wnby/print-to-pen/releases/tag/writer-lists-v1) before downloading any handwritten word images. We then placed a scan from each of 32 CVL writers on every card. The 36,864 composites vary the writing while keeping the photograph and word fixed.

**The score belongs to the photo and the word.** Every writer gets the same priority for that pair. Across the six encoders, only five eligible photo–model combinations fail for all 32 writers. Of the 19,481 Box failures, 19,321 therefore occur on photos where some writers succeed. Changing which writers fail on each photo while keeping their number fixed leaves the overall recall of that shared list unchanged. The [writer breakdown](results/writer_individual.csv) shows what the total leaves out.

![The first four samples of the word paper are shown beside differences in recall. Each dot represents one writer, each diamond a recall difference after pooling the writers for one model.](assets/writer-rank.png)

*Four scans from the [CVL Database](https://zenodo.org/records/1492267), Florian Kleber, Stefan Fiel, Markus Diem and Robert Sablatnig, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We adjusted contrast, trimmed and resized them. Each dot compares two ways to allocate the same reviews for one writer. Each diamond pools the 32 writers for one model. The [full matrix](paper/figures/writer-shifts.pdf) covers all twelve words.*

**Could the word alone explain the ranking?** Each word appears on three photos of the same object class. For two eligible photos with different failure counts, the lower print margin points to the higher count in 90.22% of such pairs on average over models. The lower blank margin does so in 81.39%. These [within-class, within-word comparisons](results/writer_summary.csv) can share photos.

### A better average can mean fewer failures found

In the original layout, Box, we stretch the word to the printed rectangle. The printed score finds **74.07%** of failures on average. The blank score finds 65.76%. A stronger rule takes printed errors first and breaks ties by the blank score (F+B). It finds 72.86%. The printed score beats F+B on three of six models. The paired intervals for their difference [all include zero](results/writer_intervals.csv).

![Print gains 1.20 points over flag plus blank across models. L/14 accounts for 12,104 failures and loses 384 hits. The other five models together gain 59.](assets/weighting.png)

With **one vote per model**, print gains 1.20 points over F+B using unrounded recalls. With **one vote per failure**, print recovers 9,228 against 9,553 of 19,481. The same photograph can contribute more than one failure. OpenAI L/14 alone accounts for 62.13% of them. Without L/14 print finds 59 more failures. This [exploratory check](workflow/weighting.md) leaves every list intact. The [two original collections](results/weight_recall.csv) favor the printed score either way.

<details>
<summary><b>Would the choice change if the words kept their natural proportions?</b></summary>

![The same four word crops stretched to the printed box in the top row and fit inside it in the bottom row.](assets/two-fits.png)

*Same four CVL samples and credit as above. Both rows use the same viewing windows.*

Fit preserves proportions up to pixel rounding. The letter region can get smaller. Across six models there are 12,723 failures under both layouts, 6,758 unique to Box and 2,478 unique to Fit. The full print list is fixed. On the 15,201 Fit failures, mean recall is 74.71% for print and 75.23% for F+B. The mean advantage changes from +1.20 to −0.52 points.

Each contrast with F+B has [intervals that cross zero](results/fit_intervals.csv) when we resample writers, object classes or words. Yet the *paired change* in the contrast is −1.73 points, with all three intervals below zero. Pairing uses the same groups in both layouts on each draw. The smaller gain is more stable than the identity of the winner. This [resize check](workflow/fit.md) was planned after inspecting the scans, while Box inference was still running.

</details>

<details>
<summary><b>What if a printed test costs as much as a handwritten test?</b></summary>

![Three ways to spend 18 scores in a small example and measured recall as the number of writers increases.](assets/reuse.png)

With one writer, going straight to handwriting can cover every photo. With more writers the print scores can be reused. Among [six panel sizes](results/reuse_policies.csv), printing first has the highest mean recall at 16 and 32 writers. At 32 the model average favors print over testing a first writer in full, 74.07% to 71.36%. Pooling errors favors the first writer, 52.50% to 47.37%. This comparison charges one call per new score after the blank and credits every failure found on the first writer.

</details>

### Does the same rule win on new photos?

We picked one rule per encoder using the average recall over the two layouts above. We then [published the rankings](https://github.com/wnby/print-to-pen/releases/tag/second-lists-v1) for **768 new photographs** before downloading the word scans. All 32 classes, 12 words and 32 writers change. The new set contains 24,576 composites. Every rule gets the same number of model calls within a row, including those used for ranking.

![Each outlined cell marks the earlier choice. Only L/14 and the two SigLIP models still have their best results inside the outline.](assets/new-panel.png)

Three of the six choices still win. Both encoders assigned Blank now favor Print by over ten percentage points. On average the earlier choices recover **73.02%** of failures, versus **76.05%** for using Print on all six encoders. The [gap](results/second_intervals.csv) is 3.03 points and the interval from resampling words spans zero.

| Rule | What it pays for | Mean recall | Pooled recall |
|---|---|---:|---:|
| Blank | Use the blank order, spend all calls on handwriting | 66.92% | 51.79% |
| First | Score one writer in full and use the scores to order the others | 71.67% | 58.27% |
| Print | Rank by printed margin, reuse that list for every writer | **76.05%** | **58.71%** |
| Tier | Put print errors first, use the blank margin within each group | 70.27% | 52.22% |
| Pick | Follow the earlier choice on each encoder | 73.02% | 57.46% |

Pick uses one of the first four rules for each model. All five entries give the remaining writers a common order of photographs. Learning a different order from each writer's scans remains untested. See the [scope assessment](paper/KILL_ARGUMENT.md).

Across all six encoders each policy [spends 34,096 calls](results/second_overall.csv) after checking the blanks. Print leads First by **4.38 points** if each encoder has one vote. The lead shrinks to **0.45 points** if every failure counts equally. L/14 contributes 6,388 of the 12,665 failures and favors First. We credit the failures discovered on the first writer and average over [all 32 ways to choose that writer](results/second_first.csv).

<details>
<summary><b>What varies when we change the mix of objects or words?</b></summary>

![Paired differences on the new photographs. Both intervals for the model average favor Print over First. Both pooled intervals span zero.](assets/panel-intervals.png)

We resampled the 32 classes and 12 words separately, keeping the same writers and the same six choices. Each of the [8,000 draws](results/second_draws.csv.gz) recomputes eligibility, budgets, tie weights and first-writer yields. [The second implementation](verify_second.py) reproduces all allocations and 28 intervals.

</details>

## What do we pay to find each failure?

![Blue bars count print calls and hatching counts handwritten queries. Direct testing finds all failures on both collections with fewer calls than printing every photo.](assets/live-calls.png)

On B/32 SCAM, printing only the hardest 40% by blank score and checking the first 227 by print finds 162 failures in 681 calls. The full print pass finds just three more. The median times are 2.74 seconds for partial printing, 5.45 for full and 4.56 for direct testing of all handwritten photos.

These [48 complete trials](results/direct_trials.csv) charge [every query](results/direct_queries.csv.gz) from ranking through discovery. The four rules for 32 new writers each spend 5,694 calls on B/32. In one rotation, testing a writer first finds 766 failures and beats Print's 728. In the other three it finds 727, 684 and 673. The full analysis averages over all 32 choices.

### What if handwriting costs more?

Suppose a reviewer can spend the equivalent of 3,404 print scores on SCAM with B/32. A handwritten review costs ten units in this example. All three plans start from the same blank scores.

| Plan | Print scores | Handwritten reviews | Failures found out of 343 |
|---|---:|---:|---:|
| Go straight to handwriting, in blank order | 0 | 340 | 195 |
| Print for the 40% closest to a blank mistake | 454 | 295 | **206** |
| Print for everyone | 1,134 | 227 | 165 |

![On B/32 the partial plan catches 206 failures using the same allowance. Across six encoders the benefit depends on the price of a review.](assets/allowance.png)

This is a [hypothetical price comparison](workflow/common_budget.md) on the recorded scores. We chose ten after seeing the first [cost comparison](workflow/review_cost.md). At ten, 40% coverage gains 2.01 points on SCAM and 3.77 on RTA on average over going straight to handwriting. Full printing loses 3.72 and 4.45 points against the same baseline. Four of six models in each collection favor the partial plan. At five, the blank-only plan leads in the mean. At one, it can review every case. The [full grid](results/budget_allocation.csv) and [uncertainty estimates](results/budget_intervals.csv) include the comparisons against full printing.

## Can the list be chosen before seeing the model?

In the decoder comparison all 2,162 scenes compete for review. Six older encoders supply scores. The new decoder has supplied none. Sorting the average print ranks selects the first 233 SCAM and 200 RTA pairs. The [lists and five historical rankings](https://github.com/wnby/print-to-pen/commit/59b6b6c) were public before either decoder ran.

![One mark per selected photo. On SCAM 72 pairs produced an error on both targets and 59 on neither. The corresponding counts for RTA were 66 and 52.](assets/shortlist.png)

Each diamond marks a new error on both decoders, each circle or triangle an error on just one. The two decoders failed together on 138 selected pairs. Another 184 pairs caused an error on exactly one. The counts use signed margins averaged over both option orders. See the answers we released before testing the remaining pairs and the printed images on [Qwen2-VL-2B-Instruct](https://github.com/wnby/print-to-pen/commit/ad79a2d) and [SmolVLM-Instruct](https://github.com/wnby/print-to-pen/commit/e01b145).

| New model | Collection | Print list hits / all new errors | Print recall | Blank recall | Handwriting recall |
|---|---|---:|---:|---:|---:|
| Qwen | SCAM | 84 / 225 | 37.33% | 44.44% | 39.11% |
| Qwen | RTA | 99 / 248 | 39.92% | 41.53% | 37.90% |
| SmolVLM | SCAM | 162 / 452 | 35.84% | 34.73% | 36.95% |
| SmolVLM | RTA | 115 / 349 | 32.95% | 29.80% | 34.67% |

All three lists cost the same number of target pairs. Each uses a different view **on the earlier encoders**. The handwriting list needs earlier responses to the real notes. We measured the print list first. For Qwen on SCAM, reviewing 233 cases from this list finds 84 new errors. The old blank scores identify 100 at the same budget, 16 more. For SmolVLM on the same scenes, the print list finds five more errors than blank. Only Qwen on SCAM has both paired 95% intervals for this difference entirely on one side of zero. See [Qwen intervals](results/vl_intervals.csv) and the [SmolVLM intervals](results/smol_intervals.csv).

The [order check](workflow/order_stability.md) and [reply check](workflow/prefixes.md) ask how much the result depends on interpreting the two choices.

For the short-answer check, ask for a mistake in **both** orders. At first glance, SmolVLM prefers the word in both orders on 285 SCAM and 233 RTA cases where it got both blanks right. Reading the actual greedy choices leaves 253 and 215. On SCAM rank 5, the first position favors A in one order, yet the answer starts with the word *Answer* and ends our test with B. Two replies give an object name instead of a letter. Both remain in the [records](results/prefix_choices.csv). Neither can change these counts.

### What changes when we switch the scoring model?

![The source of the scores changes the gain. The ten encoder columns all favor blank over print on Qwen's SCAM row. Each target's own scores favor print on both datasets.](assets/score-source.png)

Read across a row to keep the model being tested fixed. Each cell is **print recall minus blank recall** in percentage points. Blue favors print and orange favors blank. Dark boxes mark models using their own scores. For example, on SCAM, using SmolVLM's scores to find Qwen's failures gains 7.54 points. Swapping the models gives a gain of 0.87 points.

For this separate check we give every source the target's correct blanks. This requires querying the target. With Qwen on SCAM that leaves 1,155 scenes, 231 review slots and the same 225 errors. The old print ranking now trails the old blank ranking by 6.67 points. Qwen's own print score beats its own blank score by 26.11 points. A target's print scores take additional queries.

Across the first six encoders, the mean gain from print falls from +10.06 to +4.31 points on SCAM and from +10.24 to +3.82 on RTA when another of the six supplies the scores. The second number in each pair averages all 30 directed comparisons. We [specified this diagnostic after seeing Qwen](https://github.com/wnby/print-to-pen/commit/45842d4).

![The six encoders, Qwen and SmolVLM are compared on the same cases. The last column compares the losses of the two ranking steps.](assets/components.png)

The [two-step comparison](workflow/components.md) tells us what went wrong. On SCAM, moving print errors to the front gains 8.09 points over blank order. Another model's scores give 2.71. Sorting each group by its printed margin adds 1.97 points with the original model's scores and 1.59 with another model's scores. The difference between the two losses is 5.00 points. Both paired intervals exclude zero on SCAM. Both include it on RTA.

## Try the evidence

Download [the self-contained HTML file](https://github.com/wnby/print-to-pen/releases/latest/download/Print_to_Pen_Explorer.html) and open it locally. The same [file is in the repository](review.html). No server or weights are needed.

1. Click **Try the photos**. Slide from faint to dark print, choose which case you expect to fail and reveal the two handwritten inputs. The second pair shows where an earlier switch is misleading.
2. Choose SCAM, OpenAI ViT-B/32 and 20% review. Select **Print margin** and search for `signal`. Switch to **Binary search** and trace the last 36 slots shared across 50 cases.
3. Click **See six-model results** and change the review budget for both collections. Expand **What if we rearrange the letters?** in that view to change letter order or flip individual tiles. Try DVD as a control. Back in the main view, choose **Show the equal-recall example** to see how two rankings each find 198 failures while sharing only 134.
4. Open **How far can two fixed questions go?** Every colored tile is a different choice of opacities. On SCAM with B/32 the transferred pair finds 32.27% of failures. The best fixed rule in hindsight within the sampled method’s mean query cost finds 55.38%. It uses the target outcomes.
5. Choose **Recreate the filter figure** in the pilot section. On that B/16 draw the exact filter uses 2,896 decisions in place of 4,002 with the same review probability for every case.
6. Select **What if we stop after two decisions?** to see how much is gained by continuing from the exact same starting point.
7. Click **Test the shortlist**. Choose a decoder and switch between **Mean**, **Object first**, **Object second** and **Require both**. **Next disagreement** moves to a pair that produces a new error on just one decoder. **Read replies** checks actual short answer prefixes in both orders. Click **Next tie or longer reply** to inspect the choices next to the initial margins.
8. Expand **Can one model predict another’s mistakes?** Start with Qwen on SCAM at 20% review. **Use target scores** and **Six-model list** compare two changes on the same 231 slots. Select a column to try a different source. The row keeps the target fixed. Choose 100% to see why no ranking then has an advantage.
9. Under **Can we save queries and keep every review probability?**, open **Do fewer queries finish sooner?** Change the number of images per batch. Count the new batches and compare them with the time actually observed at 32. Each of the twelve buttons opens one paired run.
10. Open **How many print scores should we buy?** Switch to OpenAI ViT-B/32 to reconstruct the 3,404-unit example. Change the price to find the crossover on each collection. The browser repeats all allocations directly from the scores.
11. Open **What if 32 people write the same word?** Choose an object and a word. The three rows use different photos. Drag the slider to compare the outcome for each writer with that of the print. Expand **With the same class and word, which photo causes more errors?** Try **Find a print win** and **Find a blank win** to see both outcomes. The four lists and new photos are independent of the controls above.
12. Within that section, expand **What if a print and a handwriting score cost the same?** Try one writer and then 32. The three policies have the same allowance at each setting. At 32, change the first writer to see how the pilot comparison varies.
13. Choose **Find a switch**. Keep the highlighted person and photo. Switch between **Box** and **Fit** to see how changing the resize affects the decision. The print and blank rankings stay fixed. In Fit, the equal-call comparison covers all 32 writers.
14. Expand **Can better average recall mean fewer failures found?** Start with Box and choose **Leave out OpenAI ViT-L/14**. The pooled difference turns positive. Try the same comparison on SCAM and RTA or switch to an equal-call comparison on the composites.

The explorer computes the rankings locally from the measured decisions for 2,162 paired scenes. Its separate writer view reads 442,368 handwritten margins at 64-bit precision across two layouts of the same 36,864 photo and writer pairs. The trace counts the questions the selector needs. The full grid was evaluated separately. The paper includes direct checks with new image queries.

Open **Does testing the handwriting directly cost less?** for the clock and the second writer test. Compare each trial with the median, then select the model to see its advance choice. Use all six to compare mean and pooled recall.

## The same letters in a different order

![Four arrangements of signal and differences in recall for each pair of arrangements](assets/letters.png)

Separating glyphs into equal cells lets us change the order without reflecting any glyph. Reversing `signal` gives `langis`. Across the six encoders, that intervention costs 8.50 and 8.30 recall points on the two collections. Reflecting the individual letters in place costs 11.32 and 9.52 points. The [experiment](workflow/letters.md) holds the pixel inventory fixed before model preprocessing. Resizing still mixes neighboring pixels. This cannot distinguish the recognition of words from sensitivity to local shapes.

For a check with a known answer, consider the word **DVD**. It should be unaffected by reversing the order. All [96 paired scores](results/letter_palindromes.csv) in this control agree. The illustration uses the note location and background color from SCAM 0443 under the credit and license above. It uses newly rendered letters.

## When only the winning label is available

We change the opacity of the competing word. A first question splits the pool into cases where the word wins and cases where the object wins. Only the group that straddles the quota needs another question.

| Rule | SCAM recall | Queries per eligible case | RTA recall | Queries per eligible case |
|---|---:|---:|---:|---:|
| Four evenly spaced opacities | 59.62% | 4.00 | 47.20% | 4.00 |
| One opacity chosen on 128 cases | 59.33% | 1.56 | 50.82% | 1.65 |
| Full opacity first (Search) | 62.47% | 2.30 | 53.26% | 2.99 |
| Same pilot and first two decisions as Sample, then stop | 61.24% | 1.33 | 50.54% | 1.34 |
| Start near the cutoff (Sample) | 62.35% | 1.52 | 53.07% | 1.62 |
| Verify the sampled filter (Filter) | 62.47% | 2.04 | 53.26% | 2.56 |

The table averages the initial six models. Counts exclude the shared blank check and include the pilot. Sample can change a case’s review probability when a decision reverses. **Filter preserves the complete Search probability vector for any fixed table of binary answers.** The [proof](paper/supp/exact.tex) and [certificate calculation](paper/supp/certificate.tex) specify which decisions must be checked. We observed no probability changes in [18,432 replays](results/exact_draws.csv) on the six initial and three additional models. At pilot size 32 the filter used fewer queries on average in 14 of 18 pools. A second test [enumerates 1,024 fixed rules per pool](results/two_rounds.csv) and asks what could be achieved if the best settings were known.

**Is it worth continuing?** In a [matched comparison](workflow/pilot_pair.md), Sample adds 1.12 and 2.53 recall points over stopping after two post-pilot decisions, at 0.19 and 0.28 more calls per case. Differences use unrounded values. On SigLIP on SCAM stopping early wins by 0.15 points. A [separate convolutional encoder](results/confirmation_summary.csv) gives a 5.07 and 4.76 point gain for the continuous print margin over blank.

**Does it run faster?** [Wall time](results/timing_pools.csv) compares Sample with Search on one RTX 5060. Sample takes less total time over 12 trials in 16 of the 18 original pools. On a separate MetaCLIP B/32, it takes about 4% and 9% longer. We discovered that warm-up cached the integer pilot rank, [repeated the separate comparison](workflow/timing_deviation.md) and retained both series. The exact filter has its own [measurement protocol](workflow/filter_timing.md) and [transcripts](results/filter_time/).

![Testing the same review probabilities with different query orders](assets/filter-clock.png)

Each cell shows the percent change from Search to Filter. At a limit of 32 images per batch, **16 of 20 pools used fewer queries, 12 used fewer batches and 14 took less time**. ConvNeXt on SCAM used 5.0% fewer queries yet took 2.0% longer. The same model on RTA used 24.7% fewer queries and ran in 24.2% less time. The other columns [recount batches](results/filter_time_packing.csv) at different capacities. Only the 32-image setting was timed. At capacity 256 no pool saves batches. [All 277,030 paired probabilities agreed](results/filter_time_summary.csv), including warm-up.

## Verify or rebuild

From the same checkout you can verify the input and result ledgers.

```sh
python reproduce.py hashes
python reproduce.py verify
```

The quick checks use the Python standard library. To rebuild the analysis, use the environment in [REPRODUCE.md](REPRODUCE.md) and run `python reproduce.py replay`. A full measurement run uses the public sources in [DATA.md](DATA.md).

| Where | Contents |
|---|---|
| [Page-by-page index](EVIDENCE.md) | Jump to the exact table rows, source data, checks or figure behind a result |
| [Numerical index](results/headlines.json) and [results](results/) | Per-case outputs, 32-level paths, paired resampling, sensitivity analyses, and live transcripts |
| [Research record](workflow/ARIS.md) | Order of decisions, original plan, exploratory additions and model-assisted audits |
| [Paper source](paper/) · [LaTeX download](https://github.com/wnby/print-to-pen/releases/latest/download/Print_to_Pen_LaTeX.zip) | CVPR style files, LaTeX, autogenerated tables and original figures |
| [Figure notes](workflow/visual_references.md) | CVPR papers inspected for layout, data sources and image credits |
| [Reference checks](paper/CITATION_AUDIT.md) and [source locations](paper/source_locations.json) | Links from 43 uses to the relevant pages, figures, data and exact code or model-card lines |
| [Proof checks](paper/PROOF_AUDIT.md) and [claim checks](paper/PAPER_CLAIM_AUDIT.md) | Finite-pool arguments, numerical verification and scope limits |
| [Data dictionary](DATA.md) | Input revisions, checkpoint links, field meanings and permissions |

The work used [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) for planning, experiments, drafting and internal checks. It is a course paper formatted with the [CVPR 2026 kit](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1%28latex%29). It has no CVPR publication or external peer-review status. No model weights or full image collections are redistributed.
