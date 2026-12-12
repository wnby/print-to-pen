# Print to Pen

**Which Handwritten Notes Will Fool a Vision–Language Model? A Paired Test with Printed Text**

wu hao yang · ARIS-assisted course project · CVPR 2026 author kit

[Original plan](workflow/protocol.md) | [Frozen inputs](inputs.json) | [Individual results](results/) | [32-writer test](workflow/writers.md)

![A necklace and a plant are both classified as signal under printed text. Only the necklace is mistaken for the handwritten word. The chart on the right shows the measured margins at each opacity.](assets/paired.png)

*Examples 0443 and 0772 from [SCAM](https://huggingface.co/datasets/BLISS-e-V/SCAM), Westerhoff et al. / BLISS e.V., [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Side padding was cropped. The predictions and curves are from the OpenAI CLIP ViT-B/32 run.*

## What a print flag hides

On SCAM, OpenAI B/32 gets 1,134 cases right on a blank note. It then makes 343 errors on handwritten notes. Printed text flags 328 of those failures, alongside 278 false alarms. If only 227 cases can be reviewed, **which 227 should come first?**

A random choice within those flags finds 122.9 failures in expectation. Ordering the entire pool by initial difficulty finds 139. Ordering by the printed object-minus-word cosine margin finds 165. In the example above, that score puts the necklace at rank 31 and the plant at 531.

[Check the opening example on a CPU](opening.py) or inspect the [B/32 margin ledger](results/grid_b32.csv.gz). The paired image sources are [SCAM](https://huggingface.co/datasets/BLISS-e-V/SCAM) and [RTA-100-Triplet](https://huggingface.co/datasets/zer0int/RTA-100-Triplet).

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

The two labels are known and the handwritten outcome is hidden during ranking. All three views already exist. The blank and printed images are edits derived from the photograph. **This study measures prioritization inside paired collections.** It does not measure the cost of collecting new photographs or performance on free-form answers.

## Can a partial print pass beat a full one?

Suppose a reviewer can spend the equivalent of 3,404 print scores on SCAM with B/32. A handwritten review costs ten units in this example. All three plans start from the same blank scores.

| Plan | Print scores | Handwritten reviews | Failures found out of 343 |
|---|---:|---:|---:|
| Go straight to handwriting, in blank order | 0 | 340 | 195 |
| Print for the 40% closest to a blank mistake | 454 | 295 | **206** |
| Print for everyone | 1,134 | 227 | 165 |

![On B/32 the partial plan catches 206 failures using the same allowance. Across six encoders the benefit depends on the price of a review.](assets/allowance.png)

This is a [hypothetical price comparison](workflow/common_budget.md) on the recorded scores. We chose ten after seeing the first [cost comparison](workflow/review_cost.md). At ten, 40% coverage gains 2.01 points on SCAM and 3.77 on RTA on average over going straight to handwriting. Only four of six models in each collection favor it. At five, the blank-only plan leads in the mean. At one, it can review every case. The [full grid](results/budget_allocation.csv) and [uncertainty estimates](results/budget_intervals.csv) include the comparisons against full printing.

## Can the list be chosen before seeing the model?

For this second question, all 2,162 scenes compete for review. Six older encoders supply scores. The new decoder has supplied none. Sorting the average print ranks selects the first 233 SCAM and 200 RTA pairs. The [lists and five historical rankings](https://github.com/wnby/print-to-pen/commit/59b6b6c) were public before either decoder ran.

![One mark per selected photo. On SCAM 72 pairs produced an error on both targets and 59 on neither. The corresponding counts for RTA were 66 and 52.](assets/shortlist.png)

Each diamond marks a new error on both decoders, each circle or triangle an error on just one. The two decoders failed together on 138 selected pairs. Another 184 pairs caused an error on exactly one. The counts use signed margins averaged over both option orders. See the answers we released before testing the remaining pairs and the printed images on [Qwen2-VL-2B-Instruct](https://github.com/wnby/print-to-pen/commit/ad79a2d) and [SmolVLM-Instruct](https://github.com/wnby/print-to-pen/commit/e01b145).

| New model | Collection | Print list hits / all new errors | Print recall | Blank recall | Handwriting recall |
|---|---|---:|---:|---:|---:|
| Qwen | SCAM | 84 / 225 | 37.33% | 44.44% | 39.11% |
| Qwen | RTA | 99 / 248 | 39.92% | 41.53% | 37.90% |
| SmolVLM | SCAM | 162 / 452 | 35.84% | 34.73% | 36.95% |
| SmolVLM | RTA | 115 / 349 | 32.95% | 29.80% | 34.67% |

All three lists cost the same number of target pairs. Each uses a different view **on the earlier encoders**. The handwriting list needs earlier responses to the real notes. We measured the print list first. For Qwen on SCAM, reviewing 233 cases from this list finds 84 new errors. The old blank scores identify 100 at the same budget, 16 more. For SmolVLM on the same scenes, the print list finds five more errors than blank. Only Qwen on SCAM has both paired 95% intervals for this difference entirely on one side of zero. See [Qwen intervals](results/vl_intervals.csv) and the [SmolVLM intervals](results/smol_intervals.csv).

## A separate test on handwriting

The [protocol](workflow/writers.md) specifies 1,152 photographs, 12 words and 32 writers. The [scene assignments](results/writer_scenes.csv), [word identifiers](results/writer_members.csv), [ranking algorithm](writer_policy.py), [measurement code](writer_infer.py) and [analysis](writers.py) were published separately from any scores for these scenes. The test uses new composites. It shares the six encoders with the original comparison.

## Inspect the results

Run these standard-library checks from the repository root.

```sh
python verify_primary.py results
python verify_budget.py results
python verify_vl.py results
python verify_vl.py results --smol
```

[ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) supported the research process. This course project uses the [CVPR 2026 template](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1%28latex%29) and has no conference publication status. The repository contains scripts and measurements. Obtain images and model weights from the respective sources.
