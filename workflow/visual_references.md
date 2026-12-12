# Visual design notes

The four examples below were inspected in the CVF proceedings at page scale. They informed layout choices and do not supply experimental evidence. All plots in the paper are computed by figures.py. No plots, icons or photos from the example papers were reused.

| Example inspected | Design choice in this study |
|---|---|
| Materzyńska, Torralba and Bau, [Disentangling Visual and Written Concepts in CLIP](https://openaccess.thecvf.com/content/CVPR2022/papers/Materzynska_Disentangling_Visual_and_Written_Concepts_in_CLIP_CVPR_2022_paper.pdf), CVPR 2022, Figs. 1 and 6 | A full-width opening figure with consistent rows and a fixed reading order. Every row in our grid is a single scene, every column the same type of view. |
| Cheng et al., [Not Just Text](https://openaccess.thecvf.com/content/CVPR2025/papers/Cheng_Not_Just_Text_Uncovering_Vision_Modality_Typographic_Threats_in_Image_CVPR_2025_paper.pdf), CVPR 2025, Fig. 1 | Place the changed input next to its observed prediction. In our paper the two candidates stay fixed within each row. |
| Zhang et al., [Joint Vision-Language Social Bias Removal for CLIP](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Joint_Vision-Language_Social_Bias_Removal_for_CLIP_CVPR_2025_paper.pdf), CVPR 2025, Fig. 1 | Compare paired measurements on a shared scale. We use distinct point shapes as well as color to show matched-pair concordance. |
| Agarwal et al., [Concept Regions Matter](https://openaccess.thecvf.com/content/CVPR2026/papers/Agarwal_Concept_Regions_Matter_Benchmarking_CLIP_with_a_New_Cluster-Importance_Approach_CVPR_2026_paper.pdf), CVPR 2026, Fig. 1 | Keep visual examples and a quantitative explanation close together. We put the actual sampled margin paths beside two cases and show where the ordering goes wrong later in the paper. |

## Figure inputs

* The necklace and plant in the opening figure use [SCAM](https://huggingface.co/datasets/BLISS-e-V/SCAM/tree/8c674f50dfa83e1d2a0a1c95653c39c347069d72) example suffixes 0443 and 0772. Display omits the dark side padding. The curves come from the corresponding rows of the B/32 grid. The hollow marker is the first sampled negative margin, not an interpolated estimate.
* The counterexample uses 0660 and 0076. Display crops isolate the object and note. Their priority, printed ranks, observed bins and handwritten labels come from the same B/32 ledger. The displays are chosen illustrations. General results use the entire eligible set.
* The budget curves use one-percent steps. The conditional plot uses all qualifying discordant pairs. The search trace queries the B/32 ledger through the public selector and is checked against the independent live transcript.
* Fixed-card controls render the published competing word on the blank view according to [the card protocol](card.md). The plot uses the same rendering function as inference.
* Layout controls illustrate SCAM 0772 using the exact patches and card scored by the models. The relocated and mirrored views of SCAM 0076 use the [prespecified coordinates](relocation.md). These figures are edits of licensed blank and printed images.
* The first-split plot shows all 32 roots for OpenAI B/32. Its diamond includes the extra sample queries from one direct run. The accuracy and cost comparisons in the text use all 256 samples per setting.

The example photographs are credited to Westerhoff et al. / BLISS e.V., [SCAM](https://huggingface.co/datasets/BLISS-e-V/SCAM), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Cropping, resizing, moving and reflecting patches, the synthetic fixed cards and adjacent annotations are modifications for this research report. Source photographs retain their original terms. The paper does not redistribute reference-paper graphics or RTA-100-Triplet photographs.
