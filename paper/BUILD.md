# Building Print to Pen

For the complete report, open `full.tex` as the main file in a LaTeX editor. On the command line, run these commands from the directory containing this note.

```sh
latexmk -pdf -halt-on-error full.tex
latexmk -pdf -halt-on-error main.tex
```

The first build includes the supplementary results. The second produces the eight-page article and its references. Both use pdfLaTeX and BibTeX with the [CVPR 2026 author kit](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1%28latex%29). The named coursework version includes page numbers. We used TeX Live 2026. The tables and vector figures are already present, so neither build needs Python, the datasets or a GPU. Use a separate build directory for unrelated papers with the same file names.

In `full.pdf`, click a section or supplementary table number to jump to it. Click an in-text citation to reach the bibliography and a numbered link there to open the work. The [citation notes](https://github.com/wnby/print-to-pen/blob/main/paper/CITATION_AUDIT.md) identify the passages used. The [calculation note](ALLOCATION_PROOFS.md) gives additional detail about prices and sharing a list across writers.

The source ZIP places `workflow/templates.json` and `workflow/SCAM-LICENSE.txt` beside the paper in a `workflow` directory. In the full repository that directory is at the repository root. The 32 prompts are from the [SCAM evaluation script](https://github.com/Bliss-e-V/SCAM/blob/3766c42c762c0ab61a946f46f609facf7205a8cc/main_vlm_openclip.py#L25-L58) under its accompanying MIT license. The license for photographs is separate.

The examples use [SCAM](https://huggingface.co/datasets/BLISS-e-V/SCAM) photographs by Westerhoff et al. and BLISS e.V. and [CVL](https://zenodo.org/records/1492267) word scans by Kleber, Fiel, Diem and Sablatnig under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Captions document changes to cropping, text, contrast or placement. The [data guide](https://github.com/wnby/print-to-pen/blob/main/DATA.md) identifies the source revisions and rights statements.

To recompute the results from recorded responses or to rerun inference, use the [reproduction guide](https://github.com/wnby/print-to-pen/blob/main/REPRODUCE.md) in the full repository.
