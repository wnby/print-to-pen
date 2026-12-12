# Reproducing Print to Pen

Run commands in a fresh checkout of this repository. The analysis and PDF builds are independent. For just the paper, see the [build instructions](paper/BUILD.md). No web service or API key is involved in the analysis. Use an ordinary, non-optimized Python interpreter with assertions enabled.

For a first pass run `python quickstart.py` with Python 3.9 or newer. The script needs no packages. It reads only five response files, sorts eligible cases for each of the four priorities, and splits any boundary tie by exact arithmetic. For the writer example it counts up to 32 failures per photo when scoring a common list. Compare the four recall columns with Table 1 and Supplements O.1, O.4 and O.5. Run `python quickstart.py --omit l14` to see how much the largest failure count affects the Box comparison. The quotas and review lists of the other five models stay fixed. For checks of the actual input pixels, see the [CPU illustration test](#start-with-the-four-illustrations-on-a-cpu) and Sections 4 and 6.

## 1. Verify the included files

```sh
python reproduce.py hashes
python reproduce.py verify
```

The first command compares the deliverables and evidence files with [SHA256SUMS](workflow/SHA256SUMS). Keep the repository line endings intact. The measured [base manifest](workflow/line_endings.md) uses CRLF and the checkout preserves its exact bytes. The second check uses Python's standard library. It recomputes ranking metrics, query counts and sampled paths from the ledgers, then checks selected claims against [the index](results/headlines.json). This route needs neither model weights nor installed Python packages. It treats the image-model outputs as observed inputs. A fresh model run is a separate test.

| Check | What is recomputed |
|---|---|
| [Frozen files](verify_sources.py) | Seven input inventories, file lengths and identifiers, plus LF-normalized historical source hashes wherever the files are available without Git history |
| [Input views](verify_inputs.py) | Triplet IDs and labels, digest uniqueness, processor records and the generic score from its per-word sum and exclusions |
| [Resampling](verify_resamples.py) | The original count matrices are read without regenerating random numbers. It calculates three panel recalls on all 16,000 primary resamples and checks 224 panel intervals. |
| [Ordering](verify_ordering.py) | Every quota, both order limits, slot changes, the inversion identity and all small flag blocks through size ten |
| [Two probes](verify_two_rounds.py) | 18,432 fixed-rule yields, exact rational mixture certificates, source choices and the adjacent-pair diagnostic |
| [Opening example](verify_opening.py) | All 3,610 CPU measurements against the GPU scores, printed and blank queues, sign changes and pairwise reorderings |
| [Word choices](word_rates.py) | All 12 × 33 word and version combinations on six encoders. The figure code checks the independent counts against its own estimates. |
| [Primary](verify_primary.py) | Eligibility, sign counts, quota, ties and 288 ranking comparisons |
| [Binary paths](verify_search.py) | Discrete path codes, independent billing, ranking controls, one-setting bounds, pilot recalls and live bits |
| [Letter arrangement](verify_letters.py) | Four permutations of each strip, the DVD control, 72 recalls and 196 intervals. With the analysis packages, `python verify_letters.py --pixels` additionally checks each RGB digest from an independent permutation of the upright cells. |
| [Extensions](verify_extensions.py) | Vocabulary changes, overlay comparisons, activation settings and relocated patches |
| [Sampled first split](verify_split.py) | Terminal bins, required comparisons, reused queries, rank tails, sampled outcomes and the second live run |
| [Exact filter](verify_exact.py) | Dyadic screens, pilot IDs, distinct queries, weights and the minimum certificates over arbitrary unobserved decisions |
| [Separate architecture](verify_confirmation.py) | Direct transcripts reconstructed using only the actually observed bits, compared separately with the full grid and repeated sample draws |
| [Timing](verify_timing.py) and [cross-checks](timing_panel.py) | Every adaptive request, inclusion probability and budget. Recorded trials are paired and compared against the dense signs when available. |
| [Matched pilot](verify_pilot_pair.py) | Five selectors using identical sets of pilot cases, reconstructed probabilities, costs and gains on every draw |
| [New decoders](verify_vl.py) | All five historical lists, timestamps and file links within each run, prompt and image hashes, order-specific signs, mean margins, the alternative token pair on SmolVLM and all contrasts |
| [Order test](verify_stability.py) | Errors that survive swapping the options, agreement of both decoders on the shortlist and the resampled gains |
| [Source of scores](verify_score_source.py) | All directed blank and print comparisons, both conditional decoder contrasts and shared resampling draws |
| [Short replies](verify_prefix.py) | The first-choice letters, stopping rule, tie decisions, answer agreement, five rankings and paired draws. Add `--tokens cache` to compare the retained strings with the downloaded tokenizer. |
| [Filter timing](filter_clock.py) | All measured policy decisions, sign and inclusion checks, rank-cache state, paired elapsed times and re-batched counts |
| [Review costs](verify_review.py) and [common allowance](verify_budget.py) | Costs, cutoffs, inclusion probabilities, expected hits and intervals under two different spending rules |
| [New photographs and writers](verify_writers.py) | Scores and rankings from both phases, checksums linking the measurements, per-writer hits and composite results |
| [Reuse across writers](verify_reuse.py) | All 108 equal-call policies, individual review weights and every choice of first writer |
| [B/32 on a CPU](verify_writer_cpu.py) | All 76,032 input digests, per-view decision changes, rank and inclusion differences and exact recall on each device |
| [Aspect-preserving resize](verify_fit.py) | All paired outcomes, matched inputs, 18 subset results, 36 budgets and 18 paired intervals |
| [Complete timed trials](verify_direct.py) | The ordered rank and review calls, batches, hits and clocks for the live runs, plus comparisons with decisions on the complete panels |
| [A disjoint writer panel](verify_second.py) | The six choices, archive and score identities, 192 first-writer conditions, 30 policy rows, both averages and 28 sensitivity intervals. With `--draws` the second algorithm rebuilds every allocation. |
| [Two averaging rules](verify_weighting.py) | All 24 model rows, 28 estimates including deletions and seven call allowances. The check reconstructs tie weights and hit counts directly from individual responses. |
| [Passage locations](verify_locations.py) | The key, source file, line number and exact citing text on each of the 43 uses |
| [Headline values](headlines.py) | A human-readable numerical index of key estimates and comparisons, including matched endpoints and search cost |

### Trace a sentence to its source

Open the [43-row table](paper/CITATION_AUDIT.md) for the relevant paper, code or data record. To check all citation contexts and, optionally, all source file digests, use the following commands in an environment with PyMuPDF.

```sh
python citations.py --check-report
python verify_locations.py
python verify_locations.py --documents ../sources --fetch
python verify_locations.py --documents ../sources
```

Only the third line downloads missing files, about 143 MB for all 40 documents. The last line uses the local copies. The document check reads the first page of each article PDF, matches authors and title, and locates the search terms at the indicated page or source lines. Keep text, code and data files as plain bytes when saving by hand. The [manifest](paper/source_locations.json) lists URL, format, size and digest. If a site updates a PDF or changes the contents of a live data record, check the particular release before reusing that citation.

### Check the historical code

The [original source inventory](workflow/run_manifest.json) describes a point in the project history. In a full Git clone, `python verify_sources.py --history` additionally reads four historical blobs. Later changes [add template display](https://github.com/wnby/print-to-pen/commit/f8a1320), [validate eligible pools](https://github.com/wnby/print-to-pen/commit/2874514), [save the resampling records](https://github.com/wnby/print-to-pen/commit/69fe99e) and [allow fresh text features during timing](https://github.com/wnby/print-to-pen/commit/8b2e9ca). Archive downloads and shallow clones can omit `--history`. The main verification uses only the files in the checkout.

Run `python verify_timeline.py` in a **full Git clone** to compare the committed rankings, inference code, phase logs and local timestamps. The check verifies each raw log against the first commit containing it, checks each screen digest inside the second phase, and verifies that the ranking file predates both target runs. It also checks the order of the writer design, analysis programs, ranking release, ink retrieval and final measurements. Local clocks cannot establish when a remote server received a push. The [writer lists](https://github.com/wnby/print-to-pen/releases/tag/writer-lists-v1) also have a GitHub release date and an asset digest. `python verify_list_release.py` compares the saved record, the file and the local sequence. With `--online` it requests the public release, tag and compressed file again, without credentials. Release metadata cannot rule out other access to public data.

The second panel has a separate [public release](https://github.com/wnby/print-to-pen/releases/tag/second-lists-v1). Use `python verify_second_release.py --online` for its asset. Run `python verify_second_timeline.py` in a full clone to check the ordering of the [design](workflow/second_panel.md), choices, ranking release, scans, live trials and dense measurements. Add `--online` for an anonymous comparison against the public tag and file.

## 2. Replay the statistics on a CPU

The pinned environment was tested with CPython 3.9.13 in isolation. Use a clean virtual environment. Newer interpreters may lack wheels for the exact numerical package versions.

The measurement environment contained two NumPy distribution records. Its imported version, 1.26.4, is recorded at run time in the timing logs. An initial inventory using package metadata had returned 1.24.3. The [inventory](workflow/run_manifest.json) records the correction and [the GPU requirements](requirements.txt) use the imported version. The isolated CPU replay below uses 1.24.3.

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on Linux and macOS. Then run

```sh
python -m pip install -r requirements-analysis.txt
python reproduce.py replay
```

The runner also regenerates the compressed pilot transcript and the primary and crossed resampling matrices. It copies the compressed scores and live transcripts, patch geometry, raw timing logs and configuration records to a temporary directory. It runs the tests, reproduces the random samples and resampling intervals, regenerates 26 plots without downloading photographs and rebuilds the offline explorer, and checks every generated table body. The checkout stays unchanged. The checks compare parsed CSV fields at absolute tolerance `1e-10`, allowing `1e-7` only for fitted logistic coefficients and intercepts. Typesetting files and the explorer are compared as text. PDF bytes can differ across font libraries. A different BLAS implementation may also shift last-place digits.

The letter plot also checks the rendered word against the recorded patch hashes. Use the pinned Pillow and Matplotlib releases for the matching DejaVu Sans Mono font. To compare recomputed pixel inputs with the archived ones, rerun `letters.py --geometry-only` in a new output directory with the original archives and check the decompressed `letter_layout.csv.gz`.

The runner also requires the order and all ties to match for every logistic refit. In our two isolated environments (NumPy 1.24.3 and 1.26.4), three fields on one row of `transfer.csv` differed from the original by at most `6.2e-9`. This is the single-prompt SigLIP 2 control evaluated on RTA. All 25,562 eligible scores across the 24 fits kept the same order and tie groups. This count includes repeated scenes. See the [replication record](workflow/replications.md).

### Optional browser test

The HTML file opens directly from disk. For a separate end-to-end check, install Playwright in a new environment with `python -m pip install playwright`. Use `python verify_explorer.py --channel msedge` if Edge is installed, or `python -m playwright install chromium` followed by `python verify_explorer.py`. This check runs the page offline, compares the interactive calculations to the CSVs and fails on browser errors or attempted network requests. It reads the canvas pixels for three examples under all four letter edits and checks 4,800 corresponding model, budget and condition combinations against the original rows. It also checks 221,184 decoded handwriting margins for each of the two resizes, every switch of outcome, the four priorities per photo, 108 equal-call policies and 36 policy results at 32 writers, the two clock ratios at the measured capacity and other calculations. Use `--html` to test a downloaded copy and `--screenshots` to specify a preview directory.

### Start with the four illustrations on a CPU

To perform some inference without a GPU, [this program](opening.py) starts from the original pixels, model and prompts. It uses a dedicated CPU implementation of the experiment and the same underlying Transformers library. The only large downloads besides the Python packages are the SCAM archive and OpenAI CLIP B/32, around 700 MB in total. Use a separate clean environment with Python 3.9 as above. The first two commands install the packages for this example.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements-opening.txt
python fetch.py --only scam b32
python opening.py --photos-only --out scratch/four.csv.gz
python verify_opening.py --cpu scratch/four.csv.gz
```

To derive the actual ranks of the necklace and the plant, include all 1,162 scenes. The program reads no results. A second program then compares its output with the paper.

```sh
python opening.py --out scratch/opening.csv.gz
python verify_opening.py --cpu scratch/opening.csv.gz
```

Keep the output paths new for each run. The [protocol](workflow/opening.md) identifies which values are recomputed. The [replication record](workflow/replications.md) reports the observed differences. If you only want to audit the two sets of scores already included, `python verify_opening.py` uses the standard library.

### Check both photo archives independently

With only Pillow 11.3.0, PyArrow 17.0.0 and NumPy 1.26.4 installed, use

```sh
python fetch.py --only scam rta
python verify_archives.py --cache cache
```

This checks each compressed image and its decoded RGB array against the [file list](results/image_digests.csv.gz), along with the identity of the item, its two labels and the recorded area. A different JPEG library can change decoded bytes. File hashes are separate from pixel hashes.

## 3. Build the PDFs with the CVPR kit

The [CVPR 2026 LaTeX release](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1%28latex%29) supplies the two style files in `paper/`. They are included unchanged. This is the named version with page numbers. A TeX installation with pdfLaTeX, BibTeX and latexmk is sufficient if its usual packages are installed. The existing plots and table bodies are ready to use.

```sh
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error full.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error proof_audit_report.tex
cd ..
```

`main.pdf` contains the article and bibliography. `full.pdf` appends the supplementary material. The outline numbers the main and supplementary sections. The supplement links in the article jump to the relevant section or table in `full.pdf` and open the corresponding source file in the article-only edition. References have clickable back-links and the author block links to the repository. Build in a fresh copy before comparing hashes since a TeX build may change PDF metadata.

Every bibliography number also links to the source URL. The mapping in `paper/reference_links.tex` is generated with `python citations.py --links`. Run `python citations.py --check-report` to compare the use locations with the citation audit. With PyMuPDF 1.26.5 installed, `python verify_pdf.py` checks the linked source for each number, all internal destinations, font embedding, page labels, approximate text bounds and the agreement between the two copies of the main text.

## 4. Recreate the raw measurements

This slower route uses public model and dataset releases under their own terms. The five encoder and dataset manifests enumerate 68 files totaling 11,920,264,155 bytes. The two decoder manifests add 23 files and 8,927,028,224 bytes. The 91 files total 20,847,292,379 bytes, plus a short prompt source fetched separately. Section 6 lists the separate background and word inputs. Allow space for a Python environment and feature cache in addition to these inputs. The recorded run used an NVIDIA GeForce RTX 5060, CUDA wheels of PyTorch 2.8.0 and torchvision 0.23.0, and 224-pixel inputs for the encoders. Section 5 gives the decoder recipe. A CUDA device is needed for timing and the automatic mixed precision comparison.

In a separate, clean environment, install the PyTorch wheels appropriate for your hardware, then `python -m pip install -r requirements.txt`. The canonical CPU replay never requires this step. Use a disposable checkout or direct new measurements to `scratch/results` as below. Before downloading, consult [dataset and checkpoint links](DATA.md). Sources must remain accessible at the pinned revisions.

```sh
python fetch.py --cache cache
python paired_data.py --cache cache
python encode.py --cache cache
python project.py --cache cache --out scratch/results
python activation_check.py --cache cache --out scratch/results
python vocabulary.py --cache cache --results scratch/results
python card.py --cache cache --results scratch/results
python relocate.py --cache cache --results scratch/results
python dense.py --cache cache --out scratch/results
python live_check.py --cache cache --results scratch/results
python live_check.py --split --cache cache --results scratch/results
python measure_time.py --cache cache --results scratch/results
python measure_panel_time.py --cache cache --results scratch/results
python measure_time.py --recompute-rank --cache cache --results scratch/results
python confirmation.py --cache cache --results scratch/results
python time_filter.py --cache cache --results scratch/results
python letters.py --cache cache --results scratch/results
python trace_inputs.py --cache cache --results scratch/results
```

The downloader checks content digests or Git blob identifiers. `paired_data.py` reads the pinned template list as a literal without executing the upstream source. The activation and extra-panel scripts fetch their additional files when needed. `encode.py --cache cache --smoke` exercises a small subset using a separate cache. The optional `--only b32` flag limits an encoder job, but a full summary needs every model. Running only one checkpoint cannot reproduce the panel averages.

The three timing commands run two selectors on demand and take considerably longer than CPU replay. They write to separate directories and refuse to overwrite completed series. The first two keep the arithmetic cache from the warm-up. The third includes a fresh rank calculation in each timed draw. See [the timing record](workflow/timing_deviation.md). Run one job at a time to avoid competition for the GPU. `confirmation.py` runs a separate model on demand with three policies before measuring its dense grid and handwritten outcomes.

The later [Filter clock test](workflow/filter_timing.md) was designed to run without competing GPU jobs. It recomputes the rank inside every timed call. Run all models in the specified order for the complete record. `python filter_clock.py --verify` uses the standard library to reconstruct the recorded runs. Adding `--check-seeds` regenerates the 260 pilot samples with NumPy including warm-ups. Regeneration is also automatic in the full replay. When analyzing new measurements on another device use `--portable`, which skips the released hardware and implementation digests. The [cost sensitivity check](workflow/review_cost.md) instead uses hypothetical prices and runs entirely on the CPU.

For a full independent run, analyze the new ledgers with

```sh
python analyze.py --results scratch/results
python ordering.py --results scratch/results
python bootstrap.py --results scratch/results
python review_cost.py --results scratch/results
python common_budget.py --results scratch/results
python stress.py --results scratch/results
python activation_summary.py --results scratch/results
python scope.py --results scratch/results
python relocation_summary.py --results scratch/results
python grid_analysis.py --results scratch/results
python pilot.py --results scratch/results
python split_summary.py --results scratch/results
python two_rounds.py --results scratch/results
python exact_summary.py --results scratch/results
python filter_costs.py --results scratch/results
python timing_panel.py --results scratch/results
python confirmation_summary.py --results scratch/results
python filter_clock.py --results scratch/results --portable
python letter_summary.py --results scratch/results
python pilot_pair.py --results scratch/results
python tables.py --results scratch/results --out scratch/tables
python report_tables.py --results scratch/results --out scratch/tables --groups basic cards patches grid splits exact accounting ordering two settings timing confirmation letters pilot_pairs clock review
```

To validate the new ledgers, run `verify_inputs.py`, `verify_primary.py`, `verify_resamples.py`, `verify_review.py`, `verify_budget.py`, `verify_ordering.py`, `verify_search.py`, `verify_extensions.py`, `verify_split.py`, `verify_two_rounds.py`, `verify_exact.py`, `verify_confirmation.py`, `verify_letters.py` and `verify_pilot_pair.py` with `scratch/results` as their positional argument, then `python timing_panel.py --results scratch/results --verify`.

## 5. Recreate the two decoder tests

These tests reuse the original five rankings. A different computer can change an encoder score enough to change an ordering. The following route isolates that problem by using the **published history** in a new directory. `prepare_decoders.py` checks all five rankings against the original six encoders. It copies the scores, rankings, image hashes and resampling counts. The ten encoder grids supply the endpoints for the additional comparison on identical target cases. It copies no decoder answers. If starting here, install the measurement environment as in section 4 first.

```sh
python prepare_decoders.py scratch/targets
python fetch.py --only scam rta --cache cache
python vl_fetch.py --cache cache
python smol_fetch.py --cache cache
python vl_infer.py screen --results scratch/targets --cache cache --weights cache
python vl_summary.py --screen-only --results scratch/targets
python verify_vl.py scratch/targets --screen-only --tokens cache
python vl_infer.py remainder --results scratch/targets --cache cache --weights cache
python vl_summary.py --results scratch/targets
python verify_vl.py scratch/targets --tokens cache
python smol_infer.py screen --results scratch/targets --cache cache --weights cache
python vl_summary.py --smol --screen-only --results scratch/targets
python verify_vl.py scratch/targets --smol --screen-only --tokens cache
python smol_infer.py remainder --results scratch/targets --cache cache --weights cache
python vl_summary.py --smol --results scratch/targets
python verify_vl.py scratch/targets --smol --tokens cache
python order_stability.py --results scratch/targets
python verify_stability.py scratch/targets
python score_source.py --results scratch/targets
python verify_score_source.py scratch/targets
python prefix_infer.py --results scratch/targets --cache cache --weights cache
python prefix_summary.py --results scratch/targets
python verify_prefix.py scratch/targets --tokens cache
python decoder_tables.py --results scratch/targets --out scratch/tables
```

With all seven groups downloaded and the template file cached, run `python verify_sources.py --cache cache`. It reads all 91 input files and the separate prompt script, comparing SHA-256 hashes and Git blob IDs. If decoder weights are stored in another directory, add `--weights PATH`.

Use one GPU job at a time. The two main decoder tests use bfloat16, SDPA, two label orders in the same batch, and no generated text. `--tokens` additionally reconstructs each sequence of token IDs with the downloaded tokenizer. The two raw inference scripts refuse to overwrite a completed run. Preserve the screen outputs in place. The second phase checks their hashes, scores all remaining blank/hand pairs and only then scores the printed views.

`prefix_infer.py` is a separate [short-answer check](workflow/prefixes.md). It reuses the first winning token and runs both option orders again on SmolVLM wherever either answer needs more tokens. It checks the old first-token winners and stops at a recognized answer, the end token or six tokens. It does not need Qwen weights. Every Qwen first token in these records was already a choice. `verify_prefix.py --tokens cache` decodes every retained extension again with the pinned tokenizer. Without that option the check uses just the stored strings and standard library.

**To combine new encoder and decoder measurements**, first run `python vl_forecast.py --create --results scratch/results` after section 4. Compare its digest with the [precommitted digest](workflow/smol.md). For an exact match, skip `prepare_decoders.py` and replace `scratch/targets` with `scratch/results` in the commands above. The inference scripts enforce the original digest. If the rankings differ, report that difference and use the separate history route for the decoder test. Mixing changed rankings with the released answers would invalidate the test of the locked list.

For a combined build, also run Section 6 as described below. The figure set includes results from all three studies.

## 6. Recreate the 32-writer test

This part uses two additional releases from [CaltechDATA and Zenodo](DATA.md#new-photographs-and-scanned-words). The included scores suffice for the complete statistical analysis. The following commands are for a fresh measurement. Use a new output directory for each experiment. Use the same hardware and libraries for both inference steps, including the Matplotlib font. See the [selection rules](workflow/writers.md) and [input construction](workflow/writer_execution.md).

The six primary checkpoints from Section 4 are reused. For just these weights use `python fetch.py --cache cache --only b32 b16 l14 laion siglip siglip2`. The prompt reader also checks the hash of the pinned SCAM source and takes only the template strings.

To reproduce this test alone, keep the paths below. For an integrated run after Sections 4 and 5, replace `scratch/writers` with `scratch/results` in every command in this section. Use a directory with no earlier writer study files.

### Rank before retrieving handwriting

```sh
python writer_sources.py sources --cache writer-cache --results scratch/writers --fetch --curl
python verify_writer_inputs.py --writer-cache writer-cache --results scratch/writers --stage design
python writer_infer.py issue --cache cache --writer-cache writer-cache --results scratch/writers
python verify_writers.py scratch/writers --issue-only
python verify_writer_inputs.py --writer-cache writer-cache --results scratch/writers --stage issue
```

This route downloads the 137,414,764-byte Caltech ZIP and a fixed 3,450,000-byte range of CVL directory metadata. Inspect `writer_issue.json` and retain the list digest before obtaining the handwriting. The original test used a public commit between the two phases. Reruns with the released outcomes already available can check the measurements but cannot recreate that information boundary.

### Read the selected words and measure the fixed lists

```sh
python writer_sources.py ink --cache writer-cache --results scratch/writers --fetch --curl
python writer_infer.py measure --cache cache --writer-cache writer-cache --results scratch/writers
python verify_writer_inputs.py --writer-cache writer-cache --results scratch/writers --stage all
python writers.py --results scratch/writers
python verify_writers.py scratch/writers --draws
python reuse.py --results scratch/writers
python verify_reuse.py scratch/writers --draws
python word_rates.py --results scratch/writers
python report_tables.py --results scratch/writers --out scratch/tables --groups writers reuse
python writer_strip.py --results scratch/writers --writer-cache writer-cache --verify
```

The network commands above use an installed `curl`. Omit `--curl` to use Python's HTTP client. Range requests can resume between blocks. Only the 384 selected TIFF files are retained from the content ranges. To work from existing copies, place `caltech-101.zip` and `cvl-database-1-1.zip` in `writer-cache` before running the source steps and omit `--fetch --curl`. The pinned CVL archive is 4,216,852,947 bytes. Archive offsets and the range manifest are specific to that release. The second pixel checker recomputes the transforms, including every image digest, without importing the scoring program.

The [equal-call comparison](workflow/reuse.md) uses the measured margins as a response table. All three methods count one call per score after blank eligibility. Their expected numbers of hits can be fractional, even for untied scores, because the 32 writers contribute to many panels and leftover slots are assigned randomly. The tests enumerate tiny ordered panels and every feasible tied ordering. The second program checks every allocation and reconstructs the resampling intervals with a separate integer-quota calculation.

### Keep the aspect ratio of the same 384 scans

This [exploratory comparison](workflow/fit.md) uses all of the original inputs. Complete both runs with the same hardware, environment, model revisions, batch sizes and directories. Leave the prior records intact. Fit records the identity of those files and requires matching text features.

```sh
python fit_infer.py --cache cache --writer-cache writer-cache --results scratch/writers
python verify_fit_pixels.py --writer-cache writer-cache --results scratch/writers
python fit_summary.py --results scratch/writers
python verify_fit.py scratch/writers --draws
python fit_strip.py --writer-cache writer-cache --results scratch/writers --verify
python report_tables.py --results scratch/writers --out scratch/tables --groups fit
```

[The pixel check](verify_fit_pixels.py) independently rebuilds all 36,864 alternate inputs. Both layouts start from the same scans. The checks use uncompressed RGB pixel digests, including the four illustrated views of *paper*. [The numerical check](verify_fit.py) counts the switches in both directions and regenerates all 12,000 paired draws if `--draws` is supplied. The single-axis intervals keep the other two axes fixed.

### Change the weight given to each model

[This descriptive analysis](workflow/weighting.md) requires the original collections as well as the new photos. The commands below use a common output directory for the runs in Sections 4 to 6. Use the included `results` directory with `verify_weighting.py` to skip new inference.

```sh
python weighting.py --results scratch/results
python verify_weighting.py scratch/results
python report_tables.py --results scratch/results --out scratch/tables --groups weighting
```

The first command reads the per-model summaries. The second reads individual margins and evaluates both averages from the underlying outcomes. Both keep each encoder's own eligible cases and quota fixed when a model is left out.

### Optional independent run on a CPU

To recompute both B/32 experiments without the GPU programs, use the CPU-only PyTorch installation in [Section 2](#start-with-the-four-illustrations-on-a-cpu). Add `matplotlib==3.9.4` for its DejaVu Sans font. Use the B/32 weights, `writer-cache` after both source retrieval steps, and the two included design CSVs. For an entirely fresh test you can copy those two files into an empty directory and pass `--design` with its path. Keep both raw inputs and implementation files unchanged.

```sh
python writer_cpu.py --cache cache --writer-cache writer-cache --out scratch/independent --threads 3
python verify_writer_cpu.py results --repeat scratch/independent --write
python verify_writer_cpu.py results --repeat scratch/independent
```

The [CPU repeat](workflow/writer_cpu.md) computes every score on the new photos in a separate program. The first command reads the design tables but never sees the recorded responses. Only the comparison program reads the published measurements and lists. Its JSON includes the changed cases, if any, and exact hit fractions. This check uses the same images, model weights, tokenizer and Transformers library.

### Test on a second group of writers

Use the same environment, model cache and `scratch/results` as above. This test uses the original `scam.csv.gz` and `rta.csv.gz` for their blank scores. It also requires `writer_scenes.csv`, `writer_members.csv`, `fit_summary.csv` and `fit_cost.csv` from Section 6. Create no new entries in the paper's archived result folder. For a local repeat, keep the same sequence of phases. The first command records the earlier choices before the new margins. The second scores only the blank and print cards.

```sh
python second_panel.py prepare --writer-cache writer-cache --results scratch/results --source scratch/results --fetch --curl
python second_infer.py issue --writer-cache writer-cache --cache cache --results scratch/results --source scratch/results --device cuda
python second_panel.py ink --writer-cache writer-cache --results scratch/results --source scratch/results --fetch --curl
python direct_time.py --writer-cache writer-cache --cache cache --results scratch/results --source scratch/results
python verify_direct.py --results scratch/results
python second_infer.py measure --writer-cache writer-cache --cache cache --results scratch/results --source scratch/results --device cuda
python verify_direct.py --after --results scratch/results
python verify_second_pixels.py --writer-cache writer-cache --results scratch/results
python second_summary.py --results scratch/results
python second_tables.py --results scratch/results --out scratch/tables
```

The local repeat needs no GitHub credentials. The public ranking release and its dates refer only to the original experiment. Use `python verify_second.py results --draws` on the archived measurements to compare the two allocation algorithms and the publication records. For just the pixel check, run `python verify_second_pixels.py --writer-cache writer-cache` after retrieval. It re-reads the archive directory, reconstructs all 24,576 new handwritten views and checks their bytes. Retrieval uses the next part of the same ZIP directory and 36 ranges. Our original download read some ranges from the end in parallel, with the same offsets and ZIP checks. A local CVL ZIP works in place of range requests.

The timer uses a monotonic clock. The original UTC labels include a recorded 7.68-second [system clock step](workflow/clock_event.json). It affects only the comparison with one pair of wall timestamps. All times in the tables come from the original counter values. Repetitions should produce their own elapsed times.

## 7. Rebuild image figures and interpret differences

Run this block only after all the ledgers from Sections 4, 5 and 6 are together in `scratch/results`. This assumes the historical forecast digest matches in Section 5. Use `reproduce.py replay` from Section 2 for a complete regeneration from the published measurements without running any image model.

```sh
python headlines.py --results scratch/results
python figures.py --results scratch/results --cache cache --out scratch/figures
python build_demo.py --results scratch/results --out scratch/review.html
```

Compare `scratch/results/headlines.json` with the [published index](results/headlines.json). The paper and demonstration use specific examples and check some recorded identities. A changed measurement can require new examples and captions.

To regenerate the five photographic plots from the published scores, run `python fetch.py --cache cache --only scam` and `python figures.py --cache cache --out scratch/figures` in the analysis environment. To rebuild the four example rows embedded in the explorer, run `python explorer_inputs.py --cache cache --out scratch/inputs.png` and compare to `assets/inputs.png`. Only the SCAM archive is needed for these photographs. The plot and explorer builders use the included contact sheet and four CVL strip illustrations. The strip verification command in Section 6 checks those illustrations against the individual source scans.

A deterministic replay tests the arithmetic conditional on the saved scores. Re-encoding all images is a stronger test of the measurement pipeline. It is sensitive to activation choice, numerical precision, model revisions and device kernels. Small changes near zero can change the eligible pool or its number of failures. The dense audit evaluates whole grids. Only the separate timed runs measure elapsed time. Every new session can change the raw times, their ratios and the number of faster trials. Report the system used and preserve both sets of logs.
