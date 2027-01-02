# hanparse-vl-2b — a 2B Korean document reading model

[한국어](README.md)

[hanparse-vl](https://github.com/LeeGyeongPil/hanparse-vl) fine-tunes a 4B vision-language model to turn Korean document page images into structured text (Markdown with HTML tables). This repo asks whether a **2B model** can do the same job:

1. With the same data in the same order, how close does the 2B model get to the 4B scores?
2. Can other training methods close the remaining gap?
3. Do the scores hold after compression down to 4 bits? (We do not go below 4 bits.)

> **Status:** training is done up to E-013. All nine target metrics of the 2B are within 0.02 of the 4B, so it **meets the parity rule set in advance**. General tables are still a little over 0.03 lower, and part of the gain may be specific to this benchmark (see below). The 4-bit build (1.96 GB) and the release files were made from E-010; E-013 has not been compressed yet. A 0.8B model tested the same way fell short of both the 4B and the 2B. Plans and pass/fail rules are in [research/LOG.md](research/LOG.md), results in [research/experiments.md](research/experiments.md) and compression notes in [research/compression.md](research/compression.md) (all in Korean).

## Results so far

<!-- RESULTS:START -->
The current best is E-013. After the five stages that mirror the 4B (E-001 to E-005) came one more pass on weak areas with a larger LoRA (rank 64, E-007), then distillation with 1,081 pages never used in training and labeled by the 4B (E-010), and then training on 1,995 newly drawn pages shaped like the model's weak spots, mixed with earlier data (E-013).

The total on all 877 public benchmark pages was 0.859 and 0.862 in two runs, above E-010 (0.852 and 0.844) and within 0.01 of the 4B (0.868). The other eight metrics are also within 0.02 of the 4B. The three targeted areas (general tables, statistics tables and exam sheets) all improved; official gazettes and real-world document photos got slightly worse.

Read these numbers with care. The new pages were designed after looking at the layouts the model got wrong on this benchmark. No benchmark page or answer was used for training, but part of the gain may be specific to this benchmark. The 877 pages have also been used to choose between several models, so scores on unseen documents may be lower.

Two other methods tried at the same time ended at 0.842 and were not adopted. Averaging the weights of three models (E-011) hurt tables. DPO on better and worse sampled answers (E-012) improved exam sheets and repetition but hurt handwriting.

Next, E-014 was trained on more new table layouts. Tables improved (0.846 to 0.862), but three handwriting pages were answered with empty figure blocks, so the total stayed at 0.858 and E-013 remains the best. A change at run time, with no training, did help: re-reading only the pages that loop or come out in an odd form, using a slightly smaller image, lifts E-013 to 0.864 and 0.865. The 4B has not been run this way yet, so the table below does not include it. E-015, which also trains the image encoder, is in progress.

![Scores of the untrained 2B, 2B E-013 and the 4B on nine target metrics](docs/images/goal.en.png)

| Metric | Pages | 2B, untrained (E-000) | 2B (E-013) | 4B (E-027) | Target |
|---|---|---|---|---|---|
| Press releases: text (1-CER) / table TEDS / reading order | 272 | 0.533 / 0.525 / 1.000 | 0.981 / 0.957 / 1.000 | 0.989 / 0.9496 / 1.000 | 0.95 |
| Two-column minutes: text / reading order | 39 | 0.533 / 0.832 | 0.981 / 0.997 | 0.989 / 0.995 | 0.95 |
| Synthetic handwriting: text | 60 | 0.440 | 0.989 | 0.992 | 0.95 |
| Charts: values / description facts | 116 | 0.573 / 0.750 | 0.970 / 0.969 | 0.966 / 0.970 | 0.95 |
| KoOCR-Bench v2 total, sample (without AI Hub-sourced pages) | 238 | 0.693 | 0.867 (re-measured 0.873) | 0.879 | 0.90 |
| KoOCR-Bench v2 total, all public pages (without AI Hub-sourced pages) | 877 | – | 0.859 (re-measured 0.862) | 0.868 | 0.90 |
<!-- RESULTS:END -->

## Compression

E-007 was compressed down to 4 bits and scored on the same pages. The smallest format in which no target metric dropped by more than 0.01 is **GGUF Q4_K_M with an importance matrix, 1.96 GB**.

| Format | Bits | Size (GB, incl. image encoder) | Press releases: text / tables | Charts: values / facts | KoOCR total |
|---|---|---|---|---|---|
| bf16 | 16 | 4.45 | 0.974 / 0.946 | 0.969 / 0.970 | 0.846 |
| GGUF Q8_0 | 8 | 2.68 | 0.972 / 0.944 | 0.970 / 0.963 | 0.841 |
| GGUF Q6_K | 6 | 2.23 | 0.972 / 0.947 | 0.971 / 0.970 | 0.845 |
| GGUF Q5_K_M | 5 | 2.09 | 0.970 / 0.953 | 0.970 / 0.963 | 0.845 |
| **GGUF Q4_K_M** | 4 | **1.96** | 0.976 / 0.949 | 0.970 / 0.967 | 0.837 |

The same model moves by about 0.01 when the arithmetic changes slightly, so small differences between these formats are not a ranking. bf16 was run with vLLM and the GGUF files with llama.cpp; all sizes are GGUF file sizes. The formats were compared on E-007, the base model at that time. Other formats, including 4-bit GPTQ, are covered in [research/compression.md](research/compression.md) (in Korean).

E-010 was checked in the same format. The 877-page benchmark total went from 0.852 to 0.846 and text accuracy on 402 minutes pages from 0.978 to 0.972, both within 0.01. The 4-bit build is 0.022 below the 4B on the benchmark. E-013 has not been compressed yet.

<!-- 08B:START -->
## 0.8B trial

Qwen3.5-0.8B went through the same five stages, with the same data in the same order as the 2B and 4B, plus one more pass with a larger adapter (rank 64). **It is not on par with the 4B:** press releases, minutes and handwriting are 0.01–0.03 lower, charts 0.06, and the public benchmark 0.11. The decisions are in D-010 to D-013 of [research/LOG.md](research/LOG.md) (in Korean).

| Metric | 0.8B, untrained | 0.8B E-006 | 2B, same stage | 4B (E-027) |
|---|---|---|---|---|
| Press releases: text / tables | 0.511 / 0.495 | 0.965 / 0.938 | 0.976 / 0.955 | 0.989 / 0.950 |
| Minutes: text / reading order | 0.408 / 0.871 | 0.960 / 0.994 | 0.980 / 0.998 | 0.989 / 0.995 |
| Synthetic handwriting: text | 0.741 | 0.974 | 0.991 | 0.992 |
| Charts: values / description facts | 0.427 / 0.538 | 0.906 / 0.911 | 0.966 / 0.970 | 0.966 / 0.970 |
| KoOCR-Bench v2 total (238 pages, without AI Hub) | 0.644 | 0.773 | 0.859 | 0.879 |

It was compressed down to 4 bits, but only **8-bit (1.02 GB)** kept every target metric within 0.01. The 2B passed the same rule at 4 bits. The 6-bit build missed on one metric, chart description facts, by an amount within the error.

| Format | Size (GB, incl. image encoder) | Press releases: text / tables | Minutes: text (402 pages) | Charts: values / facts | KoOCR total (238 pages) |
|---|---|---|---|---|---|
| bf16 | 1.73 | 0.971 / 0.951 | 0.954 | 0.921 / 0.922 | 0.781 |
| **GGUF Q8_0** | **1.02** | 0.967 / 0.945 | 0.961 | 0.918 / 0.925 | 0.775 |
| GGUF Q6_K | 0.84 | 0.969 / 0.949 | 0.958 | 0.911 / 0.907 | 0.784 |
| GGUF Q5_K_M | 0.79 | 0.969 / 0.949 | 0.937 | 0.926 / 0.908 | 0.789 |
| GGUF Q4_K_M | 0.74 | 0.967 / 0.936 | 0.943 | 0.911 / 0.879 | 0.779 |

If 2 GB is affordable, use the 4-bit 2B build (1.96 GB). It matches or beats the 8-bit 0.8B on every target metric except reading order on minutes, by 0.05 on charts and 0.07 on the public benchmark (0.846 against 0.781 on all 877 pages).
<!-- 08B:END -->

## Method

Training and evaluation use the hanparse-vl code unchanged; only the base model becomes [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). Training is 4-bit QLoRA (rank 16 for E-001 to E-005, rank 64 from E-007) on one NVIDIA RTX 5060 8GB GPU (WSL2).

## License and sources

Code and docs are Apache-2.0, as is the Qwen3.5-2B base model. Training data: Ministry of the Interior and Safety press releases marked KOGL Type 0/1, National Assembly minutes (KOGL Type 1), and synthetic pages drawn with SIL Open Font License fonts. E-010 also uses answers written by our 4B model (E-027) for press-release and minutes pages from the same sources. Source documents and page images are not published here.
