# hanparse-vl-2b — a 2B Korean document reading model

[한국어](README.md)

[hanparse-vl](https://github.com/LeeGyeongPil/hanparse-vl) fine-tunes a 4B vision-language model to turn Korean document page images into structured text (Markdown with HTML tables). This repo asks whether a **2B model** can do the same job:

1. With the same data in the same order, how close does the 2B model get to the 4B scores?
2. Can other training methods close the remaining gap?
3. Do the scores hold after compression down to 4 bits? (We do not go below 4 bits.)

> **Status:** training is done up to E-010 and compression down to 4 bits (1.96 GB); the release files are ready. A 0.8B model is now being tested the same way. Most 2B metrics are within 0.02 of the 4B, but the public benchmark total is about 0.02 lower, so parity with the 4B is **not confirmed**. Plans and pass/fail rules are in [research/LOG.md](research/LOG.md), results in [research/experiments.md](research/experiments.md) and compression notes in [research/compression.md](research/compression.md) (all in Korean).

## Results so far

<!-- RESULTS:START -->
The current best is E-010. After the five stages that mirror the 4B (E-001 to E-005), one more pass on weak areas with a larger LoRA (rank 64, E-007) was followed by distillation: 1,081 pages never used in training, labeled by the 4B and mixed with ground-truth pages (E-010). The total on all 877 public benchmark pages was 0.852, 0.016 below the 4B (0.868), which met the rule set in advance (every metric within 0.02) once. Nearly identical weights prepared for release then scored 0.844 on the same pages, 0.024 below. So the supported claim is **eight metrics within 0.02 of the 4B and a benchmark total about 0.02 lower**; parity is not confirmed. The gain over E-007 (0.838) is 0.006 to 0.013, and the low end is within the error. General tables and exam sheets are clearly weaker than the 4B.

![Scores of the untrained 2B, 2B E-010 and the 4B on nine target metrics](docs/images/goal.en.png)

| Metric | Pages | 2B, untrained (E-000) | 2B (E-010) | 4B (E-027) | Target |
|---|---|---|---|---|---|
| Press releases: text (1-CER) / table TEDS / reading order | 272 | 0.533 / 0.525 / 1.000 | 0.978 / 0.949 / 1.000 | 0.989 / 0.9496 / 1.000 | 0.95 |
| Two-column minutes: text / reading order | 39 | 0.533 / 0.832 | 0.982 / 0.993 | 0.989 / 0.995 | 0.95 |
| Synthetic handwriting: text | 60 | 0.440 | 0.989 | 0.992 | 0.95 |
| Charts: values / description facts | 116 | 0.573 / 0.750 | 0.969 / 0.972 | 0.966 / 0.970 | 0.95 |
| KoOCR-Bench v2 total, sample (without AI Hub-sourced pages) | 238 | 0.693 | 0.863 | 0.879 | 0.90 |
| KoOCR-Bench v2 total, all public pages (without AI Hub-sourced pages) | 877 | – | 0.852 (re-measured 0.844) | 0.868 | 0.90 |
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

E-010 was checked in the same format. The 877-page benchmark total went from 0.852 to 0.846 and text accuracy on 402 minutes pages from 0.978 to 0.972, both within 0.01. The 4-bit build is 0.022 below the 4B on the benchmark.

<!-- 08B:START -->
## 0.8B trial (in progress)

Qwen3.5-0.8B went through the same five stages, with the same data in the same order as the 2B and 4B. It is far better than the untrained model but not on par with the 4B: every target metric except reading order is more than 0.02 below it, and taken together the scores have not improved since stage two. One more run with a larger adapter (rank 64) is under way. The reasons and the pass criteria are in D-010 of [research/LOG.md](research/LOG.md) (in Korean).

| Metric | 0.8B, untrained | 0.8B E-005 | 2B, same stage | 4B (E-027) |
|---|---|---|---|---|
| Press releases: text / tables | 0.511 / 0.495 | 0.950 / 0.894 | 0.970 / 0.954 | 0.989 / 0.950 |
| Minutes: text / reading order | 0.408 / 0.871 | 0.928 / 0.997 | 0.960 / 0.995 | 0.989 / 0.995 |
| Synthetic handwriting: text | 0.741 | 0.971 | 0.990 | 0.992 |
| Charts: values / description facts | 0.427 / 0.538 | 0.877 / 0.893 | 0.964 / 0.967 | 0.966 / 0.970 |
| KoOCR-Bench v2 total (238 pages, without AI Hub) | 0.644 | 0.789 | 0.838 | 0.879 |
<!-- 08B:END -->

## Method

Training and evaluation use the hanparse-vl code unchanged; only the base model becomes [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). Training is 4-bit QLoRA (rank 16 for E-001 to E-005, rank 64 from E-007) on one NVIDIA RTX 5060 8GB GPU (WSL2).

## License and sources

Code and docs are Apache-2.0, as is the Qwen3.5-2B base model. Training data: Ministry of the Interior and Safety press releases marked KOGL Type 0/1, National Assembly minutes (KOGL Type 1), and synthetic pages drawn with SIL Open Font License fonts. E-010 also uses answers written by our 4B model (E-027) for press-release and minutes pages from the same sources. Source documents and page images are not published here.
