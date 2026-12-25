# hanparse-vl-2b — a 2B Korean document reading model

[한국어](README.md)

[hanparse-vl](https://github.com/LeeGyeongPil/hanparse-vl) fine-tunes a 4B vision-language model to turn Korean document page images into structured text (Markdown with HTML tables). This repo asks whether a **2B model** can do the same job:

1. With the same data in the same order, how close does the 2B model get to the 4B scores?
2. Can other training methods close the remaining gap?
3. Do the scores hold after compression down to 4 bits? (We do not go below 4 bits.)

> **Status:** training is scored up to E-007 and checked on unused pages; compression tests down to 4 bits are done, a second pass over the full training set (E-009) brought no gain, and a run distilled from the 4B (E-010) is being scored on all 877 KoOCR pages. Plans and pass/fail rules are in [research/LOG.md](research/LOG.md), results in [research/experiments.md](research/experiments.md) and compression notes in [research/compression.md](research/compression.md) (all in Korean).

## Results so far

<!-- RESULTS:START -->
The current best is E-007: after the five stages that mirror the 4B (E-001 to E-005), one more pass on weak areas (tables, photographed prints, handwriting, notes, exam sheets) with a larger LoRA (rank 64). Eight of nine metrics pass, and every gap to the 4B in the table below is within 0.02. However, on 639 benchmark pages that were not used to pick the model, the total is 0.039 below the 4B (0.834 vs 0.873; 0.838 vs 0.868 on all 877 public pages). The verdict is therefore **not yet on par with the 4B**. Wide tables and exam sheets are the weak spots. A second pass over the full training set (E-009) left the 877-page total unchanged at 0.838, so E-007 stays the base.

![Scores of the untrained 2B, 2B E-007 and the 4B on nine target metrics](docs/images/goal.en.png)

| Metric | Pages | 2B, untrained (E-000) | 2B (E-007) | 4B (E-027) | Target |
|---|---|---|---|---|---|
| Press releases: text (1-CER) / table TEDS / reading order | 272 | 0.533 / 0.525 / 1.000 | 0.976 / 0.955 / 1.000 | 0.989 / 0.9496 / 1.000 | 0.95 |
| Two-column minutes: text / reading order | 39 | 0.533 / 0.832 | 0.980 / 0.998 | 0.989 / 0.995 | 0.95 |
| Synthetic handwriting: text | 60 | 0.440 | 0.991 | 0.992 | 0.95 |
| Charts: values / description facts | 116 | 0.573 / 0.750 | 0.966 / 0.970 | 0.966 / 0.970 | 0.95 |
| KoOCR-Bench v2 total, without AI Hub-sourced pages | 238 | 0.693 | 0.859 | 0.879 | 0.90 |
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

The same model moves by about 0.01 when the arithmetic changes slightly, so small differences between these formats are not a ranking. bf16 was run with vLLM and the GGUF files with llama.cpp; all sizes are GGUF file sizes. The E-007 scores in the table above were measured with weights converted to 8 bits (FP8) at load time, so they differ slightly from bf16 here. Other formats, including 4-bit GPTQ, are covered in [research/compression.md](research/compression.md) (in Korean).

## Method

Training and evaluation use the hanparse-vl code unchanged; only the base model becomes [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). Training is 4-bit QLoRA (rank 16) on one NVIDIA RTX 5060 8GB GPU (WSL2).

## License and sources

Code and docs are Apache-2.0, as is the Qwen3.5-2B base model. Training data: Ministry of the Interior and Safety press releases marked KOGL Type 0/1, National Assembly minutes (KOGL Type 1), and synthetic pages drawn with SIL Open Font License fonts. Source documents and page images are not published here.
