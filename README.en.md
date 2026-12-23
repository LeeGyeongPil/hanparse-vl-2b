# hanparse-vl-2b — a 2B Korean document reading model

[한국어](README.md)

[hanparse-vl](https://github.com/LeeGyeongPil/hanparse-vl) fine-tunes a 4B vision-language model to turn Korean document page images into structured text (Markdown with HTML tables). This repo asks whether a **2B model** can do the same job:

1. With the same data in the same order, how close does the 2B model get to the 4B scores?
2. Can other training methods close the remaining gap?
3. Do the scores hold after compression down to 4 bits? (We do not go below 4 bits.)

> **Status:** training stages 1-5 are running back to back; stages 1-3 have been scored. Plans and pass/fail rules are in [research/LOG.md](research/LOG.md), results in [research/experiments.md](research/experiments.md) and compression notes in [research/compression.md](research/compression.md) (all in Korean).

## Results so far

<!-- RESULTS:START -->
Stage 3 of 5 (E-003, 14,101 steps in total) has been scored. The summed shortfall from the targets went 2.673 (untrained), 0.144 (stage 1), 0.073 (stage 2), 0.113 (stage 3); the 4B is at 0.021. Stage 3 is worse than stage 2: the public benchmark total fell from 0.844 to 0.814, mainly because a few photographed handwriting pages were written out as empty figures. Seven of nine metrics still pass.

![Scores of the untrained 2B, 2B E-003 and the 4B on nine target metrics](docs/images/goal.en.png)

| Metric | Pages | 2B, untrained (E-000) | 2B (E-003) | 4B (E-027) | Target |
|---|---|---|---|---|---|
| Press releases: text (1-CER) / table TEDS / reading order | 272 | 0.533 / 0.525 / 1.000 | 0.969 / 0.923 / 1.000 | 0.989 / 0.9496 / 1.000 | 0.95 |
| Two-column minutes: text / reading order | 39 | 0.533 / 0.832 | 0.977 / 0.997 | 0.989 / 0.995 | 0.95 |
| Synthetic handwriting: text | 60 | 0.440 | 0.991 | 0.992 | 0.95 |
| Charts: values / description facts | 116 | 0.573 / 0.750 | 0.953 / 0.953 | 0.966 / 0.970 | 0.95 |
| KoOCR-Bench v2 total, without AI Hub-sourced pages | 238 | 0.693 | 0.814 | 0.879 | 0.90 |
<!-- RESULTS:END -->

## Method

Training and evaluation use the hanparse-vl code unchanged; only the base model becomes [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). Training is 4-bit QLoRA (rank 16) on one NVIDIA RTX 5060 8GB GPU (WSL2).

## License and sources

Code and docs are Apache-2.0, as is the Qwen3.5-2B base model. Training data: Ministry of the Interior and Safety press releases marked KOGL Type 0/1, National Assembly minutes (KOGL Type 1), and synthetic pages drawn with SIL Open Font License fonts. Source documents and page images are not published here.
