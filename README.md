# hanparse-vl-2b — 한국어 문서 인식 모델을 2B 크기로

> **English summary** — This repo tracks the 2B version of [hanparse-vl](https://github.com/LeeGyeongPil/hanparse-vl), a Korean document page-image-to-text model. The question: trained with exactly the same data and schedule, how close does Qwen3.5-2B get to the 4B model, and how small can it be compressed (never below 4 bits) before accuracy drops? Plans, pass/fail rules and results are logged as the work goes on, failures included. See [README.en.md](README.en.md).

[hanparse-vl](https://github.com/LeeGyeongPil/hanparse-vl)은 한국어 문서 쪽 이미지를 구조화 텍스트(Markdown + HTML 표)로 옮기는 4B 모델 연구입니다. 이 레포는 같은 일을 **2B 모델**로 할 수 있는지 확인합니다.

1. 똑같은 데이터·똑같은 순서로 학습하면 2B 가 4B 점수에 얼마나 가까워지는가
2. 모자란 만큼을 다른 학습 방법으로 메울 수 있는가
3. 4비트까지 압축해도 점수가 지켜지는가(4비트보다 더 줄이지는 않습니다)

> **상태:** 1~5단계 학습과 채점을 마쳤고, 모자란 곳을 겨냥한 추가 실험(E-006·E-007)을 돌리는 중입니다. 계획과 판정 기준은 [research/LOG.md](research/LOG.md), 결과는 [research/experiments.md](research/experiments.md), 압축에 쓰는 기법은 [research/compression.md](research/compression.md)에 있습니다.

## 지금까지의 결과

<!-- RESULTS:START -->
4B 와 똑같은 데이터·순서의 다섯 단계(누적 24,155스텝)를 마쳤습니다. 목표까지 남은 합은 원본 2.673 → 0.144 → 0.073 → 0.113 → 0.064 → 0.062 이고 4B 는 0.021 입니다. 9개 지표 중 8개가 목표를 넘었습니다. 하지만 공개 벤치마크 종합(−0.041)과 회의록 글자(−0.029)가 4B 보다 0.02 넘게 낮아, 미리 정한 기준으로는 **아직 4B 에 준하지 않습니다.** 모자란 곳을 겨냥한 다음 실험(E-006·E-007)을 이어 갑니다.

![목표 지표 9개에서 원본 2B, 2B E-005, 4B 의 점수](docs/images/goal.ko.png)

| 지표 | 쪽수 | 원본 2B(E-000) | 2B(E-005) | 4B(E-027) | 목표 |
|---|---|---|---|---|---|
| 보도자료 글자(1−CER) / 표 TEDS / 읽기 순서 | 272 | 0.533 / 0.525 / 1.000 | 0.970 / 0.954 / 1.000 | 0.989 / 0.9496 / 1.000 | 0.95 |
| 2단 회의록 글자 / 읽기 순서 | 39 | 0.533 / 0.832 | 0.960 / 0.995 | 0.989 / 0.995 | 0.95 |
| 합성 손글씨 글자 | 60 | 0.440 | 0.990 | 0.992 | 0.95 |
| 차트 수치 / 설명 사실 | 116 | 0.573 / 0.750 | 0.964 / 0.967 | 0.966 / 0.970 | 0.95 |
| KoOCR-Bench v2 종합(AI Hub 출처 쪽 제외) | 238 | 0.693 | 0.838 | 0.879 | 0.90 |
<!-- RESULTS:END -->

## 학습 방법

학습·평가 코드는 [hanparse-vl](https://github.com/LeeGyeongPil/hanparse-vl)의 것을 그대로 쓰고, 바탕 모델만 [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)로 바꿉니다. NVIDIA RTX 5060 8GB GPU 한 장(WSL2)에서 4비트 QLoRA(rank 16)로 학습합니다. 단계마다 쓰는 데이터와 학습률은 [research/LOG.md](research/LOG.md)의 D-001 에 있습니다.

## 구성

| 경로 | 내용 |
|---|---|
| `research/LOG.md` | 결정과 판정 기준(실행 전에 적음), 판정 |
| `research/experiments.md` | 실험마다 설정과 결과 |
| `research/compression.md` | 압축 형식·기법 정리와 압축본 비교 |
| `research/plot_goal.py` | 목표 지표 그림(원본 2B · 새 2B · 4B) |
| `compress/build_gguf.sh` | 합친 모델을 GGUF 8·6·5·4비트로 줄이기 |
| `compress/gguf_run.py` | GGUF 압축본을 llama.cpp 서버로 평가 쪽마다 실행 |
| `compress/quant_vllm.py` | 학습 쪽으로 보정해 vLLM 용 8·4비트(GPTQ·AWQ)로 줄이기 |

## 라이선스와 출처

코드와 문서는 Apache-2.0 입니다. 바탕 모델 Qwen3.5-2B 도 Apache-2.0 입니다. 학습에는 행정안전부(www.mois.go.kr) 보도자료 중 공공누리 제0·1유형 자료, 국회 회의록(record.assembly.go.kr, 공공누리 제1유형), SIL Open Font License 글꼴로 만든 합성 쪽을 씁니다. 원본 문서와 쪽 이미지는 올리지 않습니다.
