# hanparse-vl-2b — 한국어 문서 인식 모델을 2B 크기로

> **English summary** — This repo tracks the 2B version of [hanparse-vl](https://github.com/LeeGyeongPil/hanparse-vl), a Korean document page-image-to-text model. The question: trained with exactly the same data and schedule, how close does Qwen3.5-2B get to the 4B model, and how small can it be compressed (never below 4 bits) before accuracy drops? Plans, pass/fail rules and results are logged as the work goes on, failures included. See [README.en.md](README.en.md).

[hanparse-vl](https://github.com/LeeGyeongPil/hanparse-vl)은 한국어 문서 쪽 이미지를 구조화 텍스트(Markdown + HTML 표)로 옮기는 4B 모델 연구입니다. 이 레포는 같은 일을 **2B 모델**로 할 수 있는지 확인합니다.

1. 똑같은 데이터·똑같은 순서로 학습하면 2B 가 4B 점수에 얼마나 가까워지는가
2. 모자란 만큼을 다른 학습 방법으로 메울 수 있는가
3. 4비트까지 압축해도 점수가 지켜지는가(4비트보다 더 줄이지는 않습니다)

> **상태:** 학습은 E-010 까지, 압축은 4비트(1.96GB)까지 마쳤고 공개할 파일도 준비했습니다. 지금은 같은 방법으로 0.8B 를 시험하고 있습니다. 2B 의 지표는 대부분 4B 와 0.02 안이지만, 공개 벤치마크 종합은 4B 보다 0.02 안팎 낮아 **4B 에 준한다고 확정하지 못했습니다.** 계획과 판정 기준은 [research/LOG.md](research/LOG.md), 결과는 [research/experiments.md](research/experiments.md), 압축에 쓰는 기법은 [research/compression.md](research/compression.md)에 있습니다.

## 지금까지의 결과

<!-- RESULTS:START -->
지금의 기준은 E-010 입니다. 4B 와 똑같은 데이터·순서의 다섯 단계(E-001~E-005) 뒤에 LoRA 를 rank 64 로 키워 약한 분야를 한 바퀴 더 학습했고(E-007), 이어서 학습에 쓴 적 없는 1,081쪽에 4B 가 만든 답을 섞어 학습했습니다(E-010, 증류). 공개 벤치마크 877쪽 종합은 0.852 로 4B(0.868)와 0.016 차이라, 미리 정한 기준(지표마다 0.02 안)을 한 번은 채웠습니다. 그러나 공개용으로 정리한 거의 같은 가중치를 같은 쪽으로 다시 재니 0.844 로 차이가 0.024 였습니다. 그래서 **나머지 여덟 지표는 4B 와 0.02 안, 벤치마크 종합은 0.02 안팎 낮음**이 지금 말할 수 있는 전부이고, 4B 에 준한다고 확정하지 않습니다. E-007(0.838)보다 나아진 폭도 0.006~0.013 으로, 작은 쪽은 오차 범위입니다. 일반 표와 수능 문제지는 4B 보다 눈에 띄게 약합니다.

![목표 지표 9개에서 원본 2B, 2B E-010, 4B 의 점수](docs/images/goal.ko.png)

| 지표 | 쪽수 | 원본 2B(E-000) | 2B(E-010) | 4B(E-027) | 목표 |
|---|---|---|---|---|---|
| 보도자료 글자(1−CER) / 표 TEDS / 읽기 순서 | 272 | 0.533 / 0.525 / 1.000 | 0.978 / 0.949 / 1.000 | 0.989 / 0.9496 / 1.000 | 0.95 |
| 2단 회의록 글자 / 읽기 순서 | 39 | 0.533 / 0.832 | 0.982 / 0.993 | 0.989 / 0.995 | 0.95 |
| 합성 손글씨 글자 | 60 | 0.440 | 0.989 | 0.992 | 0.95 |
| 차트 수치 / 설명 사실 | 116 | 0.573 / 0.750 | 0.969 / 0.972 | 0.966 / 0.970 | 0.95 |
| KoOCR-Bench v2 종합, 표본(AI Hub 출처 쪽 제외) | 238 | 0.693 | 0.863 | 0.879 | 0.90 |
| KoOCR-Bench v2 종합, 공개 쪽 전체(AI Hub 출처 쪽 제외) | 877 | – | 0.852(다시 잰 값 0.844) | 0.868 | 0.90 |
<!-- RESULTS:END -->

## 압축 결과

E-007 을 4비트까지 줄여 같은 쪽으로 쟀습니다. 목표 지표가 하나도 0.01 넘게 떨어지지 않은 형식 중 가장 작은 것은 **GGUF Q4_K_M(중요도 행렬), 1.96GB** 입니다.

| 형식 | 비트 | 크기(GB, 이미지 인코더 포함) | 보도자료 글자 / 표 | 차트 수치 / 설명 | KoOCR 종합 |
|---|---|---|---|---|---|
| bf16 | 16 | 4.45 | 0.974 / 0.946 | 0.969 / 0.970 | 0.846 |
| GGUF Q8_0 | 8 | 2.68 | 0.972 / 0.944 | 0.970 / 0.963 | 0.841 |
| GGUF Q6_K | 6 | 2.23 | 0.972 / 0.947 | 0.971 / 0.970 | 0.845 |
| GGUF Q5_K_M | 5 | 2.09 | 0.970 / 0.953 | 0.970 / 0.963 | 0.845 |
| **GGUF Q4_K_M** | 4 | **1.96** | 0.976 / 0.949 | 0.970 / 0.967 | 0.837 |

같은 모델도 계산 방식에 따라 0.01 안팎으로 흔들리므로 이 형식들 사이의 작은 차이는 우열이 아닙니다. bf16 은 vLLM, GGUF 는 llama.cpp 로 쟀고, 크기는 모두 GGUF 파일 기준입니다. 형식은 당시 기준 모델인 E-007 로 골랐습니다. 4비트 GPTQ 를 비롯한 나머지 형식과 방법은 [research/compression.md](research/compression.md)에 있습니다.

E-010 도 같은 형식으로 줄여 확인했습니다. 공개 벤치마크 877쪽 종합은 0.852 → 0.846, 회의록 402쪽 글자는 0.978 → 0.972 로 잃은 폭이 0.01 안입니다. 4비트판과 4B 의 벤치마크 차이는 0.022 입니다.

<!-- 08B:START -->
## 0.8B 시험(진행 중)

Qwen3.5-0.8B 를 2B·4B 와 똑같은 데이터·순서의 다섯 단계로 학습한 뒤, 어댑터를 키워(rank 64) 한 바퀴 더 학습했습니다. **4B 에 준하지 않습니다.** 보도자료·회의록·손글씨는 4B 보다 0.01~0.03, 차트는 0.06, 공개 벤치마크는 0.11 낮습니다. 학습은 여기서 끝내고 4비트까지 압축하고 있습니다. 까닭은 [research/LOG.md](research/LOG.md)의 D-010·D-011 에 있습니다.

| 지표 | 원본 0.8B | 0.8B E-006 | 2B 같은 단계 | 4B(E-027) |
|---|---|---|---|---|
| 보도자료 글자 / 표 | 0.511 / 0.495 | 0.965 / 0.938 | 0.976 / 0.955 | 0.989 / 0.950 |
| 회의록 글자 / 읽기 순서 | 0.408 / 0.871 | 0.960 / 0.994 | 0.980 / 0.998 | 0.989 / 0.995 |
| 합성 손글씨 글자 | 0.741 | 0.974 | 0.991 | 0.992 |
| 차트 수치 / 설명 사실 | 0.427 / 0.538 | 0.906 / 0.911 | 0.966 / 0.970 | 0.966 / 0.970 |
| KoOCR-Bench v2 종합(238쪽, AI Hub 제외) | 0.644 | 0.773 | 0.859 | 0.879 |
<!-- 08B:END -->

## 학습 방법

학습·평가 코드는 [hanparse-vl](https://github.com/LeeGyeongPil/hanparse-vl)의 것을 그대로 쓰고, 바탕 모델만 [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)로 바꿉니다. NVIDIA RTX 5060 8GB GPU 한 장(WSL2)에서 4비트 QLoRA 로 학습합니다(E-001~E-005 는 rank 16, E-007 부터 rank 64). 단계마다 쓰는 데이터와 학습률은 [research/LOG.md](research/LOG.md)의 D-001 에 있습니다.

## 구성

| 경로 | 내용 |
|---|---|
| `research/LOG.md` | 결정과 판정 기준(실행 전에 적음), 판정 |
| `research/experiments.md` | 실험마다 설정과 결과 |
| `research/compression.md` | 압축 형식·기법 정리와 압축본 비교 |
| `research/plot_goal.py` | 목표 지표 그림(원본 2B · 새 2B · 4B) |
| `distill/pages.py` | 학습에 쓰지 않은 쪽 고르기(증류용) |
| `distill/build.py` | 4B 가 만든 답을 거르고 정답 자료와 섞기 |
| `compress/build_gguf.sh` | 합친 모델을 GGUF 8·6·5·4비트로 줄이기 |
| `compress/gguf_run.py` | GGUF 압축본을 llama.cpp 서버로 평가 쪽마다 실행 |
| `compress/combine_lora.py` | 차례로 이어 학습한 어댑터를 공개 원본에 바로 붙는 하나로 잇기 |
| `compress/quant_vllm.py` | 학습 쪽으로 보정해 vLLM 용 8·4비트(GPTQ·AWQ)로 줄이기 |

## 라이선스와 출처

코드와 문서는 Apache-2.0 입니다. 바탕 모델 Qwen3.5-2B 도 Apache-2.0 입니다. 학습에는 행정안전부(www.mois.go.kr) 보도자료 중 공공누리 제0·1유형 자료, 국회 회의록(record.assembly.go.kr, 공공누리 제1유형), SIL Open Font License 글꼴로 만든 합성 쪽을 씁니다. E-010 은 같은 원천의 쪽에 직접 학습한 4B 모델(E-027)이 만든 답도 씁니다. 원본 문서와 쪽 이미지는 올리지 않습니다.
