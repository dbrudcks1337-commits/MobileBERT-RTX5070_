# MobileBERT를 활용한 RTX 5070 소비자 반응 분석 프로젝트

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=flat&logo=huggingface&logoColor=black)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=flat&logo=nvidia&logoColor=white)

---

## 1. 개요

### 1.1 문제 인식

2025년 NVIDIA가 출시한 RTX 5070은 이전 세대 플래그십인 RTX 4090 수준의 성능을 절반 가격에 제공한다는 마케팅 주장으로 출시 전부터 소비자들의 높은 관심을 받았다. 그러나 실제 출시 이후 소비자 반응은 크게 엇갈렸다. AI 기반 프레임 생성 기술(DLSS 4, Frame Generation)에 대한 "가짜 프레임(Fake Frames)" 논란, AMD RX 9070 XT와의 가격 대비 성능 비교, VRAM 용량 논란 등 다양한 이슈가 온라인에서 활발하게 논의되었다.

그래픽카드는 수십만 원에서 수백만 원에 이르는 고가의 소비재로, 소비자들의 구매 결정에 온라인 여론이 큰 영향을 미친다. 특히 유튜브 리뷰 영상의 댓글은 실제 구매자 및 잠재 소비자들의 솔직한 의견이 담겨 있어 제품에 대한 실질적인 여론을 파악하는 데 유용한 데이터 소스이다.

### 1.2 프로젝트 목표

본 프로젝트에서는 RTX 5070 관련 유튜브 영상의 댓글 데이터를 직접 수집하고 **MobileBERT를 파인튜닝**하여 소비자 반응을 긍정/중립/부정으로 분류함으로써, NVIDIA의 마케팅 주장과 실제 소비자 경험 사이에 괴리가 있는지 데이터 기반으로 확인하고자 한다.

### 1.3 실행 환경

| 항목 | 내용 |
|------|------|
| OS | Windows 11 |
| GPU | NVIDIA RTX 5080 (CUDA) |
| Python | 3.10 |
| 주요 라이브러리 | torch, transformers, pandas, nltk, matplotlib, deep-translator |

---

## 2. 데이터 수집 (youtube.py)

### 2.1 크롤링 절차

| 단계 | 내용 |
|------|------|
| 1 | youtube-comment-downloader 라이브러리를 활용하여 유튜브 댓글 수집 |
| 2 | RTX 5070 관련 리뷰 및 비교 영상 21개를 수집 대상으로 선정 |
| 3 | 각 영상의 댓글을 최신순(SORT_BY_RECENT)으로 수집 |
| 4 | 댓글 텍스트(comment), 좋아요 수(likes), 날짜(date)를 rtx5070.csv로 저장 |

### 2.2 수집 대상 영상

RTX 5070 관련 리뷰 및 비교 영상을 보유한 주요 테크 유튜브 채널을 선정하였다. 선정 기준은 구독자 수 기반의 채널 공신력과 RTX 5070에 대한 직접적인 리뷰 또는 비교 콘텐츠 여부이다. 총 21개 영상을 대상으로 하였다.

| # | 채널 | 채널명 | 구독자수 | 영상 제목 | 업로드 날짜 | 조회수 | 좋아요 | 댓글수 |
|---|------|--------|---------|-----------|------------|--------|--------|--------|
| 1 | <img src="icon_ltt.png" width="40"> | [Linus Tech Tips](https://www.youtube.com/@LinusTechTips) | 1,680만 | This is a 4090 Killer… and I'm a Liar - RTX 5070 Review | 2025.03.04 | 3,127,968 | 83,488 | 5,200 |
| 2 | <img src="icon_gn.png" width="40"> | [Gamers Nexus](https://www.youtube.com/@GamersNexus) | 262만 | NVIDIA is Selling Lies \| RTX 5070 Review & Benchmarks | 2025.03.04 | 919,509 | 43,620 | 5,700 |
| 3 | <img src="icon_hu.png" width="40"> | [Hardware Unboxed](https://www.youtube.com/@HardwareUnboxed) | 116만 | Worst 70 Series Ever, GeForce RTX 5070 Review | 2025.03.04 | 393,476 | 22,062 | 3,600 |
| 4 | <img src="icon_tyc.png" width="40"> | [Tech YES City](https://www.youtube.com/@TechYESCity) | 62.5만 | RTX 5070 Review - It's BAD, but it's still a VALID buy | 2025.03.05 | 38,383 | 1,172 | 532 |
| 5 | <img src="icon_it.png" width="40"> | [Iceberg Tech](https://www.youtube.com/@IcebergTech) | 9.5만 | A drama-free RTX 5070 review \| Asus TUF OC 5070 12GB | 2025.03.05 | 61,664 | 1,731 | 331 |
| 6 | <img src="icon_mq.png" width="40"> | [Michael Quesada](https://www.youtube.com/@MichaelQuesada) | 40.9만 | RTX 5070 MSI Vanguard - 12GB VRAM 리뷰 | 2025.05.15 | 189,846 | 11,229 | 1,500 |
| 7 | <img src="icon_iv.png" width="40"> | [iVadim](https://www.youtube.com/channel/UCJEhJYDr4NAUEtcMRNrZmcw) | 4.77만 | Is the RTX 5070 Really That Bad? 12GB VRAM tested | 2025.04.02 | 245,702 | 3,443 | 1,000 |
| 8 | <img src="icon_pc.png" width="40"> | [PC Support & Gaming Test](https://www.youtube.com/@PCSupportGamingTest) | 11.2만 | RTX 5060 Ti 16GB vs RTX 5070 12GB - 13 Games | 2025.11.07 | 182,289 | 1,170 | 305 |
| 9 | <img src="icon_tb.png" width="40"> | [Toasty Bros](https://www.youtube.com/@ToastyBros) | 92만 | RTX 5060 TI 16GB vs RTX 5070 - Is Less VRAM Better? | 2025.07.09 | 257,596 | 4,345 | 790 |
| 10 | <img src="icon_zw.png" width="40"> | [zWORMz Gaming](https://www.youtube.com/channel/UCYcVUqtQ0Bjl_h9qyWu969Q) | 63.2만 | RTX 5070 12GB - Gameplay Review at 1440p! | 2025.03.04 | 343,773 | 7,136 | 1,000 |
| 11 | <img src="icon_hu.png" width="40"> | [Hardware Unboxed](https://www.youtube.com/@HardwareUnboxed) | 116만 | RTX 5060 Ti 16GB vs. RTX 5070 12GB, Which Is Better? | 2025.04.28 | 247,996 | 6,534 | 1,300 |
| 12 | <img src="icon_do.png" width="40"> | [Daniel Owen](https://www.youtube.com/@DanielOwen) | 28.9만 | RTX 5060 Ti 16GB vs RTX 5070 - More power but less VRAM | 2025.05.04 | 223,494 | 3,372 | 868 |
| 13 | <img src="icon_cb.png" width="40"> | [Cheap Bastard](https://www.youtube.com/@CheapBastard) | 2.91만 | Should you buy RTX 5070? | 2025.10.18 | 121,246 | 2,060 | 506 |
| 14 | <img src="icon_tg.png" width="40"> | [Testing Games](https://www.youtube.com/@TestingGames) | 53.9만 | GeForce RTX 5070 12GB - Test in 15 Games | 2025.03.15 | 304,374 | 3,825 | 475 |
| 15 | <img src="icon_iv.png" width="40"> | [iVadim](https://www.youtube.com/channel/UCJEhJYDr4NAUEtcMRNrZmcw) | 4.77만 | 4K Gaming on the RTX 5070: Surprisingly Good? | 2025.04.04 | 66,446 | 1,115 | 286 |
| 16 | <img src="icon_tg.png" width="40"> | [Testing Games](https://www.youtube.com/@TestingGames) | 53.9만 | RTX 5070 vs RTX 4070 - Test in 10 Games | 2025.03.08 | 413,273 | 3,398 | 442 |
| 17 | <img src="icon_tg.png" width="40"> | [Testing Games](https://www.youtube.com/@TestingGames) | 53.9만 | RTX 5070 vs RTX 3080 - Test in 10 Games | 2025.04.07 | 263,106 | 1,954 | 415 |
| 18 | <img src="icon_bfg.png" width="40"> | [BENCHMARKS FOR GAMERS](https://www.youtube.com/@BenchmarksForGamers) | 7.9만 | RTX 5070 vs RTX 4070 SUPER - Test in 12 Games | 2025.03.10 | 98,741 | 682 | 217 |
| 19 | <img src="icon_df.png" width="40"> | [Digital Foundry](https://www.youtube.com/@DigitalFoundry) | 152만 | Nvidia RTX 2070 - RTX 5070 Evolution: 1440p Gaming | 2026.01.29 | 75,797 | 2,691 | 789 |
| 20 | <img src="icon_tg.png" width="40"> | [Testing Games](https://www.youtube.com/@TestingGames) | 53.9만 | RX 9070 vs RTX 5070 - Test in 11 Games | 2025.03.17 | 176,302 | 2,737 | 910 |
| 21 | <img src="icon_tg.png" width="40"> | [Testing Games](https://www.youtube.com/@TestingGames) | 53.9만 | RTX 5070 vs RX 9070 XT - Test in 12 Games \| 4K | 2025.11.14 | 238,299 | 1,958 | 530 |

수집 대상 채널은 Linus Tech Tips(구독자 1,680만), Gamers Nexus(262만), Hardware Unboxed(116만), Digital Foundry(152만) 등 IT/게이밍 분야의 공신력 있는 채널들로 구성되었다. 수집 영상은 RTX 5070 단독 리뷰, 동급 경쟁 GPU(RTX 5060 Ti, AMD RX 9070 XT) 비교, 이전 세대(RTX 4070, RTX 3080) 비교 등 다양한 유형을 포함하여 소비자 반응의 다양성을 확보하였다.

### 2.3 수집 결과

| 항목 | 내용 |
|------|------|
| 총 수집 댓글 수 | 25,787개 |
| 수집 컬럼 | comment, likes, date |
| 저장 파일 | rtx5070.csv (샘플: rtx5070_sample.csv) |

### 2.4 수집 데이터 샘플

| # | 댓글 텍스트 (원문) |
|---|----------------|
| 1 | Proud owner of a 5070 right here. This card definitely serves its purpose. |
| 2 | I'll keep my 4090 over even a 5090 unless you don't mind trading real frames for fake ones |
| 3 | I'm editing fhd & 4k video. I'm crazy disappointed with this card. |
| 4 | so switching from a 1650 to a 5070 is good or nah? |
| 5 | Fake Frames real Flames |

---

## 3. 원본 데이터 탐색적 분석 EDA (eda.py)

수집된 원본 데이터(rtx5070.csv, 25,787개)에 대해 전처리 전 탐색적 분석을 수행하였다.

### 3.1 댓글 길이 분포

![댓글 길이 분포](chart0_eda_length.png)

| 항목 | 값 |
|------|------|
| 총 댓글 수 | 25,787개 |
| 평균 댓글 길이 | 23.8단어 |
| 중앙값 | 15단어 |
| 최대 댓글 길이 | 1,013단어 |
| 5단어 미만 댓글 | 2,739개 (10.6%) |

댓글 길이는 5~20단어 사이에 집중되어 있으며, 일부 매우 긴 댓글(100단어 이상)도 존재한다. 5단어 미만의 짧은 댓글은 감성 분석에 의미 있는 정보를 포함하기 어렵다고 판단하여 전처리 단계에서 제거하였다.

### 3.2 VADER 감성 점수 분포

![VADER 점수 분포](chart0_eda_vader.png)

compound score 0 부근에 데이터가 집중되어 있으며, ±0.05를 기준으로 긍정/중립/부정 3분류를 적용하였다. 점수가 0 근처에 몰린 것은 유튜브 댓글 특성상 중립적인 표현이 많기 때문으로 해석되며, 이는 사람이 직접 검토하는 2단계 라벨링의 필요성을 뒷받침한다.

---

## 4. 데이터 라벨링 (auto_label.py, sampling_for_review.py, translate_comments.py)

수집한 댓글에는 정답 라벨이 없으므로 2단계 라벨링을 수행하였다.

### 4.1 1단계: VADER 자동 라벨링 (3분류)

VADER(Valence Aware Dictionary and sEntiment Reasoner)는 영어 텍스트에 최적화된 규칙 기반 감성 분석 도구로, 소셜 미디어 및 짧은 텍스트에서 높은 성능을 보인다. 긍정/중립/부정 3분류를 적용하였다.

| 조건 | 라벨 |
|------|------|
| VADER compound score ≥ 0.05 | 2 (긍정, Positive) |
| -0.05 < score < 0.05 | 1 (중립, Neutral) |
| VADER compound score ≤ -0.05 | 0 (부정, Negative) |

### 4.2 2단계: 사람이 직접 검토 및 라벨링

VADER 자동 라벨링의 한계를 보완하기 위해 사람이 직접 검토하는 2단계 라벨링을 수행하였다. 전체 25,787개 댓글 중 "5070" 키워드를 포함하고 5~40단어 범위인 댓글 **3,583개**를 후보로 추출하였다(sampling_for_review.py). 이후 구글 번역(translate_comments.py)을 활용하여 3,583개를 한글로 번역한 뒤, 사람이 직접 읽고 판단하여 **2,000건을 최종 라벨링**하였다.

**샘플링 기준 (VADER 점수 기반 초기 정렬 후 사람이 직접 판단):**
- 긍정 500개
- 중립 1,000개
- 부정 500개

**라벨 기준:**
- 0: 부정 (RTX 5070에 대해 명확히 부정적인 의견)
- 1: 중립 (사실 서술, 질문, 감성이 불분명한 의견)
- 2: 긍정 (RTX 5070에 대해 명확히 긍정적인 의견)

### 4.3 라벨링 결과 분석

![사람 라벨링 결과](chart_human_label_summary.png)

| 항목 | 건수 |
|------|------|
| 후보 댓글 수 (5070 키워드 + 5~40단어) | 3,583개 |
| 사람이 직접 검토 및 라벨링한 건수 | 2,000건 |
| 긍정(2) | 500개 (25.0%) |
| 중립(1) | 1,000개 (50.0%) |
| 부정(0) | 500개 (25.0%) |
| VADER와 일치 | 863개 (43.1%) |
| **VADER와 불일치** | **1,138개 (56.9%)** |

VADER 자동 라벨링과 사람이 직접 검토한 결과가 **56.9%** 불일치하였다. 이는 VADER가 GPU 리뷰 댓글의 맥락(예: "fake frames", 기술 사양 논쟁 등 GPU 도메인 특화 표현)을 제대로 반영하지 못하기 때문이다. 따라서 사람이 직접 검토한 2,000건을 최종 학습 데이터로 활용하였다. 라벨링에 사용된 전체 데이터는 `rtx5070_candidates_translated.csv`로 GitHub에 업로드하였다.

---

## 5. 데이터 전처리 및 분석 대상 데이터 구축 (extract_train_data.py)

### 5.1 전처리 과정

수집된 원본 데이터(25,787개)에 대해 다음과 같은 전처리를 수행하였으며, 전처리 완료 후 남은 데이터를 **분석 대상 데이터**로 정의하였다. 분석 대상 데이터는 MobileBERT 모델로 최종 감성 분류를 수행하는 전체 대상이다.

| 단계 | 내용 | 데이터 수 |
|------|------|---------|
| 원본 데이터 | 수집된 전체 댓글 | 25,787개 |
| 빈 댓글 제거 | dropna 처리 | - |
| 문장 길이 제한 | 5단어 미만 댓글 제거 | 23,048개 |
| **분석 대상 데이터** | **전처리 완료 데이터** | **23,048개** |

### 5.2 학습 데이터 구성

학습 데이터는 4단계에서 사람이 직접 라벨링한 2,000건을 그대로 활용하였다. 이를 8:2 비율로 분리하여 학습(1,600개)과 검증(400개)에 활용하였다.

![학습 데이터 라벨 분포](chart2_label.png)

| 구분 | 건수 |
|------|------|
| 분석 대상 데이터 | 23,048개 |
| 학습 데이터 - 긍정(2) | 500개 |
| 학습 데이터 - 중립(1) | 1,000개 |
| 학습 데이터 - 부정(0) | 500개 |
| **총 학습 데이터** | **2,000개** |
| 학습 데이터 (80%) | 1,600개 |
| 검증 데이터 (20%) | 400개 |

---

## 6. MobileBERT 모델 학습 (MobileBERT-FineTune.py)

### 6.1 토큰화

| 구분 | 설명 |
|------|------|
| 토크나이저 | google/mobilebert-uncased |
| 최대 토큰 길이 | 512 |
| 패딩 방식 | max_length |
| 특수 토큰 | [CLS], [SEP] 추가 |

### 6.2 모델 설정

| 항목 | 설정값 |
|------|--------|
| 기반 모델 | google/mobilebert-uncased |
| 분류 클래스 | 3개 (긍정/중립/부정) |
| 배치 크기 | 8 |
| Epoch | 8 |
| 학습률 (lr) | 2e-5 |
| 옵티마이저 | AdamW |
| 스케줄러 | Linear Warmup Scheduler |
| 학습 / 검증 비율 | 8 : 2 |
| 학습 환경 | NVIDIA RTX 5080 (CUDA) |

### 6.3 학습 결과

| Epoch | 학습 오차 (Loss) | 학습 정확도 | 검증 정확도 |
|-------|----------------|------------|------------|
| 1 | 327659.4805 | 60.25% | 56.75% |
| 2 | 0.8541 | 72.50% | 65.00% |
| 3 | 0.7558 | 77.06% | 66.00% |
| 4 | 0.5999 | 78.69% | 60.50% |
| 5 | 0.4849 | 85.38% | 60.50% |
| 6 | 0.5400 | 89.94% | 67.00% |
| **7** | **0.3918** | **92.94%** | **67.75%** |
| 8 | 0.3418 | 93.87% | 67.00% |

![학습 결과 차트](chart4_training.png)

Epoch 7에서 검증 정확도 **67.75%** 로 최고치를 기록하였다. 학습 정확도(92.94%)와 검증 정확도(67.75%)의 차이가 크게 나타나 과적합이 발생하였으며, 이는 사람이 직접 라벨링한 학습 데이터의 양(2,000건)이 3분류 모델 학습에 충분하지 않음에 기인한다.

---

## 7. 소비자 반응 분석 결과 (analyze.py)

학습된 MobileBERT 모델로 분석 대상 데이터 23,048개에 대해 감성 분류(Inference)를 수행한 결과는 다음과 같다.

### 7.1 전체 감성 분포

![감성 분석 결과](chart1_sentiment.png)

| 구분 | 댓글 수 | 비율 |
|------|---------|------|
| 긍정 (Positive) | 5,870개 | 22.8% |
| 중립 (Neutral) | 15,728개 | 61.0% |
| 부정 (Negative) | 4,189개 | 16.2% |
| **합계** | **25,787개** | **100%** |

> 분석 결과 CSV는 전체 수집 댓글 25,787개 기준으로 저장되었으며, 전처리(5단어 미만 제거) 전 원본 데이터에 라벨을 부여한 결과이다.

### 7.2 감성별 댓글 길이 분포

![댓글 길이 분포](chart3_length.png)

긍정, 중립, 부정 모두 5~20단어 사이의 짧은 댓글이 가장 많다. 중립 댓글이 가장 많은 비중을 차지하는 것은 유튜브 댓글 특성상 사실 서술, 질문, 기술 토론 등 명확한 감성이 드러나지 않는 댓글이 많기 때문이다.

### 7.3 결과 해석

전체 댓글 중 **부정(16.2%) < 긍정(22.8%) < 중립(61.0%)** 순으로 나타났다. 긍정이 부정보다 소폭 높으나, 절반 이상이 중립으로 분류되었다.

**주요 부정 반응:**
- **"Fake Frames"** — AI 기반 프레임 생성에 대한 불신
- **AMD RX 9070 XT 비교** — 가격 대비 성능 논란
- **VRAM 12GB 논란** — 스펙 대비 가격 불만

**주요 긍정 반응:**
- MSRP 수준 구매 시 높은 만족도
- DLSS 4 기술 활용한 실사용 성능 긍정적 평가
- NVIDIA 생태계(드라이버 안정성) 선호

---

## 8. 결론

RTX 5070 관련 유튜브 댓글 25,787개를 수집하고, 3,583개 후보 중 사람이 직접 2,000건을 검토하여 구축한 학습 데이터로 MobileBERT를 파인튜닝(검증 정확도 67.75%)한 결과, 긍정(22.8%)이 부정(16.2%)보다 소폭 높게 나타났으며 중립(61.0%)이 가장 많았다.

서론에서 제기한 "NVIDIA의 마케팅 주장과 실제 소비자 경험 사이의 괴리"에 대해, 분석 결과 부정 여론이 완전히 우세하지는 않으나 Fake Frames 논란, VRAM 논란, AMD와의 성능 비교 등으로 인해 소비자들의 평가가 엇갈리는 것을 확인할 수 있었다.

또한 VADER 자동 라벨링과 사람이 직접 검토한 결과가 56.9% 불일치한 것으로 나타나, GPU 도메인 특화 감성 분석에서 일반 목적 도구의 한계를 확인하였다.

---

## 9. 한계점 및 개선 방향

- **데이터 수집 확대:** 25,787건 수집으로 다양한 소비자 의견을 포함하였으나, 수집 채널이 주로 영어권에 집중되어 있어 비영어권 소비자 의견이 반영되지 않았다.
- **학습 데이터 부족:** 사람이 직접 라벨링한 2,000건은 3분류 모델 학습에 충분하지 않아 과적합이 발생하였다. 학습 데이터를 5,000건 이상으로 확대하면 성능 개선이 가능하다.
- **라벨링 품질 향상:** VADER와 56.9% 불일치가 발생하였으며, GPT/Claude 기반 자동 라벨링을 활용하면 더 정확한 라벨링이 가능하다.
- **Topic Modelling 추가:** LDA 등 토픽 모델링을 통해 부정 댓글의 주요 이슈를 구체적으로 파악할 수 있다.