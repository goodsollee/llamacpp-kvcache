# Length Prediction Training

LLM 응답 길이 예측을 위한 LoRA fine-tuning 코드

## 폴더 구조

```
length_prediction/
├── README.md                    # 이 파일
├── alpaca_data.json            # Stanford Alpaca 데이터셋 (52K samples)
├── analyze_alpaca.py           # 데이터셋 분석 스크립트
├── data/                       # 생성된 학습 데이터
│   ├── train.jsonl
│   └── val.jsonl
├── scripts/                    # 실행 스크립트
│   ├── generate_training_data.py
│   ├── train_lora.py
│   └── evaluate.py
└── checkpoints/                # 학습된 모델
    └── ...
```

## Alpaca 데이터셋 분석 결과

### 길이 분포 (Estimated Tokens)

| 구간 | 샘플 수 | 비율 |
|------|---------|------|
| 0-20 tokens | 19,289 | 37.1% |
| 20-50 tokens | 9,438 | 18.1% |
| 50-100 tokens | 12,823 | 24.7% |
| 100-200 tokens | 9,197 | 17.7% |
| 200-300 tokens | 959 | 1.8% |
| 300-500 tokens | 271 | 0.5% |
| 500+ tokens | 25 | 0.0% |

### 특징
- **짧은 응답이 많음**: 55% 이상이 50 토큰 미만
- **중간 길이 (50-200)**: 약 42%
- **긴 응답 (200+)**: 약 2.3%만

### 고려사항
- 긴 응답 샘플이 부족 → WCEP 등으로 보완 필요
- 짧은 응답 oversampling 주의

## 사용법

```bash
# 1. 데이터 분석
python analyze_alpaca.py

# 2. Qwen으로 응답 생성 (TODO)
python scripts/generate_training_data.py

# 3. LoRA 학습 (TODO)
python scripts/train_lora.py

# 4. 평가 (TODO)
python scripts/evaluate.py
```
