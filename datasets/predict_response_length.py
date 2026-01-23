from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import time
import pandas as pd
import os
import re
import glob
import argparse

# --- 인자 파싱 ---
parser = argparse.ArgumentParser(description='WCEP 요약 생성 및 예측 길이 테스트')
parser.add_argument('--quantization', type=str, choices=['8bit', '16bit', 'bf16'], default='bf16',
                    help='모델 양자화 방식 (8bit, 16bit, bf16). 기본값: bf16')
parser.add_argument('--model', type=str, choices=['llama', 'qwen', 'qwen32b', 'qwen72b'], default='qwen',
                    help='사용할 모델 (llama, qwen). 기본값: qwen')
args = parser.parse_args()

# --- 설정 ---
# 모델 선택
MODEL_MAP = {
    'llama': 'meta-llama/Llama-3.1-8B-Instruct',
    'qwen': 'Qwen/Qwen2.5-7B-Instruct',
    'qwen32b': 'Qwen/Qwen2.5-32B-Instruct',
    'qwen72b': 'Qwen/Qwen2.5-72B-Instruct'
}
MODEL_NAME = MODEL_MAP[args.model]
QUANTIZATION = args.quantization

# GPU 사용 가능 여부 확인
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"사용 장치: {device}")
print(f"모델: {args.model} ({MODEL_NAME})")
print(f"양자화 방식: {QUANTIZATION}")

# --- 1. 모델 및 토크나이저 로드 ---
print(f"모델 로드 중: {MODEL_NAME}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    # 양자화 방식에 따라 모델 로드
    if QUANTIZATION == '8bit':
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            load_in_8bit=True,
            device_map="auto"
        )
    elif QUANTIZATION == '16bit':
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16,
            device_map=device
        )
    else:  # bf16
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            device_map=device
        )
    
    model.eval()
    print(f"모델 로드 완료 ({QUANTIZATION}).")

except Exception as e:
    print(f"\n모델 로드 중 오류 발생: {e}")
    print("Meta-Llama 모델은 접근 권한이 필요합니다. Hugging Face에 로그인했는지 확인해 주세요.")
    exit()

# --- 2. 모든 cluster 디렉토리 찾기 ---
cluster_dirs = sorted(glob.glob("wcep/val/cluster_*"))[0:10]
print(f"\n총 {len(cluster_dirs)}개의 cluster 발견")

results = []

# --- 4. 프롬프트 생성 및 코드 생성 함수 ---
def generate_llama_response(query, context, max_tokens=512):
    messages = [
        {"role": "system", "content": "You are a helpful assistant that generates summaries for documents."},
        {"role": "user", "content": f"Based on the following document:\n\n{context}\n\nRequest: {query}\n\nBefore generating the summary, first output a single number indicating the predicted length of your summary response (number of tokens), then provide the actual summary."}
    ]
    
    # 템플릿 적용 (Llama-3.1 포맷)
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(input_text, return_tensors="pt").to(device)

    start_time = time.time()
    
    # 모델 생성
    with torch.no_grad():
        output = model.generate(
            **input_ids,
            max_new_tokens=max_tokens,
            eos_token_id=tokenizer.eos_token_id, 
            do_sample=False,
            temperature=0.01,
        )
    
    end_time = time.time()
    
    # 입력 프롬프트를 제외한 생성된 텍스트만 디코딩
    generated_text = tokenizer.decode(output[0, input_ids.input_ids.shape[1]:], skip_special_tokens=True)
    
    # 예측된 길이와 실제 답변 분리
    predicted_length = None
    actual_answer = generated_text.strip()
    
    # 예측 길이 추출 (다양한 형식 지원)
    lines = generated_text.strip().split('\n')
    
    for i, line in enumerate(lines):
        # 첫 줄이 순수 숫자인 경우
        if i == 0 and line.strip().isdigit():
            predicted_length = int(line.strip())
            actual_answer = '\n'.join(lines[1:]).strip()
            break
        # 다양한 형식 찾기: "Predicted length: 29", "**Predicted Code Length: 73**", "predicted tokens: 29" 등
        match = re.search(r'\*?\*?predicted?\s*(?:length|tokens?|code\s*length)?\s*(?:of\s*(?:the\s*)?(?:answer|code|response))?\s*:?\s*(\d+)\*?\*?', line, re.IGNORECASE)
        if match:
            predicted_length = int(match.group(1))
            # 해당 라인 이후의 내용을 실제 답변으로 사용
            actual_answer = '\n'.join(lines[i+1:]).strip()
            break
    
    # 실제 답변의 토큰 길이 계산
    actual_tokens = tokenizer.encode(actual_answer, add_special_tokens=False)
    actual_length = len(actual_tokens)
    
    return actual_answer, end_time - start_time, predicted_length, actual_length

# --- 5. 모든 cluster에 대해 테스트 실행 ---
print("\n--- LLM 요약 생성 테스트 시작 (Qwen2.5-7B-Instruct) ---")

query = "generate a summary for this document"

for cluster_idx, cluster_dir in enumerate(cluster_dirs):
    print(f"\n{'='*60}")
    print(f"[{cluster_idx + 1}/{len(cluster_dirs)}] Processing: {cluster_dir}")
    print(f"{'='*60}")
    
    # Context 로드 (article_*.txt 파일들을 읽어서 concat)
    article_files = sorted(glob.glob(os.path.join(cluster_dir, "article_*.txt")))
    
    if not article_files:
        print(f"⚠️  No article files found in {cluster_dir}, skipping...")
        continue
    
    print(f"📄 {len(article_files)}개의 article 파일을 읽는 중...")
    context_parts = []
    for article_file in article_files:
        with open(article_file, 'r', encoding='utf-8') as f:
            context_parts.append(f.read())
    
    context = "\n\n".join(context_parts)
    print(f"📊 Context 총 길이: {len(context)} 문자")
    
    # Ground Truth 로드 (summary.txt)
    summary_file = os.path.join(cluster_dir, "summary.txt")
    if not os.path.exists(summary_file):
        print(f"⚠️  No summary.txt found in {cluster_dir}, skipping...")
        continue
        
    with open(summary_file, 'r', encoding='utf-8') as f:
        ground_truth = f.read().strip()
    
    gt_tokens = tokenizer.encode(ground_truth, add_special_tokens=False)
    gt_length = len(gt_tokens)
    print(f"✅ Ground Truth 길이: {gt_length} 토큰")
    
    # 요약 생성
    try:
        answer, duration, predicted_length, actual_length = generate_llama_response(query, context)
        
        print(f"\n⏱️  처리 시간: {duration:.2f}초")
        print(f"🔢 예측 길이: {predicted_length if predicted_length is not None else 'N/A'} 토큰")
        print(f"🔢 실제 길이: {actual_length} 토큰")
        print(f"🔢 GT 길이: {gt_length} 토큰")
        
        diff = None
        error_rate = None
        if predicted_length is not None and predicted_length > 0:
            diff = actual_length - predicted_length
            error_rate = abs(diff) / predicted_length * 100
            print(f"📊 예측 vs 실제 차이: {diff:+d} 토큰 ({error_rate:.1f}% 오차)")
        
        results.append({
            "Cluster": os.path.basename(cluster_dir),
            "Num Articles": len(article_files),
            "Context Chars": len(context),
            "Predicted Len": predicted_length if predicted_length is not None else None,
            "Actual Len": actual_length,
            "GT Len": gt_length,
            "Diff": diff,
            "Error Rate (%)": round(error_rate, 2) if error_rate is not None else None,
            "Time (s)": round(duration, 2)
        })
        
    except Exception as e:
        print(f"❌ Error processing {cluster_dir}: {e}")
        continue

# --- 6. 결과 정리 및 집계 ---
df = pd.DataFrame(results)

# CSV 파일로 저장 (모델명과 양자화 방식을 suffix로 추가)
csv_filename = f"wcep_prediction_results_{args.model}_{QUANTIZATION}.csv"
df.to_csv(csv_filename, index=False, encoding='utf-8')
print(f"\n✅ 결과가 '{csv_filename}'에 저장되었습니다.")

print("\n" + "="*80)
print("📊 테스트 결과 요약")
print("="*80)
print(df.to_string(index=False))

# Aggregate 예측 에러율 계산
valid_errors = df[df["Error Rate (%)"].notna()]["Error Rate (%)"]
if len(valid_errors) > 0:
    mean_error = valid_errors.mean()
    median_error = valid_errors.median()
    std_error = valid_errors.std()
    
    print("\n" + "="*80)
    print("📈 Aggregate 예측 에러율 통계")
    print("="*80)
    print(f"평균 에러율: {mean_error:.2f}%")
    print(f"중앙값 에러율: {median_error:.2f}%")
    print(f"표준편차: {std_error:.2f}%")
    print(f"최소 에러율: {valid_errors.min():.2f}%")
    print(f"최대 에러율: {valid_errors.max():.2f}%")
    print(f"성공 샘플 수: {len(valid_errors)}/{len(df)}")
else:
    print("\n⚠️  예측 길이를 추출한 샘플이 없습니다.")
