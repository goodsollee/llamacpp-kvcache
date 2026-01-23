import requests
import time
import pandas as pd
import os
import re
import glob
import argparse
from transformers import AutoTokenizer

# --- 인자 파싱 ---
parser = argparse.ArgumentParser(description='WCEP 요약 생성 및 예측 길이 테스트 (llama.cpp 서버)')
parser.add_argument('--port', type=int, default=8080, help='llama.cpp 서버 포트')
parser.add_argument('--max_tokens', type=int, default=500, help='최대 생성 토큰 수')
args = parser.parse_args()

API_URL = f"http://localhost:{args.port}/v1/chat/completions"

# 토크나이저만 로드 (토큰 카운팅용)
print("토크나이저 로드 중...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
print(f"llama.cpp 서버: {API_URL}")

# 서버 상태 확인
try:
    resp = requests.get(f"http://localhost:{args.port}/health", timeout=5)
    if resp.json().get("status") != "ok":
        print("❌ 서버가 응답하지 않습니다")
        exit(1)
    print("✅ 서버 연결 성공")
except:
    print("❌ 서버에 연결할 수 없습니다")
    exit(1)

# --- cluster 디렉토리 찾기 ---
cluster_dirs = sorted(glob.glob("wcep/val/cluster_*"))[0:10]
print(f"\n총 {len(cluster_dirs)}개의 cluster 발견")

results = []

def generate_response(query, context, max_tokens=500):
    messages = [
        {"role": "system", "content": "You are a helpful assistant that generates summaries for documents."},
        {"role": "user", "content": f"Based on the following document:\n\n{context}\n\nRequest: {query}\n\nBefore generating the summary, first output a single number indicating the predicted length of your summary response (number of tokens), then provide the actual summary."}
    ]
    
    start_time = time.time()
    
    resp = requests.post(API_URL, json={
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.01
    }, timeout=600)
    
    end_time = time.time()
    
    result = resp.json()
    generated_text = result['choices'][0]['message']['content']
    actual_tokens_api = result['usage']['completion_tokens']
    
    # 예측된 길이 추출
    predicted_length = None
    actual_answer = generated_text.strip()
    
    lines = generated_text.strip().split('\n')
    for i, line in enumerate(lines):
        if i == 0 and line.strip().isdigit():
            predicted_length = int(line.strip())
            actual_answer = '\n'.join(lines[1:]).strip()
            break
        match = re.search(r'(\d+)', line)
        if match and i == 0:
            predicted_length = int(match.group(1))
            actual_answer = '\n'.join(lines[1:]).strip()
            break
    
    # 토크나이저로 실제 길이 계산
    actual_tokens = len(tokenizer.encode(actual_answer, add_special_tokens=False))
    
    return actual_answer, end_time - start_time, predicted_length, actual_tokens, actual_tokens_api

# --- 테스트 실행 ---
print("\n--- LLM 요약 생성 테스트 시작 (llama.cpp 72B) ---")

query = "generate a summary for this document"

for cluster_idx, cluster_dir in enumerate(cluster_dirs):
    print(f"\n{'='*60}")
    print(f"[{cluster_idx + 1}/{len(cluster_dirs)}] Processing: {cluster_dir}")
    print(f"{'='*60}")
    
    article_files = sorted(glob.glob(os.path.join(cluster_dir, "article_*.txt")))
    
    if not article_files:
        print(f"⚠️  No article files found, skipping...")
        continue
    
    context_parts = []
    for article_file in article_files:
        with open(article_file, 'r', encoding='utf-8') as f:
            context_parts.append(f.read())
    
    context = "\n\n".join(context_parts)
    print(f"📊 Context: {len(context)} chars, {len(article_files)} articles")
    
    summary_file = os.path.join(cluster_dir, "summary.txt")
    if not os.path.exists(summary_file):
        continue
        
    with open(summary_file, 'r', encoding='utf-8') as f:
        ground_truth = f.read().strip()
    
    gt_length = len(tokenizer.encode(ground_truth, add_special_tokens=False))
    
    try:
        answer, duration, predicted_length, actual_length, api_tokens = generate_response(query, context, args.max_tokens)
        
        print(f"⏱️  Time: {duration:.2f}s | Pred: {predicted_length} | Actual: {actual_length} (API: {api_tokens}) | GT: {gt_length}")
        
        error_rate = None
        if predicted_length and actual_length > 0:
            error_rate = abs(predicted_length - actual_length) / actual_length * 100
            print(f"📊 Error: {error_rate:.1f}%")
        
        results.append({
            "Cluster": os.path.basename(cluster_dir),
            "Predicted": predicted_length,
            "Actual": actual_length,
            "API Tokens": api_tokens,
            "GT": gt_length,
            "Error (%)": round(error_rate, 2) if error_rate else None,
            "Time (s)": round(duration, 2)
        })
        
    except Exception as e:
        print(f"❌ Error: {e}")
        continue

# 결과 저장
df = pd.DataFrame(results)
df.to_csv("wcep_prediction_results_72b_llamacpp.csv", index=False)

print("\n" + "="*80)
print("📊 결과 요약")
print("="*80)
print(df.to_string(index=False))

valid_errors = df[df["Error (%)"].notna()]["Error (%)"]
if len(valid_errors) > 0:
    print(f"\n평균 에러율: {valid_errors.mean():.2f}%")
    print(f"중앙값 에러율: {valid_errors.median():.2f}%")
