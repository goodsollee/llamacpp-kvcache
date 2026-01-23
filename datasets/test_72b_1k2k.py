import requests
import json
import glob
import re
from transformers import AutoTokenizer

API_URL = "http://localhost:8080/v1/chat/completions"
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

# 1k-2k 토큰 context sets 로드
set_files = sorted(glob.glob("wcep_experiment/sets/set_*.json"))[:5]  # 첫 5개 set
print(f"총 {len(set_files)}개 set 테스트")

results = []
for set_file in set_files:
    with open(set_file) as f:
        data = json.load(f)
    
    set_name = data["set_name"]
    print(f"\n{'='*60}\n{set_name}\n{'='*60}")
    
    for ctx in data["contexts"]:
        context = ctx["context"]
        ctx_tokens = ctx["context_tokens"]
        
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"Based on the following document:\n\n{context}\n\nGenerate a summary.\n\nBefore generating, first output a single number (predicted token count), then the summary."}
        ]
        
        resp = requests.post(API_URL, json={
            "messages": messages,
            "max_tokens": 300,
            "temperature": 0.01
        }, timeout=300)
        
        result = resp.json()
        text = result['choices'][0]['message']['content']
        api_tokens = result['usage']['completion_tokens']
        
        # 예측값 추출
        lines = text.strip().split('\n')
        pred = None
        for line in lines[:2]:
            match = re.search(r'^(\d+)', line.strip())
            if match:
                pred = int(match.group(1))
                break
        
        actual = api_tokens - 1 if pred else api_tokens  # 예측 숫자 제외
        error = abs(pred - actual) / actual * 100 if pred and actual > 0 else None
        
        print(f"  Context: {ctx_tokens} tokens | Pred: {pred} | Actual: {actual} | Error: {error:.1f}%" if error else f"  Context: {ctx_tokens} tokens | Pred: {pred} | Actual: {actual}")
        
        if error:
            results.append({"set": set_name, "ctx_tokens": ctx_tokens, "pred": pred, "actual": actual, "error": error})

# 결과 요약
print(f"\n{'='*60}")
print(f"📊 72B 모델 결과 (1k-2k 토큰 contexts)")
print(f"{'='*60}")
errors = [r["error"] for r in results]
print(f"테스트 수: {len(results)}")
print(f"평균 에러: {sum(errors)/len(errors):.2f}%")
print(f"최소/최대: {min(errors):.1f}% / {max(errors):.1f}%")
