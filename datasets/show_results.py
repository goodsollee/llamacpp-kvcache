import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np
import argparse

# # 예측 실행
# python3 predict_response_length.py --model qwen --quantization bf16
# python3 predict_response_length.py --model llama --quantization 8bit
# python3 predict_response_length.py --model qwen --quantization 16bit

# CUDA_VISIBLE_DEVICES="0" python3 predict_response_length.py --model qwen --quantization bf16
# CUDA_VISIBLE_DEVICES="1" python3 predict_response_length.py --model qwen --quantization 8bit
# CUDA_VISIBLE_DEVICES="2" python3 predict_response_length.py --model llama --quantization bf16
# CUDA_VISIBLE_DEVICES="3" python3 predict_response_length.py --model llama --quantization 8bit

# # 결과 보기
# python3 show_results.py --model qwen --quantization bf16
# python3 show_results.py --model qwen --quantization 8bit
# python3 show_results.py --model llama --quantization bf16
# python3 show_results.py --model llama --quantization 8bit

# 인자 파싱
parser = argparse.ArgumentParser(description='WCEP 예측 결과 시각화')
parser.add_argument('--quantization', type=str, choices=['8bit', '16bit', 'bf16'], default='bf16',
                    help='결과 파일의 양자화 방식 (8bit, 16bit, bf16). 기본값: bf16')
parser.add_argument('--model', type=str, choices=['llama', 'qwen'], default='qwen',
                    help='결과 파일의 모델 (llama, qwen). 기본값: qwen')
args = parser.parse_args()

# CSV 파일 읽기
csv_filename = f"wcep_prediction_results_{args.model}_{args.quantization}.csv"

if not os.path.exists(csv_filename):
    print(f"❌ '{csv_filename}' 파일을 찾을 수 없습니다.")
    exit()

df = pd.read_csv(csv_filename)

print("="*80)
print("📊 WCEP 예측 결과 요약")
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
    
    # 추가 통계
    print("\n" + "="*80)
    print("📊 상세 통계")
    print("="*80)
    print(f"총 클러스터 수: {len(df)}")
    print(f"평균 처리 시간: {df['Time (s)'].mean():.2f}초")
    print(f"평균 article 개수: {df['Num Articles'].mean():.1f}개")
    print(f"평균 context 길이: {df['Context Chars'].mean():.0f} 문자")
    print(f"평균 예측 길이: {df[df['Predicted Len'].notna()]['Predicted Len'].mean():.1f} 토큰")
    print(f"평균 실제 길이: {df['Actual Len'].mean():.1f} 토큰")
    print(f"평균 GT 길이: {df['GT Len'].mean():.1f} 토큰")
else:
    print("\n⚠️  예측 길이를 추출한 샘플이 없습니다.")

# CDF 그래프 생성 (에러율 - + 고려)
if len(valid_errors) > 0:
    print("\n" + "="*80)
    print("📊 에러율 CDF 그래프 생성 중...")
    print("="*80)
    
    # 에러율을 부호를 고려하여 계산 (예측 - 실제)
    signed_errors = []
    for _, row in df.iterrows():
        if pd.notna(row["Predicted Len"]) and row["Predicted Len"] > 0:
            diff = row["Actual Len"] - row["Predicted Len"]
            signed_error_rate = (diff / row["Predicted Len"]) * 100
            signed_errors.append(signed_error_rate)
    
    signed_errors = np.array(signed_errors)
    sorted_errors = np.sort(signed_errors)
    cdf = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
    
    # 그래프 생성
    plt.figure(figsize=(10, 6))
    plt.plot(sorted_errors, cdf, linewidth=2, color='blue')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Error Rate (%)', fontsize=12)
    plt.ylabel('CDF', fontsize=12)
    plt.title(f'CDF of Prediction Error Rate ({args.model}, {args.quantization})', fontsize=14, fontweight='bold')
    
    # 0% 위치에 수직선 추가
    plt.axvline(x=0, color='red', linestyle='--', linewidth=1, alpha=0.7, label='0% Error')
    
    # 통계 정보 추가
    stats_text = f'Mean: {signed_errors.mean():.2f}%\nMedian: {np.median(signed_errors):.2f}%\nStd: {signed_errors.std():.2f}%'
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.legend()
    plt.tight_layout()
    
    # 저장
    output_filename = f'wcep_error_cdf_{args.model}_{args.quantization}.png'
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"✅ CDF 그래프가 '{output_filename}'에 저장되었습니다.")
    plt.close()
    
    # 히스토그램 생성
    plt.figure(figsize=(10, 6))
    plt.hist(signed_errors, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    plt.axvline(x=0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='0% Error')
    plt.axvline(x=signed_errors.mean(), color='green', linestyle='--', linewidth=2, alpha=0.7, label=f'Mean: {signed_errors.mean():.2f}%')
    plt.axvline(x=np.median(signed_errors), color='orange', linestyle='--', linewidth=2, alpha=0.7, label=f'Median: {np.median(signed_errors):.2f}%')
    
    plt.xlabel('Error Rate (%)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(f'Distribution of Prediction Error Rate ({args.model}, {args.quantization})', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    plt.legend()
    plt.tight_layout()
    
    # 저장
    hist_filename = f'wcep_error_histogram_{args.model}_{args.quantization}.png'
    plt.savefig(hist_filename, dpi=300, bbox_inches='tight')
    print(f"✅ 히스토그램이 '{hist_filename}'에 저장되었습니다.")
    plt.close()
    
    # 추가 분석
    print("\n" + "="*80)
    print("📊 에러율 분포 분석 (부호 고려)")
    print("="*80)
    print(f"과대 예측 (음수): {np.sum(signed_errors < 0)} 샘플 ({np.sum(signed_errors < 0) / len(signed_errors) * 100:.1f}%)")
    print(f"과소 예측 (양수): {np.sum(signed_errors > 0)} 샘플 ({np.sum(signed_errors > 0) / len(signed_errors) * 100:.1f}%)")
    print(f"정확한 예측: {np.sum(signed_errors == 0)} 샘플")
    print(f"\n평균 에러율 (부호 고려): {signed_errors.mean():.2f}%")
    print(f"절대 평균 에러율: {np.abs(signed_errors).mean():.2f}%")
