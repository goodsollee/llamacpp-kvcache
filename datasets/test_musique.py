from datasets import load_dataset
from pprint import pprint
import numpy as np

# 1. dgslibisey/MuSiQue 로드
dataset = load_dataset("dgslibisey/MuSiQue")

# 2. 스플릿 정보 출력
print(dataset)  
# => {'train': Dataset(..., num_rows=19900), 'validation': Dataset(..., num_rows=2420)}

# 3. 샘플 확인
_dataset = dataset["validation"]

for idx in range(len(_dataset)):
    #idx = np.random.randint(0, len(_dataset))
    sample = _dataset[idx]
    questions = sample.get("question_decomposition", [])
    if questions and len(questions) < 3:
        continue

    #pprint(sample)
    print(f"sample {idx}/{len(_dataset)}")

    # 4. 주요 필드 살펴보기
    #print("Keys:", sample.keys())

    paragraphs = sample["paragraphs"]
    word_counts = [len(p["paragraph_text"].split(" ")) for p in paragraphs]
    average_word_count = sum(word_counts) / len(word_counts)
    _5percentile_word_count = sorted(word_counts)[int(len(word_counts) * 0.05)]
    _95percentile_word_count = sorted(word_counts)[int(len(word_counts) * 0.95)]
    print(f"{len(paragraphs)} paragraphs, words: {word_counts}, avg: {average_word_count:.2f}, 5%: { _5percentile_word_count}, 95%: {_95percentile_word_count}")

    print("\nQuestion:", sample["question"])
    print("Answer:", sample["answer"])
    print("Answer aliases:", sample.get("answer_aliases"))
    print("Is answerable?:", sample.get("answerable"))

    print("\nCompositional steps (single-hop decomposition):")
    for step in sample.get("question_decomposition", []):
        print("-", step)

    #print("\nNumber of supporting paragraphs:", len(sample.get("paragraphs", [])))
    # print("Titles of first few paragraphs:")
    # for p in sample.get("paragraphs", [])[:3]:
    #     print("  *", p.get("title"))
