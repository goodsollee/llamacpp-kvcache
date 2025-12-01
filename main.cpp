#include "LLMEngine.h"
#include "arg.h"
#include "experiment_utils.h"

#include <cstdio>
#include <string>
#include <fstream>
#include <iterator>
#include <chrono>

// read a .txt file and return as std::string
std::string read_context(std::string text_path){
    std::ifstream file(text_path);
    if (!file.is_open()) {
        fprintf(stderr, "Failed to open file: %s\n", text_path.c_str());
        return "";
    }
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    file.close();
    return content;
}

int main(int argc, char ** argv) {
    common_params params;
    
    // // 긴 컨텍스트: 인공지능과 머신러닝에 대한 설명
    // std::string input_context = 
    //     "Artificial Intelligence (AI) and Machine Learning (ML) are transformative technologies "
    //     "that are reshaping various industries. AI refers to the simulation of human intelligence "
    //     "in machines programmed to think and learn. Machine Learning, a subset of AI, focuses on "
    //     "the development of algorithms that allow computers to learn from and make predictions based "
    //     "on data. Deep Learning, a further subset of ML, uses neural networks with multiple layers "
    //     "to process complex patterns in large datasets. These technologies have applications in "
    //     "healthcare for disease diagnosis, in finance for fraud detection, in autonomous vehicles "
    //     "for navigation, and in natural language processing for tasks like translation and chatbots. "
    //     "The key components of a machine learning system include the training data, the model architecture, "
    //     "the loss function, and the optimization algorithm. Popular frameworks include TensorFlow, PyTorch, "
    //     "and scikit-learn. Recent advances include transformer models like GPT and BERT, which have "
    //     "revolutionized natural language understanding and generation.";
    
    // // 질문 프롬프트
    // std::string question = "\n\nQuestion: What are the main subsets of AI mentioned in the text? Answer:";

    std::string context_path = "../datasets/wcep/val/cluster_0010/article_0095.txt";
    std::string input_context = read_context(context_path);
    std::string question = "\n\n Question: What is the name of the Columbian nationale? Answer:";
    
    params.prompt = question;  // 실제 프롬프트는 질문만
    params.sampling.seed = 1234;
    
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    
    common_init();
    
    if (params.n_predict < 0) {
        params.n_predict = 50;
    }
    
    // LLMEngine 초기화
    LLMEngine engine;
    
    // 모델 로드
    if (!engine.load_model(params.model.path, params)) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }
    
    // Step 1: 긴 컨텍스트로 KV 캐시 저장
    fprintf(stderr, "\n=== Step 1: Save KV cache with long context ===\n");
    fprintf(stderr, "Context length: %zu characters\n", input_context.length());
    const std::string kvcache_path = "kvcache.bin";
    
    auto step1_start = std::chrono::high_resolution_clock::now();
    if (!engine.save_kvcache(input_context, kvcache_path)) {
        fprintf(stderr, "Failed to save KV cache\n");
        return 1;
    }
    auto step1_end = std::chrono::high_resolution_clock::now();
    double step1_time = std::chrono::duration<double, std::milli>(step1_end - step1_start).count();
    fprintf(stderr, "⏱️  Step 1 latency: %.2f ms\n", step1_time);
    
    // Step 2: 일반 디코드 (컨텍스트 + 질문)
    fprintf(stderr, "\n=== Step 2: Normal decode (context + question) ===\n");
    std::string full_prompt = input_context + params.prompt;
    fprintf(stderr, "Full prompt length: %zu characters\n", full_prompt.length());
    
    auto step2_start = std::chrono::high_resolution_clock::now();
    std::string result_normal = engine.decode(full_prompt, params.n_predict, params.sampling.seed);
    auto step2_end = std::chrono::high_resolution_clock::now();
    double step2_time = std::chrono::duration<double, std::milli>(step2_end - step2_start).count();
    fprintf(stderr, "⏱️  Step 2 latency: %.2f ms\n", step2_time);
    
    // Step 3: KV 캐시 사용 (질문만 추가)
    fprintf(stderr, "\n=== Step 3: Using KV cache (only question added) ===\n");
    
    // Option 1: 파일에서 직접 로드
    // if (!engine.load_kvcache_from_file(kvcache_path)) {
    //     fprintf(stderr, "Failed to load KV cache\n");
    //     return 1;
    // }
    
    // Option 2: 버퍼로 읽어서 로드
    auto step3_load_start = std::chrono::high_resolution_clock::now();
    std::vector<uint8_t> kvcache_buffer = load_kvcache(kvcache_path);
    if (kvcache_buffer.empty()) {
        fprintf(stderr, "Failed to load KV cache\n");
        return 1;
    }
    
    if (!engine.load_kvcache_from_buffer(kvcache_buffer)) {
        fprintf(stderr, "Failed to load KV cache from buffer\n");
        return 1;
    }
    auto step3_load_end = std::chrono::high_resolution_clock::now();
    double step3_load_time = std::chrono::duration<double, std::milli>(step3_load_end - step3_load_start).count();
    fprintf(stderr, "⏱️  Step 3 - KV cache load latency: %.2f ms\n", step3_load_time);
    
    fprintf(stderr, "Question only: %s\n", params.prompt.c_str());
    auto step3_decode_start = std::chrono::high_resolution_clock::now();
    // KV 캐시에는 이미 input_context가 있으므로, 질문 부분만 추가로 처리
    std::string result_cached = engine.decode(params.prompt, params.n_predict, params.sampling.seed);
    auto step3_decode_end = std::chrono::high_resolution_clock::now();
    double step3_decode_time = std::chrono::duration<double, std::milli>(step3_decode_end - step3_decode_start).count();
    fprintf(stderr, "⏱️  Step 3 - Decode latency: %.2f ms\n", step3_decode_time);
    fprintf(stderr, "⏱️  Step 3 - Total latency: %.2f ms\n", step3_load_time + step3_decode_time);
    
    // 결과 비교 (공백/개행 제거)
    auto strip = [](std::string s) {
        s.erase(0, s.find_first_not_of(" \t\n\r"));
        s.erase(s.find_last_not_of(" \t\n\r") + 1);
        return s;
    };
    
    std::string normal_stripped = strip(result_normal);
    std::string cached_stripped = strip(result_cached);
    
    fprintf(stderr, "\n=== Verification ===\n");
    fprintf(stderr, "Question: %s\n", params.prompt.c_str());
    //if (result_normal == result_cached) {
    if (normal_stripped == cached_stripped) {
        fprintf(stderr, "✓ Success: Both generations are identical!\n");
        fprintf(stderr, "Answer: %s\n", result_normal.c_str());
    } else {
        fprintf(stderr, "✗ Results differ!\n");
        fprintf(stderr, "Normal:  %s\n", result_normal.c_str());
        fprintf(stderr, "Cached:  %s\n", result_cached.c_str());
        return 1;
    }
    
    // 성능 요약
    fprintf(stderr, "\n=== Performance Summary ===\n");
    fprintf(stderr, "Step 1 (Save KV cache):        %.2f ms\n", step1_time);
    fprintf(stderr, "Step 2 (Normal decode):        %.2f ms\n", step2_time);
    fprintf(stderr, "Step 3 (Load + Decode):        %.2f ms\n", step3_load_time + step3_decode_time);
    fprintf(stderr, "  - KV cache load:             %.2f ms\n", step3_load_time);
    fprintf(stderr, "  - Decode with cache:         %.2f ms\n", step3_decode_time);
    fprintf(stderr, "Speedup (Step 2 vs Step 3):    %.2fx\n", step2_time / (step3_load_time + step3_decode_time));
    fprintf(stderr, "Speedup (decode only):         %.2fx\n", step2_time / step3_decode_time);
    
    return 0;
}
