#ifndef LLMENGINE_H
#define LLMENGINE_H

#include "common.h"
#include "llama-cpp.h"

#include <string>
#include <vector>
#include <memory>

class LLMEngine {
public:
    LLMEngine();
    ~LLMEngine();

    // 모델 로드
    bool load_model(const std::string & model_path, const common_params & params);
    
    // KV 캐시 저장
    bool save_kvcache(const std::string & prompt, const std::string & output_path);
    
    // KV 캐시 파일에서 로드
    bool load_kvcache_from_file(const std::string & state_path);
    
    // KV 캐시 버퍼에서 로드
    bool load_kvcache_from_buffer(const std::vector<uint8_t> & state_data);
    
    // 디코드 (프롬프트 처리 + 생성 또는 KV 캐시에서 계속 생성)
    std::string decode(const std::string & prompt, int n_predict, uint32_t seed = 1234);
    
    // 모델이 로드되었는지 확인
    bool is_loaded() const { return model_ != nullptr && ctx_ != nullptr; }
    
    // KV 캐시 및 컨텍스트 상태 초기화 (독립적인 처리를 위해)
    void clear_state();
    
    // Set verbose mode
    void set_verbose(bool verbose) { verbose_ = verbose; }

private:
    llama_model * model_;
    llama_context * ctx_;
    llama_model_ptr model_ptr_;
    llama_context_ptr ctx_ptr_;
    
    size_t n_past_; // 마지막으로 처리된 토큰 수
    bool verbose_;
};

#endif // LLMENGINE_H
