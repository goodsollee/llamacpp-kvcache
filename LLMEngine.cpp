#include "LLMEngine.h"
#include "arg.h"

#include <cstdio>
#include <cstring>
#include <chrono>

LLMEngine::LLMEngine() 
    : model_(nullptr), 
      ctx_(nullptr),
      model_ptr_(nullptr),
      ctx_ptr_(nullptr),
      n_past_(0),
      verbose_(true) {
}

LLMEngine::~LLMEngine() {
    // unique_ptr이 자동으로 정리
}

bool LLMEngine::load_model(const std::string & model_path, const common_params & params) {
    common_params params_copy = params;
    params_copy.model.path = model_path;
    
    common_init_result llama_init = common_init_from_params(params_copy);
    
    if (llama_init.model == nullptr || llama_init.context == nullptr) {
        fprintf(stderr, "[LLMEngine] Failed to load model from %s\n", model_path.c_str());
        return false;
    }
    
    // unique_ptr에서 원시 포인터로 이동
    model_ptr_ = std::move(llama_init.model);
    ctx_ptr_ = std::move(llama_init.context);
    
    model_ = model_ptr_.get();
    ctx_ = ctx_ptr_.get();
    
    fprintf(stderr, "[LLMEngine] Model loaded successfully from %s\n", model_path.c_str());
    return true;
}

bool LLMEngine::save_kvcache(const std::string & prompt, const std::string & output_path) {
    if (!is_loaded()) {
        fprintf(stderr, "[LLMEngine] Error: Model not loaded\n");
        return false;
    }
    
    // tokenize prompt
    auto tokenize_start = std::chrono::high_resolution_clock::now();
    auto tokens = common_tokenize(ctx_, prompt, true);
    auto tokenize_end = std::chrono::high_resolution_clock::now();
    auto tokenize_time = std::chrono::duration_cast<std::chrono::microseconds>(tokenize_end - tokenize_start).count();
    if(verbose_) fprintf(stderr, "[LLMEngine] ⏱️  Tokenization: %.2f ms (%zu tokens)\n", tokenize_time / 1000.0, tokens.size());
    
    // Get the batch size limit from the context parameters
    const int32_t n_batch = llama_n_batch(ctx_);
    
    // Process tokens in batches if they exceed n_batch
    auto prefill_start = std::chrono::high_resolution_clock::now();
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    
    size_t total_tokens = tokens.size();
    for (size_t i = 0; i < total_tokens; i += n_batch) {
        // Clear the batch for this iteration
        common_batch_clear(batch);
        
        // Determine how many tokens to process in this batch
        size_t batch_size = std::min((size_t)n_batch, total_tokens - i);
        
        // Add tokens to batch
        for (size_t j = 0; j < batch_size; j++) {
            common_batch_add(batch, tokens[i + j], i + j, {0}, false);
        }
        
        // Only set logits flag on the very last token of all batches
        if (i + batch_size == total_tokens) {
            batch.logits[batch.n_tokens - 1] = true;
        }
        
        // Decode this batch
        if (llama_decode(ctx_, batch) != 0) {
            fprintf(stderr, "[LLMEngine] Error: llama_decode failed at batch %zu/%zu\n", i/n_batch + 1, (total_tokens + n_batch - 1)/n_batch);
            llama_batch_free(batch);
            return false;
        }
    }
    
    auto prefill_end = std::chrono::high_resolution_clock::now();
    auto prefill_time = std::chrono::duration_cast<std::chrono::microseconds>(prefill_end - prefill_start).count();
    if(verbose_)fprintf(stderr, "[LLMEngine] ⏱️  Prefill (%zu tokens): %.2f ms (%.2f tokens/sec)\n", 
            total_tokens,
            prefill_time / 1000.0, 
            total_tokens * 1000000.0 / prefill_time);
    n_past_ = total_tokens;
    
    // save state (KV cache + logits + embeddings) to file
    const size_t state_size = llama_state_get_size(ctx_);
    std::vector<uint8_t> state_data(state_size);
    const size_t written = llama_state_get_data(ctx_, state_data.data(), state_data.size());
    
    FILE *fp_write = fopen(output_path.c_str(), "wb");
    if (!fp_write) {
        fprintf(stderr, "[LLMEngine] Error: failed to open %s for writing\n", output_path.c_str());
        llama_batch_free(batch);
        return false;
    }
    fwrite(state_data.data(), 1, written, fp_write);
    fclose(fp_write);
    
    // Get KV cache size for analysis
    const size_t kv_size = llama_state_seq_get_size(ctx_, 0);
    const size_t non_kv_size = written - kv_size;
    
    // Calculate expected KV cache size from model parameters
    const int32_t n_layer    = llama_model_n_layer(model_);
    const int32_t n_embd     = llama_model_n_embd(model_);
    const int32_t n_head_kv  = llama_model_n_head_kv(model_);
    const int32_t n_embd_head = n_embd / llama_model_n_head(model_);
    const int32_t n_embd_kv   = n_head_kv * n_embd_head;
    const size_t n_tokens = n_past_;
    const size_t type_k_size = sizeof(uint16_t);  // F16
    const size_t type_v_size = sizeof(uint16_t);  // F16
    const size_t expected_kv_size = n_layer * n_tokens * n_embd_kv * (type_k_size + type_v_size);
    
    fprintf(stderr, "[LLMEngine] \n=== State Analysis ===\n");
    fprintf(stderr, "[LLMEngine] Model: n_layer=%d, n_embd=%d, n_head_kv=%d, n_embd_kv=%d\n",
            n_layer, n_embd, n_head_kv, n_embd_kv);
    fprintf(stderr, "[LLMEngine] Tokens processed: %zd\n", n_tokens);
    fprintf(stderr, "[LLMEngine] Total state: %zd bytes\n", written);
    fprintf(stderr, "[LLMEngine]   - KV cache: %zd bytes (%.1f%%)\n", kv_size, (kv_size * 100.0 / written));
    fprintf(stderr, "[LLMEngine]   - Logits/embeddings/metadata: %zd bytes (%.1f%%)\n", non_kv_size, (non_kv_size * 100.0 / written));
    fprintf(stderr, "[LLMEngine] Expected KV size: %zd bytes (%.1f%% match)\n",
            expected_kv_size, (expected_kv_size * 100.0 / kv_size));
    fprintf(stderr, "[LLMEngine] State saved to %s\n\n", output_path.c_str());
    
    llama_batch_free(batch);
    return true;
}

void LLMEngine::clear_state() {
    if (!is_loaded()) {
        fprintf(stderr, "[LLMEngine] Warning: Model not loaded, nothing to clear\n");
        return;
    }
    
    // Clear KV cache for all sequences (data=true clears the actual data buffers)
    llama_memory_clear(llama_get_memory(ctx_), true);
    
    // Reset internal position counter
    n_past_ = 0;
    
    // fprintf(stderr, "State cleared: KV cache and position reset\n");
}

bool LLMEngine::load_kvcache_from_file(const std::string & state_path) {
    if (!is_loaded()) {
        fprintf(stderr, "[LLMEngine] Error: Model not loaded\n");
        return false;
    }
    
    // load state from file
    // if (verbose_) fprintf(stderr, "[LLMEngine] Loading state from %s...\n", state_path.c_str());
    std::vector<uint8_t> state_data;
    FILE *fp_read = fopen(state_path.c_str(), "rb");
    if (!fp_read) {
        fprintf(stderr, "[LLMEngine] Error: failed to open %s for reading\n", state_path.c_str());
        return false;
    }
    fseek(fp_read, 0, SEEK_END);
    state_data.resize(ftell(fp_read));
    fseek(fp_read, 0, SEEK_SET);
    const size_t read = fread(state_data.data(), 1, state_data.size(), fp_read);
    fclose(fp_read);
    
    if (read != state_data.size()) {
        fprintf(stderr, "[LLMEngine] Error: failed to read file (expected %zu, got %zu)\n", state_data.size(), read);
        return false;
    }
    
    return load_kvcache_from_buffer(state_data);
}

bool LLMEngine::load_kvcache_from_buffer(const std::vector<uint8_t> & state_data) {
    if (!is_loaded()) {
        fprintf(stderr, "[LLMEngine] Error: Model not loaded\n");
        return false;
    }
    
    if (state_data.empty()) {
        fprintf(stderr, "[LLMEngine] Error: state buffer is empty\n");
        return false;
    }
    
    auto restore_start = std::chrono::high_resolution_clock::now();
    const size_t restored = llama_state_set_data(ctx_, state_data.data(), state_data.size());
    auto restore_end = std::chrono::high_resolution_clock::now();
    auto restore_time = std::chrono::duration_cast<std::chrono::microseconds>(restore_end - restore_start).count();
    
    if (restored != state_data.size()) {
        fprintf(stderr, "[LLMEngine] Error: failed to restore state (buffer %zu, restored %zd)\n", state_data.size(), restored);
        return false;
    }
    if(verbose_) fprintf(stderr, "[LLMEngine] ⏱️  KV cache restore: %.2f ms (%zd bytes)\n", restore_time / 1000.0, restored);
    
    return true;
}

std::string LLMEngine::decode(const std::string & prompt, int n_predict, uint32_t seed) {
    if (!is_loaded()) {
        fprintf(stderr, "[LLMEngine] Error: Model not loaded\n");
        return "";
    }
    
    auto decode_total_start = std::chrono::high_resolution_clock::now();
    
    // Check current KV cache position
    llama_pos last_pos = llama_memory_seq_pos_max(llama_get_memory(ctx_), 0);
    int n_past = (last_pos >= 0) ? (last_pos + 1) : 0;
    
    // tokenize prompt
    auto tokens = common_tokenize(ctx_, prompt, true);
    // // tokenize prompt
    // // If KV cache exists (n_past > 0), don't add BOS token again
    // bool add_bos = (n_past == 0);
    // auto tokens = common_tokenize(ctx_, prompt, add_bos);
    
    // If KV cache is empty, process the entire prompt
    // If KV cache exists, only process the new tokens (continuing from cached position)
    auto prefill_start = std::chrono::high_resolution_clock::now();
    if (n_past == 0) {
        // No KV cache - clear and process from beginning
        llama_memory_clear(llama_get_memory(ctx_), false);
        
        // prepare the batch
        llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
        for (size_t i = 0; i < tokens.size(); i++) {
            common_batch_add(batch, tokens[i], i, {0}, false);
        }
        batch.logits[batch.n_tokens - 1] = true;
        
        // evaluate prompt
        // fprintf(stderr, "[LLMEngine] Processing prompt: %s", prompt.c_str());
        if (llama_decode(ctx_, batch) != 0) {
            fprintf(stderr, "[LLMEngine] Error: llama_decode failed\n");
            llama_batch_free(batch);
            return "";
        }
        n_past = batch.n_tokens;
        llama_batch_free(batch);
    } else {
        // KV cache exists - continue from last position
        // fprintf(stderr, "Using KV cache (pos=%d), processing additional tokens: %s", n_past, prompt.c_str());
        
        // Process new tokens starting from n_past position
        llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
        for (size_t i = 0; i < tokens.size(); i++) {
            common_batch_add(batch, tokens[i], n_past + i, {0}, false);
        }
        batch.logits[batch.n_tokens - 1] = true;
        
        if (llama_decode(ctx_, batch) != 0) {
            fprintf(stderr, "[LLMEngine] Error: llama_decode failed\n");
            llama_batch_free(batch);
            return "";
        }
        n_past += batch.n_tokens;
        llama_batch_free(batch);
    }
    auto prefill_end = std::chrono::high_resolution_clock::now();
    auto prefill_time = std::chrono::duration_cast<std::chrono::microseconds>(prefill_end - prefill_start).count();
    if(verbose_) fprintf(stderr, "[LLMEngine] ⏱️  Prefill (%zu tokens): %.2f ms (%.2f tokens/sec)\n",
            tokens.size(),
            prefill_time / 1000.0,
            tokens.size() * 1000000.0 / prefill_time);
    
    // create sampler
    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));
    
    // generate tokens
    std::string result;
    llama_batch batch = llama_batch_init(1, 0, 1);
    
    auto decode_start = std::chrono::high_resolution_clock::now();
    std::vector<float> decode_latencies_ms;
    for (int i = 0; i < n_predict; i++) {
        auto t_start = std::chrono::high_resolution_clock::now();
        
        // 1️⃣ 현재 컨텍스트에서 다음 토큰 샘플링
        auto next_token = llama_sampler_sample(smpl, ctx_, -1);

        // 2️⃣ 토큰을 문자열로 변환 및 출력
        auto next_token_str = common_token_to_piece(ctx_, next_token);
        //fprintf(stderr, "%s", next_token_str.c_str());
        result += next_token_str;
        
        // 3️⃣ 방금 생성한 토큰을 다시 모델에 입력
        common_batch_clear(batch);
        common_batch_add(batch, next_token, n_past, {0}, true);
        llama_decode(ctx_, batch);
        n_past += 1;
        
        auto t_end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count();
        //printf("token %d: %s [%.2f ms]\n", i, next_token_str.c_str(), duration / 1000.0);
        decode_latencies_ms.push_back(duration/1000);
    }
    //fprintf(stderr, "\n\n");

    // printf("[LLMEngine] Token decoding latencies: ");
    // float total = 0;
    // for (auto latency : decode_latencies_ms) {
    //     printf("%.2f ms, ", latency);
    //     total += latency;
    // }
    // printf("--> total %.2f ms\n", total);
    
    auto decode_total_end = std::chrono::high_resolution_clock::now();
    auto decode_total_time = std::chrono::duration_cast<std::chrono::microseconds>(decode_total_end - decode_start).count();
    if(verbose_) fprintf(stderr, "[LLMEngine] ⏱️  Total decode time: %.2f ms (%.2f tokens/sec)\n",
            decode_total_time / 1000.0,
            n_predict * 1000000.0 / decode_total_time);
    
    llama_batch_free(batch);
    llama_sampler_free(smpl);
    
    return result;
}
