#include "LLMEngine.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <algorithm>

LLMEngine::LLMEngine()
    : model_(nullptr),
      ctx_(nullptr),
      n_past_(0),
      verbose_(true) {
}

LLMEngine::~LLMEngine() {
    if (ctx_) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_) {
        llama_model_free(model_);
        model_ = nullptr;
    }
}

// Helper: tokenize text using raw llama C API
std::vector<llama_token> LLMEngine::tokenize(const std::string & text, bool add_bos) {
    const llama_vocab * vocab = llama_model_get_vocab(model_);

    // First call to get required size (llama_tokenize returns negative of required size when output is nullptr)
    int n_tokens = llama_tokenize(vocab, text.c_str(), text.length(), nullptr, 0, add_bos, true);

    // llama_tokenize returns negative value indicating required buffer size
    if (n_tokens < 0) {
        n_tokens = -n_tokens;  // Convert to positive size
    }

    if (n_tokens == 0) {
        return {};  // Empty input
    }

    std::vector<llama_token> tokens(n_tokens);
    int actual_tokens = llama_tokenize(vocab, text.c_str(), text.length(), tokens.data(), tokens.size(), add_bos, true);

    if (actual_tokens < 0) {
        fprintf(stderr, "[LLMEngine] Tokenization failed (required %d, got %d)\n", n_tokens, actual_tokens);
        return {};
    }

    tokens.resize(actual_tokens);
    return tokens;
}

// Helper: convert token to string using raw llama C API
std::string LLMEngine::token_to_piece(llama_token token) {
    const llama_vocab * vocab = llama_model_get_vocab(model_);

    char buf[256];
    int n = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, true);

    if (n < 0) {
        // Need larger buffer
        std::vector<char> large_buf(-n);
        n = llama_token_to_piece(vocab, token, large_buf.data(), large_buf.size(), 0, true);
        if (n > 0) {
            return std::string(large_buf.data(), n);
        }
        return "";
    }

    return std::string(buf, n);
}

// Helper: clear batch
void LLMEngine::batch_clear(llama_batch & batch) {
    batch.n_tokens = 0;
}

// Helper: add token to batch (simplified - single sequence)
void LLMEngine::batch_add(llama_batch & batch, llama_token token, llama_pos pos, bool logits) {
    batch.token[batch.n_tokens] = token;
    batch.pos[batch.n_tokens] = pos;
    batch.n_seq_id[batch.n_tokens] = 1;
    batch.seq_id[batch.n_tokens][0] = 0;
    batch.logits[batch.n_tokens] = logits;
    batch.n_tokens++;
}

bool LLMEngine::load_model(const std::string & model_path, const LLMEngineParams & params) {
    // Initialize llama backend
    llama_backend_init();

    // Setup model params
    llama_model_params model_params = llama_model_default_params();

    // Handle GPU layers: -1 means auto from environment variable
    int32_t n_gpu_layers = params.n_gpu_layers;
    if (n_gpu_layers < 0) {
        // Check environment variable LLAMA_GPU_LAYERS
        const char* env_layers = std::getenv("LLAMA_GPU_LAYERS");
        if (env_layers) {
            n_gpu_layers = std::atoi(env_layers);
            fprintf(stderr, "[LLMEngine] Using GPU layers from env LLAMA_GPU_LAYERS=%d\n", n_gpu_layers);
        } else {
            // Default: offload all layers to GPU
            n_gpu_layers = 999;
            fprintf(stderr, "[LLMEngine] Using default GPU layers=%d (all layers)\n", n_gpu_layers);
        }
    }

    model_params.n_gpu_layers = n_gpu_layers;
    model_params.use_mmap = params.use_mmap;
    model_params.use_mlock = params.use_mlock;

    // Load model
    model_ = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!model_) {
        fprintf(stderr, "[LLMEngine] Failed to load model from %s\n", model_path.c_str());
        return false;
    }

    // Setup context params
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = params.n_ctx;
    ctx_params.n_batch = params.n_batch;
    ctx_params.n_threads = params.n_threads;
    ctx_params.n_threads_batch = params.n_threads;

    ctx_params.type_k = GGML_TYPE_Q8_0;  // INT8
    ctx_params.type_v = GGML_TYPE_Q8_0;  // INT8

    // Create context
    ctx_ = llama_init_from_model(model_, ctx_params);
    if (!ctx_) {
        fprintf(stderr, "[LLMEngine] Failed to create context\n");
        llama_model_free(model_);
        model_ = nullptr;
        return false;
    }

    fprintf(stderr, "[LLMEngine] Model loaded successfully from %s (gpu_layers=%d)\n",
            model_path.c_str(), n_gpu_layers);
    return true;
}

bool LLMEngine::save_kvcache(const std::string & prompt, const std::string & output_path) {
    if (!is_loaded()) {
        fprintf(stderr, "[LLMEngine] Error: Model not loaded\n");
        return false;
    }

    // tokenize prompt
    auto tokenize_start = std::chrono::high_resolution_clock::now();
    auto tokens = tokenize(prompt, true);
    auto tokenize_end = std::chrono::high_resolution_clock::now();
    auto tokenize_time = std::chrono::duration_cast<std::chrono::microseconds>(tokenize_end - tokenize_start).count();
    if(verbose_) fprintf(stderr, "[LLMEngine] Tokenization: %.2f ms (%zu tokens)\n", tokenize_time / 1000.0, tokens.size());

    // Get the batch size limit from the context parameters
    const int32_t n_batch = llama_n_batch(ctx_);

    // Process tokens in batches if they exceed n_batch
    auto prefill_start = std::chrono::high_resolution_clock::now();
    llama_batch batch = llama_batch_init(n_batch, 0, 1);

    size_t total_tokens = tokens.size();
    for (size_t i = 0; i < total_tokens; i += n_batch) {
        // Clear the batch for this iteration
        batch_clear(batch);

        // Determine how many tokens to process in this batch
        size_t batch_size = std::min((size_t)n_batch, total_tokens - i);

        // Add tokens to batch
        for (size_t j = 0; j < batch_size; j++) {
            batch_add(batch, tokens[i + j], i + j, false);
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
    if(verbose_)fprintf(stderr, "[LLMEngine] Prefill (%zu tokens): %.2f ms (%.2f tokens/sec)\n",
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
}

bool LLMEngine::load_kvcache_from_file(const std::string & state_path) {
    if (!is_loaded()) {
        fprintf(stderr, "[LLMEngine] Error: Model not loaded\n");
        return false;
    }

    // load state from file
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
    if(verbose_) fprintf(stderr, "[LLMEngine] KV cache restore: %.2f ms (%zd bytes)\n", restore_time / 1000.0, restored);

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

    // If KV cache is empty, process the entire prompt
    // If KV cache exists, only process the new tokens (continuing from cached position)
    auto prefill_start = std::chrono::high_resolution_clock::now();
    if (n_past == 0) {
        // No KV cache - clear and process from beginning
        llama_memory_clear(llama_get_memory(ctx_), false);

        // tokenize prompt (add BOS only when no KV cache)
        auto tokens = tokenize(prompt, true);

        // prepare the batch
        llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
        for (size_t i = 0; i < tokens.size(); i++) {
            batch_add(batch, tokens[i], i, false);
        }
        batch.logits[batch.n_tokens - 1] = true;

        // evaluate prompt
        if (llama_decode(ctx_, batch) != 0) {
            fprintf(stderr, "[LLMEngine] Error: llama_decode failed\n");
            llama_batch_free(batch);
            return "";
        }
        n_past = batch.n_tokens;
        llama_batch_free(batch);

        auto prefill_end = std::chrono::high_resolution_clock::now();
        auto prefill_time = std::chrono::duration_cast<std::chrono::microseconds>(prefill_end - prefill_start).count();
        if(verbose_) fprintf(stderr, "[LLMEngine] Prefill (%zu tokens): %.2f ms (%.2f tokens/sec)\n",
                tokens.size(),
                prefill_time / 1000.0,
                tokens.size() * 1000000.0 / prefill_time);
    } else {
        // KV cache exists - check if we have additional prompt to process
        // Don't add BOS token when continuing from KV cache
        bool has_prompt = !prompt.empty() && prompt != " " && prompt != "\n";

        if (has_prompt) {
            // Tokenize without BOS (continuing from KV cache)
            auto tokens = tokenize(prompt, false);

            if (!tokens.empty()) {
                // Process new tokens starting from n_past position
                llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
                for (size_t i = 0; i < tokens.size(); i++) {
                    batch_add(batch, tokens[i], n_past + i, false);
                }
                batch.logits[batch.n_tokens - 1] = true;

                if (llama_decode(ctx_, batch) != 0) {
                    fprintf(stderr, "[LLMEngine] Error: llama_decode failed during prefill\n");
                    llama_batch_free(batch);
                    return "";
                }
                n_past += batch.n_tokens;
                llama_batch_free(batch);

                auto prefill_end = std::chrono::high_resolution_clock::now();
                auto prefill_time = std::chrono::duration_cast<std::chrono::microseconds>(prefill_end - prefill_start).count();
                if(verbose_) fprintf(stderr, "[LLMEngine] Prefill (%zu tokens): %.2f ms (%.2f tokens/sec)\n",
                        tokens.size(),
                        prefill_time / 1000.0,
                        tokens.size() * 1000000.0 / prefill_time);
            }
        } else {
            // No additional prompt - continue generating from KV cache
            if(verbose_) fprintf(stderr, "[LLMEngine] Using loaded KV cache (n_past=%d), no additional prefill needed\n", n_past);
        }
    }

    // create sampler
    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));

    // generate tokens
    std::string result;
    std::string stop_reason = "unknown";  // Track why generation stopped
    llama_batch batch = llama_batch_init(1, 0, 1);

    auto decode_start = std::chrono::high_resolution_clock::now();
    std::vector<float> decode_latencies_ms;

    // Get EOS token for stopping condition
    const llama_token eos_token = llama_vocab_eos(llama_model_get_vocab(model_));
    const llama_token eot_token = llama_vocab_eot(llama_model_get_vocab(model_));
    const int max_tokens = (n_predict < 0) ? 4096 : n_predict;  // Default max for unlimited

    int tokens_generated = 0;

    fprintf(stderr, "[LLMEngine] Starting decode: n_predict=%d, max_tokens=%d, n_past=%d\n",
            n_predict, max_tokens, n_past);

    for (int i = 0; i < max_tokens; i++) {
        auto t_start = std::chrono::high_resolution_clock::now();

        // Sample next token from current context
        auto next_token = llama_sampler_sample(smpl, ctx_, -1);

        // Convert token to string
        auto next_token_str = token_to_piece(next_token);

        // ALWAYS check for EOS/EOT token ID (stop regardless of n_predict)
        if (next_token == eos_token || next_token == eot_token) {
            fprintf(stderr, "[LLMEngine] EOS/EOT token (id=%d) reached after %d tokens\n",
                    next_token, tokens_generated);
            stop_reason = "EOS_TOKEN(id=" + std::to_string(next_token) + ")";
            break;
        }

        // Check for string-based stop sequences (always check, as they may be multi-token)
        // Stop on special end tokens (model-specific EOS markers)
        // NOTE: Do NOT add '#' as stop sequence - it causes early termination on markdown headers
        if (next_token_str.find("<|endoftext|>") != std::string::npos ||
            next_token_str.find("<|im_end|>") != std::string::npos ||
            next_token_str.find("<|eot_id|>") != std::string::npos ||
            next_token_str.find("<|end|>") != std::string::npos) {
            fprintf(stderr, "[LLMEngine] Stop sequence '%s' reached after %d tokens\n",
                    next_token_str.c_str(), tokens_generated);
            stop_reason = "STOP_SEQ(" + next_token_str + ")";
            break;
        }

        result += next_token_str;
        tokens_generated++;

        // Feed the generated token back to model
        batch_clear(batch);
        batch_add(batch, next_token, n_past, true);
        int decode_result = llama_decode(ctx_, batch);
        if (decode_result != 0) {
            fprintf(stderr, "[LLMEngine] ERROR: llama_decode failed with code %d at token %d\n",
                    decode_result, tokens_generated);
            stop_reason = "DECODE_ERROR(code=" + std::to_string(decode_result) + ")";
            break;
        }
        n_past += 1;

        auto t_end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count();
        decode_latencies_ms.push_back(duration/1000);
    }

    // Log why loop ended and set stop_reason if max tokens reached
    if (tokens_generated >= max_tokens) {
        fprintf(stderr, "[LLMEngine] Decode completed: reached max_tokens=%d\n", max_tokens);
        stop_reason = "MAX_TOKENS(" + std::to_string(max_tokens) + ")";
    } else {
        fprintf(stderr, "[LLMEngine] Decode stopped early at %d/%d tokens (see above for reason)\n",
                tokens_generated, max_tokens);
    }

    auto decode_total_end = std::chrono::high_resolution_clock::now();
    auto decode_total_time = std::chrono::duration_cast<std::chrono::microseconds>(decode_total_end - decode_start).count();
    if(verbose_) fprintf(stderr, "[LLMEngine] Total decode time: %.2f ms (%d tokens, %.2f tokens/sec)\n",
            decode_total_time / 1000.0,
            tokens_generated,
            tokens_generated * 1000000.0 / decode_total_time);

    llama_batch_free(batch);
    llama_sampler_free(smpl);

    // Log stop reason (don't append to result - it pollutes stored responses)
    fprintf(stderr, "[LLMEngine] STOP_REASON: %s, tokens=%d\n", stop_reason.c_str(), tokens_generated);

    return result;
}

std::string LLMEngine::decode_streaming(const std::string & prompt, int n_predict,
                                         TokenCallback callback, uint32_t seed) {
    if (!is_loaded()) {
        fprintf(stderr, "[LLMEngine] Error: Model not loaded\n");
        if (callback) callback("", 0, true);
        return "";
    }

    auto decode_total_start = std::chrono::high_resolution_clock::now();

    // Check current KV cache position
    llama_pos last_pos = llama_memory_seq_pos_max(llama_get_memory(ctx_), 0);
    int n_past = (last_pos >= 0) ? (last_pos + 1) : 0;

    // If KV cache is empty, process the entire prompt
    // If KV cache exists, only process the new tokens (continuing from cached position)
    auto prefill_start = std::chrono::high_resolution_clock::now();
    if (n_past == 0) {
        // No KV cache - clear and process from beginning
        llama_memory_clear(llama_get_memory(ctx_), false);

        // tokenize prompt (add BOS only when no KV cache)
        auto tokens = tokenize(prompt, true);

        // prepare the batch
        llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
        for (size_t i = 0; i < tokens.size(); i++) {
            batch_add(batch, tokens[i], i, false);
        }
        batch.logits[batch.n_tokens - 1] = true;

        // evaluate prompt
        if (llama_decode(ctx_, batch) != 0) {
            fprintf(stderr, "[LLMEngine] Error: llama_decode failed\n");
            llama_batch_free(batch);
            if (callback) callback("", 0, true);
            return "";
        }
        n_past = batch.n_tokens;
        llama_batch_free(batch);

        auto prefill_end = std::chrono::high_resolution_clock::now();
        auto prefill_time = std::chrono::duration_cast<std::chrono::microseconds>(prefill_end - prefill_start).count();
        if(verbose_) fprintf(stderr, "[LLMEngine] Prefill (%zu tokens): %.2f ms (%.2f tokens/sec)\n",
                tokens.size(),
                prefill_time / 1000.0,
                tokens.size() * 1000000.0 / prefill_time);
    } else {
        // KV cache exists - check if we have additional prompt to process
        bool has_prompt = !prompt.empty() && prompt != " " && prompt != "\n";

        if (has_prompt) {
            auto tokens = tokenize(prompt, false);

            if (!tokens.empty()) {
                llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
                for (size_t i = 0; i < tokens.size(); i++) {
                    batch_add(batch, tokens[i], n_past + i, false);
                }
                batch.logits[batch.n_tokens - 1] = true;

                if (llama_decode(ctx_, batch) != 0) {
                    fprintf(stderr, "[LLMEngine] Error: llama_decode failed during prefill\n");
                    llama_batch_free(batch);
                    if (callback) callback("", 0, true);
                    return "";
                }
                n_past += batch.n_tokens;
                llama_batch_free(batch);

                auto prefill_end = std::chrono::high_resolution_clock::now();
                auto prefill_time = std::chrono::duration_cast<std::chrono::microseconds>(prefill_end - prefill_start).count();
                if(verbose_) fprintf(stderr, "[LLMEngine] Prefill (%zu tokens): %.2f ms (%.2f tokens/sec)\n",
                        tokens.size(),
                        prefill_time / 1000.0,
                        tokens.size() * 1000000.0 / prefill_time);
            }
        } else {
            if(verbose_) fprintf(stderr, "[LLMEngine] Using loaded KV cache (n_past=%d), no additional prefill needed\n", n_past);
        }
    }

    // create sampler
    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));

    // generate tokens
    std::string result;
    std::string stop_reason = "unknown";
    llama_batch batch = llama_batch_init(1, 0, 1);

    auto decode_start = std::chrono::high_resolution_clock::now();

    // Get EOS token for stopping condition
    const llama_token eos_token = llama_vocab_eos(llama_model_get_vocab(model_));
    const llama_token eot_token = llama_vocab_eot(llama_model_get_vocab(model_));
    const int max_tokens = (n_predict < 0) ? 4096 : n_predict;

    int tokens_generated = 0;

    if(verbose_) fprintf(stderr, "[LLMEngine] Starting streaming decode: n_predict=%d, max_tokens=%d, n_past=%d\n",
            n_predict, max_tokens, n_past);

    for (int i = 0; i < max_tokens; i++) {
        // Sample next token from current context
        auto next_token = llama_sampler_sample(smpl, ctx_, -1);

        // Convert token to string
        auto next_token_str = token_to_piece(next_token);

        // Check for EOS/EOT token ID
        if (next_token == eos_token || next_token == eot_token) {
            if(verbose_) fprintf(stderr, "[LLMEngine] EOS/EOT token (id=%d) reached after %d tokens\n",
                    next_token, tokens_generated);
            stop_reason = "EOS_TOKEN(id=" + std::to_string(next_token) + ")";
            // Final callback with is_final=true
            if (callback) callback("", tokens_generated, true);
            break;
        }

        // Check for string-based stop sequences
        if (next_token_str.find("<|endoftext|>") != std::string::npos ||
            next_token_str.find("<|im_end|>") != std::string::npos ||
            next_token_str.find("<|eot_id|>") != std::string::npos ||
            next_token_str.find("<|end|>") != std::string::npos) {
            if(verbose_) fprintf(stderr, "[LLMEngine] Stop sequence '%s' reached after %d tokens\n",
                    next_token_str.c_str(), tokens_generated);
            stop_reason = "STOP_SEQ(" + next_token_str + ")";
            if (callback) callback("", tokens_generated, true);
            break;
        }

        result += next_token_str;
        tokens_generated++;

        // STREAMING: Call callback with the new token
        if (callback) {
            callback(next_token_str, tokens_generated - 1, false);
        }

        // Feed the generated token back to model
        batch_clear(batch);
        batch_add(batch, next_token, n_past, true);
        int decode_result = llama_decode(ctx_, batch);
        if (decode_result != 0) {
            fprintf(stderr, "[LLMEngine] ERROR: llama_decode failed with code %d at token %d\n",
                    decode_result, tokens_generated);
            stop_reason = "DECODE_ERROR(code=" + std::to_string(decode_result) + ")";
            if (callback) callback("", tokens_generated, true);
            break;
        }
        n_past += 1;
    }

    // Check if max tokens reached
    if (tokens_generated >= max_tokens) {
        if(verbose_) fprintf(stderr, "[LLMEngine] Streaming decode completed: reached max_tokens=%d\n", max_tokens);
        stop_reason = "MAX_TOKENS(" + std::to_string(max_tokens) + ")";
        if (callback) callback("", tokens_generated, true);
    }

    auto decode_total_end = std::chrono::high_resolution_clock::now();
    auto decode_total_time = std::chrono::duration_cast<std::chrono::microseconds>(decode_total_end - decode_start).count();
    if(verbose_) fprintf(stderr, "[LLMEngine] Total streaming decode time: %.2f ms (%d tokens, %.2f tokens/sec)\n",
            decode_total_time / 1000.0,
            tokens_generated,
            tokens_generated * 1000000.0 / decode_total_time);

    llama_batch_free(batch);
    llama_sampler_free(smpl);

    if(verbose_) fprintf(stderr, "[LLMEngine] STOP_REASON: %s, tokens=%d\n", stop_reason.c_str(), tokens_generated);

    return result;
}
