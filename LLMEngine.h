#ifndef LLMENGINE_H
#define LLMENGINE_H

// Use pure llama.h C API (avoid common.h for ABI compatibility with CUDA build)
#include "llama.h"

#include <string>
#include <vector>
#include <cstdint>
#include <functional>

// Callback type for streaming token generation
// Parameters: token string, token index (0-based), is_final (true when generation complete)
using TokenCallback = std::function<void(const std::string& token, int token_idx, bool is_final)>;

// Configuration parameters for model loading
struct LLMEngineParams {
    int32_t n_ctx = 4096;       // Context size
    int32_t n_batch = 2048;     // Batch size
    int32_t n_gpu_layers = -1;  // GPU layers (-1 = auto from env LLAMA_GPU_LAYERS, 0 = CPU only)
    int32_t n_threads = 4;      // CPU threads
    bool use_mmap = true;       // Memory map model
    bool use_mlock = false;     // Lock model in memory
};

class LLMEngine {
public:
    LLMEngine();
    ~LLMEngine();

    // Load model (uses LLMEngineParams instead of common_params)
    bool load_model(const std::string & model_path, const LLMEngineParams & params = LLMEngineParams{});

    // Save KV cache
    bool save_kvcache(const std::string & prompt, const std::string & output_path);

    // Load KV cache from file
    bool load_kvcache_from_file(const std::string & state_path);

    // Load KV cache from buffer
    bool load_kvcache_from_buffer(const std::vector<uint8_t> & state_data);

    // Decode (prompt processing + generation or continue from KV cache)
    std::string decode(const std::string & prompt, int n_predict, uint32_t seed = 1234);

    // Streaming decode - calls callback for each token as it's generated
    // callback: called with (token_str, token_idx, is_final) for each token
    // Returns: complete generated text (same as non-streaming version)
    std::string decode_streaming(const std::string & prompt, int n_predict,
                                 TokenCallback callback, uint32_t seed = 1234);

    // Save sparse KV cache (per-layer pruned)
    bool save_sparse_kvcache(const std::string & output_path,
                             const std::vector<std::vector<uint32_t>> & per_layer_kept_positions);

    // Load sparse KV cache from file
    bool load_sparse_kvcache_from_file(const std::string & state_path);

    // Load sparse KV cache from buffer
    bool load_sparse_kvcache_from_buffer(const std::vector<uint8_t> & data);

    // Check if model is loaded
    bool is_loaded() const { return model_ != nullptr && ctx_ != nullptr; }

    // Model info accessors
    int32_t n_layers() const;
    int32_t n_ctx_used() const { return (int32_t)n_past_; }

    // Clear KV cache and context state (for independent processing)
    void clear_state();

    // Set verbose mode
    void set_verbose(bool verbose) { verbose_ = verbose; }

private:
    // Helper functions (replacing common.h helpers)
    std::vector<llama_token> tokenize(const std::string & text, bool add_bos);
    std::string token_to_piece(llama_token token);
    void batch_clear(llama_batch & batch);
    void batch_add(llama_batch & batch, llama_token token, llama_pos pos, bool logits);

    llama_model * model_;
    llama_context * ctx_;
    llama_context_params ctx_params_;  // Saved for context recreation in clear_state

    size_t n_past_;  // Last processed token count
    bool verbose_;
};

#endif // LLMENGINE_H
