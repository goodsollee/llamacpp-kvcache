/*
 * llmengine_c_api.cc — thin C-ABI shim around LLMEngine.
 *
 * Purpose: let a single Python process (the KVzip venv) drive the repo's
 * llama.cpp engine via ctypes, so it can prefill a context and write a
 * KVzip-masked SPRV file using the SAME C++ writer the WebRTC client loads.
 * This avoids any SPRV format drift between generation and consumption.
 *
 * All functions delegate to existing LLMEngine public methods — no new
 * inference logic lives here.
 *
 * Built as shared_library("llmengine_c") -> libllmengine_c.so
 */

#include "third_party/llamacpp-kvcache/LLMEngine.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// The WebRTC build compiles with -fvisibility=hidden, which would strip these
// symbols from the dynamic table. Force default visibility so ctypes can find
// them via dlsym.
#define LLME_API __attribute__((visibility("default")))

extern "C" {

// --- lifecycle ---------------------------------------------------------

LLME_API void* llme_create() {
    return reinterpret_cast<void*>(new LLMEngine());
}

LLME_API void llme_destroy(void* eng) {
    delete reinterpret_cast<LLMEngine*>(eng);
}

// Returns 1 on success, 0 on failure.
LLME_API int llme_load(void* eng, const char* model_path, int n_ctx,
              int n_gpu_layers, int verbose) {
    auto* e = reinterpret_cast<LLMEngine*>(eng);
    e->set_verbose(verbose != 0);
    LLMEngineParams params;
    params.n_ctx = n_ctx;
    params.n_batch = 2048;
    params.n_gpu_layers = n_gpu_layers;
    return e->load_model(model_path, params) ? 1 : 0;
}

LLME_API void llme_clear(void* eng) {
    reinterpret_cast<LLMEngine*>(eng)->clear_state();
}

// --- model info --------------------------------------------------------

LLME_API int llme_n_layers(void* eng) {
    return reinterpret_cast<LLMEngine*>(eng)->n_layers();
}

LLME_API int llme_n_ctx_used(void* eng) {
    return reinterpret_cast<LLMEngine*>(eng)->n_ctx_used();
}

// --- prefill + full KV save -------------------------------------------

// Prefill `text` (add_bos=true inside save_kvcache) AND write the full
// llama.cpp state to `full_path`. Leaves ctx_ populated so a subsequent
// llme_save_sparse() reads the same KV. Returns 1/0.
LLME_API int llme_save_full(void* eng, const char* text, const char* full_path) {
    auto* e = reinterpret_cast<LLMEngine*>(eng);
    return e->save_kvcache(std::string(text), std::string(full_path)) ? 1 : 0;
}

// --- KVzip-masked sparse SPRV save ------------------------------------

// Write an SPRV file from the CURRENT ctx state using per-layer kept
// positions supplied as a flat layout:
//   counts[l]            = number of kept positions for layer l   (len n_layers)
//   positions_flat       = concatenation of each layer's positions,
//                          layer l occupying positions_flat[off_l : off_l+counts[l]]
// Must be called after llme_save_full() (or any prefill) on the same ctx.
// Returns 1/0.
LLME_API int llme_save_sparse(void* eng, const char* sprv_path,
                     const int32_t* counts, const uint32_t* positions_flat,
                     int n_layers) {
    auto* e = reinterpret_cast<LLMEngine*>(eng);
    std::vector<std::vector<uint32_t>> mask;
    mask.reserve(n_layers);
    size_t off = 0;
    for (int l = 0; l < n_layers; ++l) {
        int c = counts[l];
        std::vector<uint32_t> layer;
        layer.reserve(c > 0 ? c : 0);
        for (int i = 0; i < c; ++i) {
            layer.push_back(positions_flat[off + i]);
        }
        off += (c > 0 ? c : 0);
        mask.push_back(std::move(layer));
    }
    return e->save_sparse_kvcache(std::string(sprv_path), mask) ? 1 : 0;
}

// --- optional: sanity decode (Phase 4 verification) -------------------

// Continue generation from current ctx for n_predict tokens; copies up to
// out_len-1 bytes of the response into out (NUL-terminated). Returns the
// number of bytes written (excluding NUL), or -1 on error.
LLME_API int llme_decode(void* eng, const char* prompt, int n_predict,
                char* out, int out_len) {
    auto* e = reinterpret_cast<LLMEngine*>(eng);
    std::string r = e->decode(std::string(prompt), n_predict);
    if (!out || out_len <= 0) return (int)r.size();
    int n = (int)r.size();
    if (n > out_len - 1) n = out_len - 1;
    memcpy(out, r.data(), n);
    out[n] = '\0';
    return n;
}

// Load an SPRV file into ctx (for verification). Returns 1/0.
LLME_API int llme_load_sparse(void* eng, const char* sprv_path) {
    auto* e = reinterpret_cast<LLMEngine*>(eng);
    return e->load_sparse_kvcache_from_file(std::string(sprv_path)) ? 1 : 0;
}

}  // extern "C"
