#include "LLMEngine.h"

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <set>
#include <unordered_map>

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

    ctx_params.type_k = GGML_TYPE_F16;  // INT8
    ctx_params.type_v = GGML_TYPE_F16;  // INT8

    // Save params for context recreation in clear_state()
    ctx_params_ = ctx_params;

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

    // GPU warm-up: force compilation/caching of prefill + decode Metal/CUDA kernels now,
    // so the very first real HAFS flow does not pay a ~30s one-time JIT cost.
    auto warmup_start = std::chrono::high_resolution_clock::now();
    const llama_vocab * vocab = llama_model_get_vocab(model_);
    llama_token bos = llama_vocab_bos(vocab);
    if (bos == LLAMA_TOKEN_NULL) bos = 1;  // sane fallback

    llama_batch wbatch = llama_batch_init(1, 0, 1);
    batch_add(wbatch, bos, 0, /*logits=*/true);
    if (llama_decode(ctx_, wbatch) == 0) {
        // Force autoregressive-decode kernels to compile as well (distinct from prefill)
        auto sparams = llama_sampler_chain_default_params();
        llama_sampler * wsmpl = llama_sampler_chain_init(sparams);
        llama_sampler_chain_add(wsmpl, llama_sampler_init_dist(0));
        for (int i = 0; i < 3; i++) {
            llama_token t = llama_sampler_sample(wsmpl, ctx_, -1);
            batch_clear(wbatch);
            batch_add(wbatch, t, 1 + i, /*logits=*/true);
            if (llama_decode(ctx_, wbatch) != 0) break;
        }
        llama_sampler_free(wsmpl);
    }
    llama_batch_free(wbatch);
    llama_synchronize(ctx_);

    // Discard warm-up state so the first real flow starts from a pristine ctx
    llama_memory_clear(llama_get_memory(ctx_), true);
    llama_kv_cache_clear_layer_valid(ctx_);
    llama_synchronize(ctx_);

    auto warmup_end = std::chrono::high_resolution_clock::now();
    auto warmup_ms = std::chrono::duration_cast<std::chrono::milliseconds>(warmup_end - warmup_start).count();
    fprintf(stderr, "[LLMEngine] GPU warm-up complete (%lld ms)\n", (long long)warmup_ms);

    // Sparse-path warm-up: the BOS warm-up above only exercises the dense
    // attention kernel. The V23 sparse decode path (set_layer_valid +
    // masked attention) uses a distinct Metal/CUDA pipeline that stays
    // cold until first SPRV flow — observed as a 15–34s stall on one flow
    // per process on MacBook(Metal)/Jetson(CUDA). Pre-compile it now with
    // a synthetic prefill + layer_valid mask + few generated tokens.
    {
        auto sp_start = std::chrono::high_resolution_clock::now();
        const int32_t n_warm = 256;
        const int32_t n_batch_ctx = (int32_t)llama_n_batch(ctx_);
        const int32_t chunk = n_batch_ctx < n_warm ? n_batch_ctx : n_warm;
        llama_batch sbatch = llama_batch_init(chunk, 0, 1);

        llama_token bos_s = llama_vocab_bos(vocab);
        if (bos_s == LLAMA_TOKEN_NULL) bos_s = 1;

        bool sp_ok = true;
        for (int32_t pos = 0; pos < n_warm && sp_ok; pos += chunk) {
            batch_clear(sbatch);
            int32_t this_chunk = chunk < (n_warm - pos) ? chunk : (n_warm - pos);
            for (int32_t i = 0; i < this_chunk; i++) {
                llama_token t = (pos == 0 && i == 0)
                                    ? bos_s
                                    : (llama_token)(2 + (i % 32));
                bool want_logits = (pos + i == n_warm - 1);
                batch_add(sbatch, t, pos + i, want_logits);
            }
            if (llama_decode(ctx_, sbatch) != 0) {
                sp_ok = false;
                fprintf(stderr,
                        "[LLMEngine] sparse warm-up prefill failed at pos=%d\n",
                        pos);
                break;
            }
        }
        llama_batch_free(sbatch);

        if (sp_ok) {
            // Synthetic validity mask: keep every other cell on every layer.
            // Realistic-enough sparsity to trigger the masked-attention kernel.
            const int32_t n_layers = llama_model_n_layer(model_);
            const uint32_t n_cells_total = (uint32_t)n_warm;
            std::vector<uint32_t> valid_cells;
            valid_cells.reserve(n_cells_total / 2);
            for (uint32_t c = 0; c < n_cells_total; c += 2) {
                valid_cells.push_back(c);
            }
            for (int32_t l = 0; l < n_layers; l++) {
                llama_kv_cache_set_layer_valid(ctx_, l, valid_cells.data(),
                                               (uint32_t)valid_cells.size(),
                                               n_cells_total);
            }
            llama_synchronize(ctx_);

            llama_batch dbatch = llama_batch_init(1, 0, 1);
            auto sp_sparams = llama_sampler_chain_default_params();
            llama_sampler * sp_smpl = llama_sampler_chain_init(sp_sparams);
            llama_sampler_chain_add(sp_smpl, llama_sampler_init_dist(0));
            for (int i = 0; i < 3; i++) {
                llama_token t = llama_sampler_sample(sp_smpl, ctx_, -1);
                batch_clear(dbatch);
                batch_add(dbatch, t, n_warm + i, /*logits=*/true);
                if (llama_decode(ctx_, dbatch) != 0) break;
            }
            llama_sampler_free(sp_smpl);
            llama_batch_free(dbatch);
            llama_synchronize(ctx_);
        }

        llama_memory_clear(llama_get_memory(ctx_), true);
        llama_kv_cache_clear_layer_valid(ctx_);
        llama_synchronize(ctx_);

        auto sp_end = std::chrono::high_resolution_clock::now();
        auto sp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                         sp_end - sp_start)
                         .count();
        fprintf(stderr,
                "[LLMEngine] Sparse warm-up complete (%lld ms, n_warm=%d, %s)\n",
                (long long)sp_ms, n_warm, sp_ok ? "ok" : "partial");
    }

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

int32_t LLMEngine::n_layers() const {
    return model_ ? llama_model_n_layer(model_) : 0;
}

void LLMEngine::clear_state() {
    if (!is_loaded()) {
        fprintf(stderr, "[LLMEngine] Warning: Model not loaded, nothing to clear\n");
        return;
    }

    // (가) Full context re-init: destroy + recreate ctx to guarantee a pristine
    // state (logits buffer, position counters, compute-graph cache, layer_valid
    // masks — everything). llama_memory_clear + clear_layer_valid alone leave
    // residue that pollutes subsequent sparse KV loads across flows.
    auto reinit_start = std::chrono::high_resolution_clock::now();
    if (ctx_) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    ctx_ = llama_init_from_model(model_, ctx_params_);
    if (!ctx_) {
        fprintf(stderr, "[LLMEngine] FATAL: ctx re-init failed in clear_state\n");
        n_past_ = 0;
        return;
    }
    auto reinit_end = std::chrono::high_resolution_clock::now();
    auto reinit_us = std::chrono::duration_cast<std::chrono::microseconds>(reinit_end - reinit_start).count();

    // (나) Verify emptiness — if any of these show non-pristine state after a
    // fresh ctx, we have a bigger llama.cpp problem.
    llama_pos pos_after = llama_memory_seq_pos_max(llama_get_memory(ctx_), 0);
    size_t state_sz_after = llama_state_get_size(ctx_);
    bool layer_valid_after = llama_kv_cache_has_layer_valid(ctx_);

    // Force GPU to settle before the next load races in
    llama_synchronize(ctx_);

    // Reset internal position counter
    n_past_ = 0;

    if (verbose_) {
        fprintf(stderr, "[LLMEngine] clear_state: ctx reinit %.2f ms, pos_max=%d, state_size=%zu, layer_valid=%d\n",
                reinit_us / 1000.0, (int)pos_after, state_sz_after, (int)layer_valid_after);
    }
}

// --- Sparse KV cache I/O (per-layer pruned) ---
// Uses only the llama C API to avoid ABI issues (libstdc++ vs libc++)

static const uint32_t SPRV_MAGIC   = 0x53505256;  // "SPRV"
static const uint32_t SPRV_VERSION = 1;

namespace {

// Buffer reader helper — no exceptions (WebRTC uses -fno-exceptions)
struct BufReader {
    const uint8_t * data;
    size_t total;
    size_t off;
    bool err;

    BufReader(const uint8_t * d, size_t s) : data(d), total(s), off(0), err(false) {}

    template<typename T> T read_val() {
        T v{};
        if (off + sizeof(T) > total) { err = true; return v; }
        memcpy(&v, data + off, sizeof(T));
        off += sizeof(T);
        return v;
    }

    const uint8_t * read_bytes(size_t n) {
        if (off + n > total) { err = true; return nullptr; }
        const uint8_t * p = data + off;
        off += n;
        return p;
    }
};

// Buffer writer helper
struct BufWriter {
    std::vector<uint8_t> & buf;
    BufWriter(std::vector<uint8_t> & b) : buf(b) {}

    template<typename T> void write_val(T v) {
        const uint8_t * p = (const uint8_t *)&v;
        buf.insert(buf.end(), p, p + sizeof(T));
    }

    void write_bytes(const uint8_t * src, size_t n) {
        buf.insert(buf.end(), src, src + n);
    }
};

// Parse the per-sequence state buffer format from llama_state_seq_get_data
struct SeqKVState {
    uint32_t cell_count;
    std::vector<int32_t> positions;   // cell positions
    uint32_t v_trans;
    uint32_t n_layer;

    struct LayerK {
        int32_t  k_type;
        uint64_t k_row_size;
        const uint8_t * k_data;       // points into the original buffer
    };

    struct LayerVNormal {
        int32_t  v_type;
        uint64_t v_row_size;
        const uint8_t * v_data;
    };

    struct LayerVTrans {
        int32_t  v_type;
        uint32_t v_size_el;
        uint32_t n_embd_v_gqa;
        const uint8_t * v_data;
    };

    std::vector<LayerK> k_layers;
    std::vector<LayerVNormal> v_layers;      // only if !v_trans
    std::vector<LayerVTrans> vt_layers;      // only if v_trans

    // position -> cell index mapping
    std::unordered_map<int32_t, uint32_t> pos_to_cell;

    bool parse(const uint8_t * data, size_t size) {
        BufReader r(data, size);

        uint32_t n_stream = r.read_val<uint32_t>();
        if (r.err || n_stream != 1) return false;

        cell_count = r.read_val<uint32_t>();
        if (r.err) return false;

        // Read cell metadata
        positions.resize(cell_count);
        for (uint32_t i = 0; i < cell_count; i++) {
            positions[i] = r.read_val<int32_t>();
            uint32_t n_seq_id = r.read_val<uint32_t>();
            for (uint32_t j = 0; j < n_seq_id; j++) {
                r.read_val<int32_t>();  // seq_id, discard
            }
            if (r.err) return false;
            pos_to_cell[positions[i]] = i;
        }

        v_trans = r.read_val<uint32_t>();
        n_layer = r.read_val<uint32_t>();
        if (r.err) return false;

        // Read K data for all layers
        k_layers.resize(n_layer);
        for (uint32_t l = 0; l < n_layer; l++) {
            k_layers[l].k_type = r.read_val<int32_t>();
            k_layers[l].k_row_size = r.read_val<uint64_t>();
            size_t total_k = cell_count * k_layers[l].k_row_size;
            k_layers[l].k_data = r.read_bytes(total_k);
            if (r.err) return false;
        }

        // Read V data for all layers
        if (!v_trans) {
            v_layers.resize(n_layer);
            for (uint32_t l = 0; l < n_layer; l++) {
                v_layers[l].v_type = r.read_val<int32_t>();
                v_layers[l].v_row_size = r.read_val<uint64_t>();
                size_t total_v = cell_count * v_layers[l].v_row_size;
                v_layers[l].v_data = r.read_bytes(total_v);
                if (r.err) return false;
            }
        } else {
            vt_layers.resize(n_layer);
            for (uint32_t l = 0; l < n_layer; l++) {
                vt_layers[l].v_type = r.read_val<int32_t>();
                vt_layers[l].v_size_el = r.read_val<uint32_t>();
                vt_layers[l].n_embd_v_gqa = r.read_val<uint32_t>();
                size_t total_v = cell_count * vt_layers[l].n_embd_v_gqa * vt_layers[l].v_size_el;
                vt_layers[l].v_data = r.read_bytes(total_v);
                if (r.err) return false;
            }
        }

        return true;
    }
};

} // anonymous namespace

bool LLMEngine::save_sparse_kvcache(const std::string & output_path,
                                     const std::vector<std::vector<uint32_t>> & per_layer_kept_positions) {
    if (!is_loaded()) {
        fprintf(stderr, "[LLMEngine] Error: Model not loaded\n");
        return false;
    }

    auto start = std::chrono::high_resolution_clock::now();

    // Step 1: Get full seq-0 state via C API
    const size_t seq_size = llama_state_seq_get_size(ctx_, 0);
    std::vector<uint8_t> seq_buf(seq_size);
    const size_t written = llama_state_seq_get_data(ctx_, seq_buf.data(), seq_buf.size(), 0);
    if (written == 0) {
        fprintf(stderr, "[LLMEngine] Error: failed to get seq state\n");
        return false;
    }
    seq_buf.resize(written);

    // Step 2: Parse the seq state buffer
    SeqKVState state;
    if (!state.parse(seq_buf.data(), seq_buf.size())) {
        fprintf(stderr, "[LLMEngine] Error: failed to parse seq state buffer\n");
        return false;
    }

    const uint32_t n_layers = state.n_layer;
    if (per_layer_kept_positions.size() != n_layers) {
        fprintf(stderr, "[LLMEngine] Error: per_layer_kept_positions has %zu layers, expected %u\n",
                per_layer_kept_positions.size(), n_layers);
        return false;
    }

    // Step 3: Write SPRV format
    std::vector<uint8_t> out;
    BufWriter w(out);

    w.write_val<uint32_t>(SPRV_MAGIC);
    w.write_val<uint32_t>(SPRV_VERSION);
    w.write_val<uint32_t>(n_layers);
    w.write_val<uint32_t>(state.cell_count);  // original_n_cells
    w.write_val<uint32_t>(state.v_trans);

    for (uint32_t l = 0; l < n_layers; l++) {
        std::vector<uint32_t> kept = per_layer_kept_positions[l];
        std::sort(kept.begin(), kept.end());
        uint32_t n_kept = kept.size();

        w.write_val<uint32_t>(n_kept);
        for (uint32_t pos : kept) {
            w.write_val<uint32_t>(pos);
        }

        // K data
        auto & kl = state.k_layers[l];
        w.write_val<int32_t>(kl.k_type);
        w.write_val<uint64_t>(kl.k_row_size);
        for (uint32_t pos : kept) {
            auto it = state.pos_to_cell.find((int32_t)pos);
            if (it == state.pos_to_cell.end()) {
                fprintf(stderr, "[LLMEngine] Error: position %u not found in KV cache\n", pos);
                return false;
            }
            uint32_t ci = it->second;
            w.write_bytes(kl.k_data + ci * kl.k_row_size, kl.k_row_size);
        }

        // V data
        if (!state.v_trans) {
            auto & vl = state.v_layers[l];
            w.write_val<int32_t>(vl.v_type);
            w.write_val<uint64_t>(vl.v_row_size);
            for (uint32_t pos : kept) {
                uint32_t ci = state.pos_to_cell[(int32_t)pos];
                w.write_bytes(vl.v_data + ci * vl.v_row_size, vl.v_row_size);
            }
        } else {
            auto & vl = state.vt_layers[l];
            w.write_val<int32_t>(vl.v_type);
            w.write_val<uint32_t>(vl.v_size_el);
            w.write_val<uint32_t>(vl.n_embd_v_gqa);
            for (uint32_t pos : kept) {
                uint32_t ci = state.pos_to_cell[(int32_t)pos];
                // Write all embedding dims for this cell
                for (uint32_t j = 0; j < vl.n_embd_v_gqa; j++) {
                    size_t src_off = (ci + j * state.cell_count) * vl.v_size_el;
                    w.write_bytes(vl.v_data + src_off, vl.v_size_el);
                }
            }
        }
    }

    // Write to file
    FILE * fp = fopen(output_path.c_str(), "wb");
    if (!fp) {
        fprintf(stderr, "[LLMEngine] Error: failed to open %s for writing\n", output_path.c_str());
        return false;
    }
    fwrite(out.data(), 1, out.size(), fp);
    fclose(fp);

    auto end = std::chrono::high_resolution_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

    if (verbose_) {
        fprintf(stderr, "[LLMEngine] Sparse KV saved: %zu bytes (full: %zu, %.1f%%), %.2f ms, %s\n",
                out.size(), seq_buf.size(), out.size() * 100.0 / seq_buf.size(),
                elapsed / 1000.0, output_path.c_str());
    }

    return true;
}

bool LLMEngine::load_sparse_kvcache_from_file(const std::string & state_path) {
    if (!is_loaded()) {
        fprintf(stderr, "[LLMEngine] Error: Model not loaded\n");
        return false;
    }

    FILE * fp = fopen(state_path.c_str(), "rb");
    if (!fp) {
        fprintf(stderr, "[LLMEngine] Error: failed to open %s\n", state_path.c_str());
        return false;
    }
    fseek(fp, 0, SEEK_END);
    std::vector<uint8_t> data(ftell(fp));
    fseek(fp, 0, SEEK_SET);
    const size_t nread = fread(data.data(), 1, data.size(), fp);
    fclose(fp);

    if (nread != data.size()) {
        fprintf(stderr, "[LLMEngine] Error: short read (expected %zu, got %zu)\n", data.size(), nread);
        return false;
    }

    return load_sparse_kvcache_from_buffer(data);
}

bool LLMEngine::load_sparse_kvcache_from_buffer(const std::vector<uint8_t> & data) {
    if (!is_loaded()) {
        fprintf(stderr, "[LLMEngine] Error: Model not loaded\n");
        return false;
    }

    auto start = std::chrono::high_resolution_clock::now();

    BufReader r(data.data(), data.size());

    // Parse SPRV header
    uint32_t magic = r.read_val<uint32_t>();
    uint32_t version = r.read_val<uint32_t>();
    uint32_t n_layers = r.read_val<uint32_t>();
    uint32_t original_n_cells = r.read_val<uint32_t>();
    uint32_t v_trans = r.read_val<uint32_t>();

    if (r.err || magic != SPRV_MAGIC || version != SPRV_VERSION) {
        fprintf(stderr, "[LLMEngine] Error: invalid SPRV header (magic=0x%X, version=%u)\n", magic, version);
        return false;
    }

    if (verbose_) {
        fprintf(stderr, "[LLMEngine] SPRV: %u layers, %u original cells, v_trans=%u\n",
                n_layers, original_n_cells, v_trans);
    }

    // Read per-layer data and compute cross-layer union
    struct LayerData {
        std::vector<uint32_t> kept_positions;
        int32_t  k_type;
        uint64_t k_row_size;
        const uint8_t * k_data;
        int32_t  v_type;
        uint64_t v_row_size;    // non-transposed
        uint32_t v_size_el;     // transposed
        uint32_t n_embd_v_gqa;  // transposed
        const uint8_t * v_data;
    };

    std::vector<LayerData> layers(n_layers);
    std::set<uint32_t> union_set;

    for (uint32_t l = 0; l < n_layers; l++) {
        uint32_t n_kept = r.read_val<uint32_t>();
        if (r.err) return false;

        layers[l].kept_positions.resize(n_kept);
        for (uint32_t i = 0; i < n_kept; i++) {
            layers[l].kept_positions[i] = r.read_val<uint32_t>();
            union_set.insert(layers[l].kept_positions[i]);
        }
        if (r.err) return false;

        // K data
        layers[l].k_type = r.read_val<int32_t>();
        layers[l].k_row_size = r.read_val<uint64_t>();
        layers[l].k_data = r.read_bytes(n_kept * layers[l].k_row_size);
        if (r.err) return false;

        // V data
        layers[l].v_type = r.read_val<int32_t>();
        if (!v_trans) {
            layers[l].v_row_size = r.read_val<uint64_t>();
            layers[l].v_data = r.read_bytes(n_kept * layers[l].v_row_size);
        } else {
            layers[l].v_size_el = r.read_val<uint32_t>();
            layers[l].n_embd_v_gqa = r.read_val<uint32_t>();
            size_t total_v = n_kept * layers[l].n_embd_v_gqa * layers[l].v_size_el;
            layers[l].v_data = r.read_bytes(total_v);
        }
        if (r.err) return false;
    }

    // Build union positions → cell index mapping
    std::vector<uint32_t> union_positions(union_set.begin(), union_set.end());
    std::sort(union_positions.begin(), union_positions.end());
    uint32_t n_union = union_positions.size();

    std::unordered_map<uint32_t, uint32_t> pos_to_union_cell;
    for (uint32_t i = 0; i < n_union; i++) {
        pos_to_union_cell[union_positions[i]] = i;
    }

    if (verbose_) {
        fprintf(stderr, "[LLMEngine] Sparse KV union: %u cells (original: %u, ratio: %.1f%%)\n",
                n_union, original_n_cells, n_union * 100.0 / original_n_cells);
    }

    // Construct a standard seq state buffer with union cells
    // Format: n_stream(1) + cell_count + meta + v_trans + n_layer + K data + V data
    // Pre-allocate to avoid excessive reallocs (rough estimate: 2 * data.size())
    std::vector<uint8_t> seq_buf;
    seq_buf.reserve(data.size() * 2);
    BufWriter w(seq_buf);

    // Header
    w.write_val<uint32_t>(1);       // n_stream
    w.write_val<uint32_t>(n_union); // cell_count

    // Cell metadata: each cell gets its position + seq_id=0
    for (uint32_t i = 0; i < n_union; i++) {
        w.write_val<int32_t>((int32_t)union_positions[i]);  // pos
        w.write_val<uint32_t>(1);    // n_seq_id
        w.write_val<int32_t>(0);     // seq_id = 0
    }

    // Data header
    w.write_val<uint32_t>(v_trans);
    w.write_val<uint32_t>(n_layers);

    // K data for all layers — union-sized, zero-filled for missing positions
    for (uint32_t l = 0; l < n_layers; l++) {
        auto & ld = layers[l];
        w.write_val<int32_t>(ld.k_type);
        w.write_val<uint64_t>(ld.k_row_size);

        // Build per-layer kept position → sparse index mapping
        std::unordered_map<uint32_t, uint32_t> kept_idx;
        for (uint32_t ki = 0; ki < ld.kept_positions.size(); ki++) {
            kept_idx[ld.kept_positions[ki]] = ki;
        }

        // Write K rows for each union cell
        std::vector<uint8_t> zero_row(ld.k_row_size, 0);
        for (uint32_t i = 0; i < n_union; i++) {
            uint32_t pos = union_positions[i];
            auto it = kept_idx.find(pos);
            if (it != kept_idx.end()) {
                w.write_bytes(ld.k_data + it->second * ld.k_row_size, ld.k_row_size);
            } else {
                w.write_bytes(zero_row.data(), ld.k_row_size);
            }
        }
    }

    // V data for all layers
    if (!v_trans) {
        for (uint32_t l = 0; l < n_layers; l++) {
            auto & ld = layers[l];
            w.write_val<int32_t>(ld.v_type);
            w.write_val<uint64_t>(ld.v_row_size);

            std::unordered_map<uint32_t, uint32_t> kept_idx;
            for (uint32_t ki = 0; ki < ld.kept_positions.size(); ki++) {
                kept_idx[ld.kept_positions[ki]] = ki;
            }

            std::vector<uint8_t> zero_row(ld.v_row_size, 0);
            for (uint32_t i = 0; i < n_union; i++) {
                uint32_t pos = union_positions[i];
                auto it = kept_idx.find(pos);
                if (it != kept_idx.end()) {
                    w.write_bytes(ld.v_data + it->second * ld.v_row_size, ld.v_row_size);
                } else {
                    w.write_bytes(zero_row.data(), ld.v_row_size);
                }
            }
        }
    } else {
        for (uint32_t l = 0; l < n_layers; l++) {
            auto & ld = layers[l];
            w.write_val<int32_t>(ld.v_type);
            w.write_val<uint32_t>(ld.v_size_el);
            w.write_val<uint32_t>(ld.n_embd_v_gqa);

            std::unordered_map<uint32_t, uint32_t> kept_idx;
            for (uint32_t ki = 0; ki < ld.kept_positions.size(); ki++) {
                kept_idx[ld.kept_positions[ki]] = ki;
            }

            uint32_t n_kept = ld.kept_positions.size();
            std::vector<uint8_t> zero_el(ld.v_size_el, 0);

            // Transposed V layout: for each embedding dim j, n_union elements
            for (uint32_t j = 0; j < ld.n_embd_v_gqa; j++) {
                for (uint32_t i = 0; i < n_union; i++) {
                    uint32_t pos = union_positions[i];
                    auto it = kept_idx.find(pos);
                    if (it != kept_idx.end()) {
                        // Source: sparse data is stored as [n_kept cells][n_embd_v_gqa dims]
                        // for each kept cell ki, the j-th dim is at offset (ki * n_embd_v_gqa + j) * v_size_el
                        size_t src_off = (it->second * ld.n_embd_v_gqa + j) * ld.v_size_el;
                        w.write_bytes(ld.v_data + src_off, ld.v_size_el);
                    } else {
                        w.write_bytes(zero_el.data(), ld.v_size_el);
                    }
                }
            }
        }
    }

    // Clear ALL state before loading: KV cells + layer validity masks
    llama_memory_clear(llama_get_memory(ctx_), true);
    llama_kv_cache_clear_layer_valid(ctx_);

    fprintf(stderr, "state_read_meta: head_cur = 0, head = 0, cell_count = %u, dest_seq_id = 0\n", n_union);

    // Load the constructed state buffer via C API
    size_t loaded = llama_state_seq_set_data(ctx_, seq_buf.data(), seq_buf.size(), 0);
    if (loaded == 0) {
        fprintf(stderr, "[LLMEngine] Error: llama_state_seq_set_data failed\n");
        return false;
    }

    // Set per-layer validity masks via C API
    for (uint32_t l = 0; l < n_layers; l++) {
        // Convert kept positions to cell indices in the union layout
        std::vector<uint32_t> valid_cells;
        for (uint32_t pos : layers[l].kept_positions) {
            auto it = pos_to_union_cell.find(pos);
            if (it != pos_to_union_cell.end()) {
                valid_cells.push_back(it->second);
            }
        }
        llama_kv_cache_set_layer_valid(ctx_, l, valid_cells.data(), valid_cells.size(), n_union);
    }

    // Force GPU upload of KV data + layer_valid masks to complete before any decode
    // Prevents race where the next flow starts decoding while this upload is still in flight
    llama_synchronize(ctx_);

    // Set n_past_ from union
    llama_pos last_pos = llama_memory_seq_pos_max(llama_get_memory(ctx_), 0);
    n_past_ = (last_pos >= 0) ? (last_pos + 1) : 0;

    auto end = std::chrono::high_resolution_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

    if (verbose_) {
        fprintf(stderr, "[LLMEngine] Sparse KV loaded: %zu bytes → %zu bytes seq state, %.2f ms, n_past=%zu, union=%u cells\n",
                data.size(), seq_buf.size(), elapsed / 1000.0, n_past_, n_union);
    }

    return true;
}

// --- Standard KV cache I/O ---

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
    if (state_data.size() >= 4) {
        uint32_t magic;
        std::memcpy(&magic, state_data.data(), sizeof(magic));
        if (magic == SPRV_MAGIC) {
            if (verbose_) fprintf(stderr, "[LLMEngine] SPRV detected, routing to sparse load\n");
            return load_sparse_kvcache_from_buffer(state_data);
        }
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

    // Update member n_past_ to reflect actual KV cache position
    n_past_ = n_past;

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

    // Force GPU to finish any prefill/KV-load work before entering generation loop
    // Covers Metal JIT / CUDA queue stabilization and prevents cross-flow pipeline races
    llama_synchronize(ctx_);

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

    // Update member n_past_ to reflect actual KV cache position
    n_past_ = n_past;

    if(verbose_) fprintf(stderr, "[LLMEngine] STOP_REASON: %s, tokens=%d\n", stop_reason.c_str(), tokens_generated);

    return result;
}
