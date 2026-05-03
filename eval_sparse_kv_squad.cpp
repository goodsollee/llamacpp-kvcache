/**
 * eval_sparse_kv_squad.cpp — SQuAD evaluation with sparse KV cache
 *
 * Modes:
 *   pilot  — Tokenize prefill_text.txt and print token count (for HF alignment check)
 *   full   — Full KV baseline: prefill → generate → save answer
 *   sparse — Sparse KV: prefill → apply mask → sparse save → load → generate → save answer
 *
 * Usage:
 *   ninja -C out/ReleaseLlama eval_sparse_kv_squad
 *
 *   # Pilot test
 *   ./out/ReleaseLlama/eval_sparse_kv_squad \
 *     --model models/qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf \
 *     --data-dir /tmp/v23_pilot --mode pilot
 *
 *   # Full baseline
 *   ./out/ReleaseLlama/eval_sparse_kv_squad \
 *     --model models/qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf \
 *     --data-dir v23_workspace/squad_eval/ --n-predict 50 --mode full
 *
 *   # Sparse evaluation
 *   ./out/ReleaseLlama/eval_sparse_kv_squad \
 *     --model models/qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf \
 *     --data-dir v23_workspace/squad_eval/ --n-predict 50 --mode sparse --ratio 0.3
 */

#include "LLMEngine.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <dirent.h>
#include <sys/stat.h>
#include <fstream>
#include <sstream>
#include <chrono>

// ============================================================================
// File I/O helpers (plain text, no JSON)
// ============================================================================

static std::string read_file(const std::string & path) {
    std::ifstream f(path);
    if (!f.is_open()) {
        fprintf(stderr, "[eval] Error: cannot open %s\n", path.c_str());
        return "";
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static bool write_file(const std::string & path, const std::string & content) {
    std::ofstream f(path);
    if (!f.is_open()) {
        fprintf(stderr, "[eval] Error: cannot write %s\n", path.c_str());
        return false;
    }
    f << content;
    return true;
}

// ============================================================================
// Mask file parser
// ============================================================================

/**
 * Parse mask_r{ratio}.txt:
 *   Line 0: "n_layers total_prefill_len"
 *   Line l: "n_kept pos0 pos1 pos2 ..."
 *
 * Returns per_layer_kept_positions[layer] = sorted positions (0-indexed, absolute)
 */
static std::vector<std::vector<uint32_t>> read_mask_txt(const std::string & path) {
    std::ifstream f(path);
    if (!f.is_open()) {
        fprintf(stderr, "[eval] Error: cannot open mask file %s\n", path.c_str());
        return {};
    }

    uint32_t n_layers, total_prefill_len;
    f >> n_layers >> total_prefill_len;

    std::vector<std::vector<uint32_t>> mask(n_layers);
    for (uint32_t l = 0; l < n_layers; l++) {
        uint32_t n_kept;
        f >> n_kept;
        mask[l].resize(n_kept);
        for (uint32_t i = 0; i < n_kept; i++) {
            f >> mask[l][i];
        }
    }

    if (f.fail()) {
        fprintf(stderr, "[eval] Error: failed to parse mask file %s\n", path.c_str());
        return {};
    }

    return mask;
}

// ============================================================================
// Directory listing helper
// ============================================================================

static std::vector<std::string> list_sample_dirs(const std::string & data_dir) {
    std::vector<std::string> dirs;
    DIR * d = opendir(data_dir.c_str());
    if (!d) {
        fprintf(stderr, "[eval] Error: cannot open directory %s\n", data_dir.c_str());
        return dirs;
    }

    struct dirent * entry;
    while ((entry = readdir(d)) != nullptr) {
        std::string name = entry->d_name;
        // Match "sample_XXX" directories
        if (name.find("sample_") == 0) {
            std::string full_path = data_dir;
            if (full_path.back() != '/') full_path += '/';
            full_path += name;

            struct stat st;
            if (stat(full_path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
                dirs.push_back(full_path);
            }
        }
    }
    closedir(d);

    std::sort(dirs.begin(), dirs.end());
    return dirs;
}

// ============================================================================
// Argument parser
// ============================================================================

struct Args {
    std::string model_path;
    std::string data_dir;
    std::string mode = "full";     // pilot, full, sparse
    int n_predict = 50;
    float ratio = 0.5f;
    int bos_offset = 0;
    int n_ctx = 8192;
    int n_gpu_layers = -1;
};

static Args parse_args(int argc, char ** argv) {
    Args args;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc)       args.model_path = argv[++i];
        else if (arg == "--data-dir" && i + 1 < argc) args.data_dir = argv[++i];
        else if (arg == "--mode" && i + 1 < argc)    args.mode = argv[++i];
        else if (arg == "--n-predict" && i + 1 < argc) args.n_predict = std::atoi(argv[++i]);
        else if (arg == "--ratio" && i + 1 < argc)   args.ratio = std::atof(argv[++i]);
        else if (arg == "--bos-offset" && i + 1 < argc) args.bos_offset = std::atoi(argv[++i]);
        else if (arg == "--n-ctx" && i + 1 < argc)   args.n_ctx = std::atoi(argv[++i]);
        else if (arg == "--n-gpu-layers" && i + 1 < argc) args.n_gpu_layers = std::atoi(argv[++i]);
        else if (arg == "--help" || arg == "-h") {
            fprintf(stderr, "Usage: %s --model MODEL --data-dir DIR --mode [pilot|full|sparse]\n", argv[0]);
            fprintf(stderr, "  --model        Path to GGUF model\n");
            fprintf(stderr, "  --data-dir     Directory with sample_XXX/ subdirectories\n");
            fprintf(stderr, "  --mode         pilot|full|sparse (default: full)\n");
            fprintf(stderr, "  --n-predict    Max tokens to generate (default: 50)\n");
            fprintf(stderr, "  --ratio        Retention ratio for sparse mode (default: 0.5)\n");
            fprintf(stderr, "  --bos-offset   BOS token offset (default: 0)\n");
            fprintf(stderr, "  --n-ctx        Context size (default: 8192)\n");
            fprintf(stderr, "  --n-gpu-layers GPU layers (default: -1 = auto)\n");
            std::exit(0);
        }
        else {
            fprintf(stderr, "[eval] Unknown argument: %s\n", arg.c_str());
        }
    }
    return args;
}

// ============================================================================
// Pilot mode: tokenize and report counts
// ============================================================================

static int run_pilot(LLMEngine & engine, const Args & args) {
    std::string prefill_text = read_file(args.data_dir + "/prefill_text.txt");
    std::string query_text = read_file(args.data_dir + "/query_text.txt");

    if (prefill_text.empty()) {
        fprintf(stderr, "[PILOT] Error: prefill_text.txt is empty or missing\n");
        return 1;
    }

    // Tokenize with add_bos=true (same as decode() does when n_past=0)
    // We use decode(text, 0) which fills KV cache without generating
    engine.clear_state();
    engine.decode(prefill_text, 0);
    int prefill_tokens = engine.n_ctx_used();

    // Report via stdout (Python parses this)
    printf("PREFILL_TOKENS=%d\n", prefill_tokens);
    printf("PREFILL_CHARS=%zu\n", prefill_text.size());

    // Also tokenize query
    if (!query_text.empty()) {
        // Continue from prefill to get query token count
        int before_query = engine.n_ctx_used();
        engine.decode(query_text, 0);
        int after_query = engine.n_ctx_used();
        int query_tokens = after_query - before_query;
        printf("QUERY_TOKENS=%d\n", query_tokens);
        printf("QUERY_CHARS=%zu\n", query_text.size());
    }

    fprintf(stderr, "[PILOT] prefill_tokens=%d, prefill_chars=%zu\n",
            prefill_tokens, prefill_text.size());
    return 0;
}

// ============================================================================
// Full mode: iterate samples, prefill → generate
// ============================================================================

static int run_full(LLMEngine & engine, const Args & args) {
    auto sample_dirs = list_sample_dirs(args.data_dir);
    if (sample_dirs.empty()) {
        fprintf(stderr, "[eval] No sample directories found in %s\n", args.data_dir.c_str());
        return 1;
    }

    fprintf(stderr, "[full] Processing %zu samples, n_predict=%d\n",
            sample_dirs.size(), args.n_predict);

    int n_done = 0;
    for (const auto & sample_dir : sample_dirs) {
        std::string prefill_text = read_file(sample_dir + "/prefill_text.txt");
        std::string query_text = read_file(sample_dir + "/query_text.txt");

        if (prefill_text.empty() || query_text.empty()) {
            fprintf(stderr, "[full] Skipping %s (missing files)\n", sample_dir.c_str());
            continue;
        }

        auto t_start = std::chrono::high_resolution_clock::now();

        // Prefill (fills KV cache, returns "")
        engine.clear_state();
        engine.decode(prefill_text, 0);

        // Generate answer (continues from KV cache)
        std::string answer = engine.decode(query_text, args.n_predict);

        auto t_end = std::chrono::high_resolution_clock::now();
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();

        // Save answer
        write_file(sample_dir + "/answer_llama_full.txt", answer);

        n_done++;
        fprintf(stderr, "[full] [%d/%zu] %s done (%.1fs): %s\n",
                n_done, sample_dirs.size(), sample_dir.c_str(),
                elapsed_ms / 1000.0, answer.substr(0, 60).c_str());
    }

    fprintf(stderr, "[full] Completed %d/%zu samples\n", n_done, sample_dirs.size());
    return 0;
}

// ============================================================================
// Sparse mode: iterate samples, prefill → mask → sparse save → load → generate
// ============================================================================

static int run_sparse(LLMEngine & engine, const Args & args) {
    auto sample_dirs = list_sample_dirs(args.data_dir);
    if (sample_dirs.empty()) {
        fprintf(stderr, "[eval] No sample directories found in %s\n", args.data_dir.c_str());
        return 1;
    }

    // Build ratio string for filenames
    char ratio_str[32];
    snprintf(ratio_str, sizeof(ratio_str), "%.1f", (double)args.ratio);
    // Remove trailing zeros: "0.30" → "0.3"
    std::string rs(ratio_str);
    while (rs.size() > 1 && rs.back() == '0' && rs[rs.size()-2] != '.') {
        rs.pop_back();
    }

    fprintf(stderr, "[sparse] Processing %zu samples, ratio=%s, n_predict=%d, bos_offset=%d\n",
            sample_dirs.size(), rs.c_str(), args.n_predict, args.bos_offset);

    int n_done = 0;
    for (const auto & sample_dir : sample_dirs) {
        std::string prefill_text = read_file(sample_dir + "/prefill_text.txt");
        std::string query_text = read_file(sample_dir + "/query_text.txt");
        std::string mask_path = sample_dir + "/mask_r" + rs + ".txt";

        if (prefill_text.empty() || query_text.empty()) {
            fprintf(stderr, "[sparse] Skipping %s (missing text files)\n", sample_dir.c_str());
            continue;
        }

        // Read mask
        auto mask = read_mask_txt(mask_path);
        if (mask.empty()) {
            fprintf(stderr, "[sparse] Skipping %s (missing/invalid mask)\n", sample_dir.c_str());
            continue;
        }

        auto t_start = std::chrono::high_resolution_clock::now();

        // Prefill (fills KV cache)
        engine.clear_state();
        engine.decode(prefill_text, 0);

        // Apply BOS offset if needed
        if (args.bos_offset > 0) {
            for (auto & layer_positions : mask) {
                for (auto & pos : layer_positions) {
                    pos += args.bos_offset;
                }
                // BOS token (position 0) is always kept
                layer_positions.insert(layer_positions.begin(), 0);
            }
        }

        // Sparse save
        std::string sprv_path = sample_dir + "/sparse_r" + rs + ".sprv";
        if (!engine.save_sparse_kvcache(sprv_path, mask)) {
            fprintf(stderr, "[sparse] Error: save_sparse_kvcache failed for %s\n", sample_dir.c_str());
            continue;
        }

        // Clear and reload sparse
        engine.clear_state();
        if (!engine.load_sparse_kvcache_from_file(sprv_path)) {
            fprintf(stderr, "[sparse] Error: load_sparse_kvcache failed for %s\n", sample_dir.c_str());
            continue;
        }

        // Generate answer (continues from sparse KV cache)
        std::string answer = engine.decode(query_text, args.n_predict);

        auto t_end = std::chrono::high_resolution_clock::now();
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();

        // Save answer
        write_file(sample_dir + "/answer_llama_sparse_r" + rs + ".txt", answer);

        // Get SPRV file size for analysis
        struct stat st;
        size_t sprv_size = 0;
        if (stat(sprv_path.c_str(), &st) == 0) {
            sprv_size = st.st_size;
        }

        n_done++;
        fprintf(stderr, "[sparse] [%d/%zu] %s done (%.1fs, sprv=%zuKB): %s\n",
                n_done, sample_dirs.size(), sample_dir.c_str(),
                elapsed_ms / 1000.0, sprv_size / 1024,
                answer.substr(0, 60).c_str());
    }

    fprintf(stderr, "[sparse] Completed %d/%zu samples\n", n_done, sample_dirs.size());
    return 0;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char ** argv) {
    Args args = parse_args(argc, argv);

    if (args.model_path.empty() || args.data_dir.empty()) {
        fprintf(stderr, "Error: --model and --data-dir are required\n");
        fprintf(stderr, "Run with --help for usage\n");
        return 1;
    }

    fprintf(stderr, "========================================\n");
    fprintf(stderr, "eval_sparse_kv_squad — mode=%s\n", args.mode.c_str());
    fprintf(stderr, "  model: %s\n", args.model_path.c_str());
    fprintf(stderr, "  data-dir: %s\n", args.data_dir.c_str());
    if (args.mode == "sparse") {
        fprintf(stderr, "  ratio: %.2f, bos-offset: %d\n", args.ratio, args.bos_offset);
    }
    fprintf(stderr, "========================================\n");

    // Load model
    LLMEngine engine;
    engine.set_verbose(false);  // Reduce noise for batch processing

    LLMEngineParams params;
    params.n_ctx = args.n_ctx;
    params.n_batch = 2048;
    params.n_gpu_layers = args.n_gpu_layers;

    if (!engine.load_model(args.model_path, params)) {
        fprintf(stderr, "Error: failed to load model\n");
        return 1;
    }

    // Enable verbose for individual operations in pilot mode
    if (args.mode == "pilot") {
        engine.set_verbose(true);
    }

    // Dispatch to mode handler
    int rc = 0;
    if (args.mode == "pilot") {
        rc = run_pilot(engine, args);
    } else if (args.mode == "full") {
        rc = run_full(engine, args);
    } else if (args.mode == "sparse") {
        rc = run_sparse(engine, args);
    } else {
        fprintf(stderr, "Error: unknown mode '%s' (use pilot, full, or sparse)\n", args.mode.c_str());
        rc = 1;
    }

    return rc;
}
