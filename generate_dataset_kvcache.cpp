/**
 * generate_dataset_kvcache.cpp — Batch KV cache + SPRV file generator
 *
 * Loads model once, reads jobs from stdin, generates full KV cache and
 * uniform-mask SPRV files for each context.
 *
 * Usage:
 *   ninja -C out/ReleaseLlama generate_dataset_kvcache
 *
 *   ./out/ReleaseLlama/generate_dataset_kvcache \
 *     --model models/qwen2.5-3b-instruct-q4_0.gguf \
 *     --ratio 0.3 --n-ctx 4096 < jobs.tsv
 *
 * jobs.tsv format (tab-separated):
 *   /path/context/00.txt\t/path/kvcache/00.bin\t/path/kvcache_compressed/00.bin
 *
 * stdout output per job:
 *   DONE\tcontext_tokens=1985\tfull_bytes=111132672\tsprv_bytes=33339801\tprefill_ms=234.5
 */

#include "LLMEngine.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <sstream>
#include <chrono>
#include <sys/stat.h>

// ============================================================================
// File I/O helpers
// ============================================================================

static std::string read_file(const std::string & path) {
    std::ifstream f(path);
    if (!f.is_open()) {
        fprintf(stderr, "[gen] Error: cannot open %s\n", path.c_str());
        return "";
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static size_t file_size(const std::string & path) {
    struct stat st;
    if (stat(path.c_str(), &st) == 0) {
        return (size_t)st.st_size;
    }
    return 0;
}

// ============================================================================
// Uniform mask generation
// ============================================================================

/**
 * Generate uniform-spaced mask: keep n_kept positions evenly distributed
 * across [0, n_tokens). Same mask for every layer.
 */
static std::vector<std::vector<uint32_t>> generate_uniform_mask(
        int32_t n_layers, int32_t n_tokens, float ratio) {
    int32_t n_kept = (int32_t)std::round(n_tokens * ratio);
    if (n_kept < 1) n_kept = 1;
    if (n_kept > n_tokens) n_kept = n_tokens;

    std::vector<uint32_t> positions;
    positions.reserve(n_kept);

    if (n_kept == n_tokens) {
        // Keep all
        for (int32_t i = 0; i < n_tokens; i++) {
            positions.push_back((uint32_t)i);
        }
    } else {
        // Uniform spacing: step = n_tokens / n_kept
        double step = (double)n_tokens / (double)n_kept;
        for (int32_t i = 0; i < n_kept; i++) {
            uint32_t pos = (uint32_t)(i * step);
            if (pos >= (uint32_t)n_tokens) pos = (uint32_t)(n_tokens - 1);
            positions.push_back(pos);
        }
    }

    // Same mask for all layers
    std::vector<std::vector<uint32_t>> mask(n_layers, positions);
    return mask;
}

// ============================================================================
// Argument parser
// ============================================================================

struct Args {
    std::string model_path;
    float ratio = 0.3f;
    int n_ctx = 4096;
    int n_gpu_layers = -1;
};

static Args parse_args(int argc, char ** argv) {
    Args args;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc)          args.model_path = argv[++i];
        else if (arg == "--ratio" && i + 1 < argc)      args.ratio = std::atof(argv[++i]);
        else if (arg == "--n-ctx" && i + 1 < argc)      args.n_ctx = std::atoi(argv[++i]);
        else if (arg == "--n-gpu-layers" && i + 1 < argc) args.n_gpu_layers = std::atoi(argv[++i]);
        else if (arg == "--help" || arg == "-h") {
            fprintf(stderr, "Usage: %s --model MODEL.gguf [--ratio 0.3] [--n-ctx 4096] < jobs.tsv\n", argv[0]);
            fprintf(stderr, "\n");
            fprintf(stderr, "Reads tab-separated jobs from stdin:\n");
            fprintf(stderr, "  context_path\\tfull_kv_output\\tsprv_output\n");
            fprintf(stderr, "\n");
            fprintf(stderr, "Options:\n");
            fprintf(stderr, "  --model        Path to GGUF model (required)\n");
            fprintf(stderr, "  --ratio        SPRV retention ratio (default: 0.3)\n");
            fprintf(stderr, "  --n-ctx        Context size (default: 4096)\n");
            fprintf(stderr, "  --n-gpu-layers GPU layers (-1 = auto, default: -1)\n");
            std::exit(0);
        }
        else {
            fprintf(stderr, "[gen] Unknown argument: %s\n", arg.c_str());
        }
    }
    return args;
}

// ============================================================================
// Job processing
// ============================================================================

struct Job {
    std::string context_path;
    std::string full_kv_path;
    std::string sprv_path;
};

static std::vector<Job> read_jobs_from_stdin() {
    std::vector<Job> jobs;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty() || line[0] == '#') continue;

        // Parse tab-separated: context_path \t full_kv_path \t sprv_path
        std::istringstream iss(line);
        Job job;
        if (!std::getline(iss, job.context_path, '\t')) continue;
        if (!std::getline(iss, job.full_kv_path, '\t')) continue;
        if (!std::getline(iss, job.sprv_path, '\t')) {
            // Try without trailing tab
            job.sprv_path = "";
        }
        // Handle case where sprv_path is the rest of the line (no trailing tab)
        if (job.sprv_path.empty()) {
            std::string rest;
            std::getline(iss, rest);
            // sprv_path was actually the last field read
        }

        // Re-parse more carefully
        size_t tab1 = line.find('\t');
        if (tab1 == std::string::npos) continue;
        size_t tab2 = line.find('\t', tab1 + 1);
        if (tab2 == std::string::npos) continue;

        job.context_path = line.substr(0, tab1);
        job.full_kv_path = line.substr(tab1 + 1, tab2 - tab1 - 1);
        job.sprv_path = line.substr(tab2 + 1);

        // Trim trailing whitespace
        while (!job.sprv_path.empty() &&
               (job.sprv_path.back() == '\n' || job.sprv_path.back() == '\r' ||
                job.sprv_path.back() == '\t' || job.sprv_path.back() == ' ')) {
            job.sprv_path.pop_back();
        }

        if (job.context_path.empty() || job.full_kv_path.empty() || job.sprv_path.empty()) {
            fprintf(stderr, "[gen] Warning: skipping incomplete job line: %s\n", line.c_str());
            continue;
        }

        jobs.push_back(job);
    }
    return jobs;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char ** argv) {
    Args args = parse_args(argc, argv);

    if (args.model_path.empty()) {
        fprintf(stderr, "Error: --model is required\n");
        fprintf(stderr, "Run with --help for usage\n");
        return 1;
    }

    // Read all jobs from stdin first
    auto jobs = read_jobs_from_stdin();
    if (jobs.empty()) {
        fprintf(stderr, "Error: no valid jobs read from stdin\n");
        return 1;
    }

    fprintf(stderr, "========================================\n");
    fprintf(stderr, "generate_dataset_kvcache\n");
    fprintf(stderr, "  model: %s\n", args.model_path.c_str());
    fprintf(stderr, "  ratio: %.2f\n", args.ratio);
    fprintf(stderr, "  n_ctx: %d\n", args.n_ctx);
    fprintf(stderr, "  jobs:  %zu\n", jobs.size());
    fprintf(stderr, "========================================\n");

    // Load model once
    LLMEngine engine;
    engine.set_verbose(false);

    LLMEngineParams params;
    params.n_ctx = args.n_ctx;
    params.n_batch = 2048;
    params.n_gpu_layers = args.n_gpu_layers;

    if (!engine.load_model(args.model_path, params)) {
        fprintf(stderr, "Error: failed to load model\n");
        return 1;
    }

    int32_t n_layers = engine.n_layers();
    fprintf(stderr, "[gen] Model loaded: %d layers, ratio=%.2f\n", n_layers, args.ratio);

    // Process each job
    int n_done = 0;
    int n_fail = 0;
    for (size_t ji = 0; ji < jobs.size(); ji++) {
        const auto & job = jobs[ji];

        fprintf(stderr, "[gen] [%zu/%zu] %s\n", ji + 1, jobs.size(), job.context_path.c_str());

        // Read context text
        std::string context_text = read_file(job.context_path);
        if (context_text.empty()) {
            fprintf(stderr, "[gen]   SKIP: empty context file\n");
            printf("ERROR\t%s\tempty context\n", job.context_path.c_str());
            fflush(stdout);
            n_fail++;
            continue;
        }

        // Step 1: Clear state
        engine.clear_state();

        // Step 2: Prefill + save full KV cache
        auto t_start = std::chrono::high_resolution_clock::now();

        if (!engine.save_kvcache(context_text, job.full_kv_path)) {
            fprintf(stderr, "[gen]   ERROR: save_kvcache failed\n");
            printf("ERROR\t%s\tsave_kvcache failed\n", job.context_path.c_str());
            fflush(stdout);
            n_fail++;
            continue;
        }

        auto t_prefill = std::chrono::high_resolution_clock::now();
        double prefill_ms = std::chrono::duration_cast<std::chrono::microseconds>(
            t_prefill - t_start).count() / 1000.0;

        int32_t n_tokens = engine.n_ctx_used();
        size_t full_bytes = file_size(job.full_kv_path);

        // Step 3: Generate uniform mask and save SPRV
        auto mask = generate_uniform_mask(n_layers, n_tokens, args.ratio);

        if (!engine.save_sparse_kvcache(job.sprv_path, mask)) {
            fprintf(stderr, "[gen]   ERROR: save_sparse_kvcache failed\n");
            printf("ERROR\t%s\tsave_sparse_kvcache failed\n", job.context_path.c_str());
            fflush(stdout);
            n_fail++;
            continue;
        }

        size_t sprv_bytes = file_size(job.sprv_path);

        // Report success
        printf("DONE\tcontext_tokens=%d\tfull_bytes=%zu\tsprv_bytes=%zu\tprefill_ms=%.1f\n",
               n_tokens, full_bytes, sprv_bytes, prefill_ms);
        fflush(stdout);

        n_done++;
        fprintf(stderr, "[gen]   OK: tokens=%d full=%zuKB sprv=%zuKB (%.1f%%) %.1fms\n",
                n_tokens, full_bytes / 1024, sprv_bytes / 1024,
                full_bytes > 0 ? sprv_bytes * 100.0 / full_bytes : 0.0,
                prefill_ms);
    }

    fprintf(stderr, "========================================\n");
    fprintf(stderr, "[gen] Done: %d ok, %d failed, %zu total\n", n_done, n_fail, jobs.size());
    fprintf(stderr, "========================================\n");

    return n_fail > 0 ? 1 : 0;
}
