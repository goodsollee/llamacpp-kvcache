#include "LLMEngine.h"
#include "arg.h"

#include <cstdio>
#include <string>
#include <fstream>
#include <iterator>
#include <chrono>
#include <vector>
#include <filesystem>
#include <algorithm>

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

// Scan directory for all .txt files and return their paths
std::vector<std::string> scan_txt_files(const std::string& dir_path) {
    std::vector<std::string> txt_files;
    
    if (!std::filesystem::exists(dir_path)) {
        fprintf(stderr, "Directory does not exist: %s\n", dir_path.c_str());
        return txt_files;
    }
    
    if (!std::filesystem::is_directory(dir_path)) {
        fprintf(stderr, "Path is not a directory: %s\n", dir_path.c_str());
        return txt_files;
    }
    
    for (const auto& entry : std::filesystem::recursive_directory_iterator(dir_path)) {
        if (entry.is_regular_file() && entry.path().extension() == ".txt") {
            txt_files.push_back(entry.path().string());
        }
    }
    
    std::sort(txt_files.begin(), txt_files.end());
    return txt_files;
}

int main(int argc, char ** argv) {
    common_params params;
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

    // Target directory to scan for .txt files
    std::string target_dir = "../datasets/wcep/val/cluster_0010";
    
    // Create kvcache directory inside target_dir
    // std::filesystem::path target_path(target_dir);
    // std::filesystem::path kvcache_dir = target_path / "kvcache";
    // create kvcache directory on target_dir's parent dir
    // std::filesystem::path kvcache_dir = std::filesystem::path(target_dir).parent_path() / "kvcache";
    std::filesystem::path kvcache_dir = std::filesystem::path(target_dir);
    
    if (!std::filesystem::exists(kvcache_dir)) {
        std::filesystem::create_directories(kvcache_dir);
        fprintf(stderr, "Created kvcache directory: %s\n", kvcache_dir.string().c_str());
    }
    
    // Scan for all .txt files in the target directory
    fprintf(stderr, "\n=== Scanning directory for .txt files ===\n");
    fprintf(stderr, "Target directory: %s\n", target_dir.c_str());
    fprintf(stderr, "KV cache directory: %s\n", kvcache_dir.string().c_str());
    
    std::vector<std::string> context_paths = scan_txt_files(target_dir);
    
    if (context_paths.empty()) {
        fprintf(stderr, "No .txt files found in directory: %s\n", target_dir.c_str());
        return 1;
    }
    
    fprintf(stderr, "Found %zu .txt files\n\n", context_paths.size());
    
    // Process each context file
    for (size_t i = 0; i < context_paths.size(); ++i) {
        const std::string& context_path = context_paths[i];
        
        // Clear state before processing each file to ensure independence
        engine.clear_state();
        
        // Extract filename without extension for kvcache naming
        std::filesystem::path p(context_path);
        std::string filename = p.stem().string();
        std::filesystem::path kvcache_path = kvcache_dir / (filename + ".bin");

        // if kvcache file already exists, delete
        if (std::filesystem::exists(kvcache_path)) {
            std::filesystem::remove(kvcache_path);
            fprintf(stderr, "Deleted existing KV cache file: %s\n", kvcache_path.string().c_str());
        }
        
        fprintf(stderr, "\n=== Processing file %zu/%zu ===\n", i + 1, context_paths.size());
        fprintf(stderr, "Context file: %s\n", context_path.c_str());
        fprintf(stderr, "Output cache: %s\n", kvcache_path.string().c_str());
        
        // Read context
        std::string input_context = read_context(context_path);
        if (input_context.empty()) {
            fprintf(stderr, "⚠️  Skipping empty or unreadable file\n");
            continue;
        }
        
        fprintf(stderr, "Context length: %zu characters\n", input_context.length());
        
        // Save KV cache
        auto start_time = std::chrono::high_resolution_clock::now();
        if (!engine.save_kvcache(input_context, kvcache_path.string())) {
            fprintf(stderr, "❌ Failed to save KV cache for %s\n", context_path.c_str());
            continue;
        }
        auto end_time = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
        
        fprintf(stderr, "✅ Successfully saved KV cache\n");
        fprintf(stderr, "⏱️  Processing time: %.2f ms\n", elapsed_ms);
    }
    
    fprintf(stderr, "\n=== All files processed ===\n");
    return 0;
}
