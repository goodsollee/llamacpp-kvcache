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
    
    // Set larger batch size to handle long contexts
    if (params.n_batch == 512) {  // default value
        params.n_batch = 4096;
    }
    if (params.n_ubatch == 512) {  // default value
        params.n_ubatch = 4096;
    }
    
    fprintf(stderr, "Batch size: %d, Ubatch size: %d\n", params.n_batch, params.n_ubatch);
    
    // LLMEngine 초기화
    LLMEngine engine;
    
    // 모델 로드
    if (!engine.load_model(params.model.path, params)) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }

    // Target directory containing sample folders (0000, 0001, ...)
    std::string target_dir = "../../datasets/hafs_query/4contexts";
    
    fprintf(stderr, "\n=== Scanning sample folders ===\n");
    fprintf(stderr, "Target directory: %s\n", target_dir.c_str());
    
    if (!std::filesystem::exists(target_dir)) {
        fprintf(stderr, "Target directory does not exist: %s\n", target_dir.c_str());
        return 1;
    }
    
    // Get all sample folders (0000, 0001, ...)
    std::vector<std::string> sample_folders;
    for (const auto& entry : std::filesystem::directory_iterator(target_dir)) {
        if (entry.is_directory()) {
            sample_folders.push_back(entry.path().string());
        }
    }
    std::sort(sample_folders.begin(), sample_folders.end());
    
    if (sample_folders.empty()) {
        fprintf(stderr, "No sample folders found in: %s\n", target_dir.c_str());
        return 1;
    }
    
    fprintf(stderr, "Found %zu sample folders\n\n", sample_folders.size());
    
    int total_files_processed = 0;
    
    // Process each sample folder
    for (const auto& sample_folder : sample_folders) {
        std::filesystem::path sample_path(sample_folder);
        std::string sample_name = sample_path.filename().string();
        
        // Paths for context and kvcache directories
        std::filesystem::path context_dir = sample_path / "context";
        std::filesystem::path kvcache_dir = sample_path / "kvcache";
        
        fprintf(stderr, "\n=== Processing sample: %s ===\n", sample_name.c_str());
        
        // Check if context directory exists
        if (!std::filesystem::exists(context_dir)) {
            fprintf(stderr, "⚠️  Context directory not found, skipping: %s\n", context_dir.string().c_str());
            continue;
        }
        
        // Create kvcache directory if it doesn't exist
        if (!std::filesystem::exists(kvcache_dir)) {
            std::filesystem::create_directories(kvcache_dir);
            fprintf(stderr, "Created kvcache directory: %s\n", kvcache_dir.string().c_str());
        }
        
        // Get all .txt files in context directory (numbered like 00.txt, 01.txt, ...)
        std::vector<std::string> context_files;
        for (const auto& entry : std::filesystem::directory_iterator(context_dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".txt") {
                context_files.push_back(entry.path().string());
            }
        }
        std::sort(context_files.begin(), context_files.end());
        
        fprintf(stderr, "Found %zu context files\n", context_files.size());
        
        // Process each context file in this sample
        for (const auto& context_path : context_files) {
            // Clear state before processing each file to ensure independence
            engine.clear_state();
            
            // Extract filename (e.g., "00.txt" -> "00")
            std::filesystem::path context_file(context_path);
            std::string filename = context_file.stem().string();
            std::filesystem::path kvcache_path = kvcache_dir / (filename + ".bin");
            
            fprintf(stderr, "\n  Processing: context/%s.txt -> kvcache/%s.bin\n", 
                    filename.c_str(), filename.c_str());
            
            // Read context
            std::string input_context = read_context(context_path);
            if (input_context.empty()) {
                fprintf(stderr, "  ⚠️  Skipping empty or unreadable file\n");
                continue;
            }
            
            fprintf(stderr, "  Context length: %zu characters\n", input_context.length());
            
            // Save KV cache
            auto start_time = std::chrono::high_resolution_clock::now();
            if (!engine.save_kvcache(input_context, kvcache_path.string())) {
                fprintf(stderr, "  ❌ Failed to save KV cache\n");
                continue;
            }
            auto end_time = std::chrono::high_resolution_clock::now();
            double elapsed_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
            
            fprintf(stderr, "  ✅ Successfully saved KV cache\n");
            fprintf(stderr, "  ⏱️  Processing time: %.2f ms\n", elapsed_ms);
            total_files_processed++;
        }
    }
    
    fprintf(stderr, "\n=== All files processed ===\n");
    fprintf(stderr, "Total files processed: %d\n", total_files_processed);
    return 0;
}
