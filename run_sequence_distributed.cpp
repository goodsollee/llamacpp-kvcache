#include "LLMEngine.h"
#include "experiment_utils.h"
#include "distributed_utils.h"
#include "arg.h"
#include <iostream>
#include <iomanip>
#include <sstream>

int main(int argc, char** argv) {
    common_params params;
    
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    
    common_init();

    // Initialize LLM engine
    LLMEngine engine;
    if (!engine.load_model(params.model.path, params)) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }
    std::cout << "✓ Model loaded successfully" << std::endl << std::endl;

    std::string sequence_root = "../datasets";
    int n_contexts = 3;
    int sample_idx = 1;
    std::ostringstream oss;
    oss << sequence_root << "/hafs_sequence/" << n_contexts << "contexts/" 
        << std::setfill('0') << std::setw(3) << sample_idx << ".csv";
    std::string sequence_path = oss.str();
    
    // Read metadata_dir list from sequence_path file
    std::vector<std::string> metadata_dirs = read_metadata_dirs(sequence_root, sequence_path);
    std::cout << "Loaded " << metadata_dirs.size() << " metadata directories from " << sequence_path << std::endl;

    // Set mode: "kvcache" to use pre-computed KV cache, "raw" to process full context
    std::string mode = "kvcache";  // Change to "raw" for traditional context processing
    //std::string mode = "raw";  // Change to "raw" for traditional context processing
    
    // Run the distributed sequence for each metadata directory
    for (const auto& metadata_dir : metadata_dirs) {
        std::cout << "\n========================================" << std::endl;
        std::cout << "Processing: " << metadata_dir << std::endl;
        std::cout << "========================================" << std::endl;
        
        run_distributed_sequence(engine, metadata_dir, mode);
    }
    
    return 0;
}
