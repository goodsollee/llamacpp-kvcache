#include "senderAgent.h"
#include "receiverAgent.h"
#include "communication_link.h"
#include "experiment_utils.h"
#include "arg.h"
#include "common.h"
#include <iostream>
#include <string>
#include <iomanip>
#include <sstream>

int main(int argc, char** argv) {
    common_params params;
    
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    
    common_init();
    
    // Configuration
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
    
    // Create communication link for network emulation
    std::cout << "[Main] Creating CommunicationLink..." << std::endl;
    CommunicationLink comm_link;
    comm_link.set_delay_range(1000, 1400);  // 1000-1400ms network delay
    comm_link.enable_delay_simulation(true);
    
    // Create agents once (will be reused for all metadata directories)
    std::cout << "[Main] Creating SenderAgent and ReceiverAgent..." << std::endl;
    SenderAgent sender(metadata_dirs[0], mode);
    ReceiverAgent receiver(metadata_dirs[0], mode);
    
    // Connect agents through communication link
    sender.set_comm_link(&comm_link);
    receiver.set_comm_link(&comm_link);
    
    // Initialize receiver once (loads model)
    std::cout << "[Main] Initializing ReceiverAgent..." << std::endl;
    if (!receiver.init(params)) {
        std::cerr << "Error: Failed to initialize ReceiverAgent" << std::endl;
        return 1;
    }
    
    // Run the distributed sequence for each metadata directory
    for (size_t i = 0; i < metadata_dirs.size(); ++i) {
        const auto& metadata_dir = metadata_dirs[i];
        std::cout << "\n========================================" << std::endl;
        std::cout << "[Main] Processing: " << metadata_dir << std::endl;
        std::cout << "========================================" << std::endl;
        
        // Update metadata for subsequent iterations
        if (i > 0) {
            std::cout << "[Main] Updating metadata for agents..." << std::endl;
            sender.update_base_dir(metadata_dir);
            if (!receiver.update_metadata(metadata_dir)) {
                std::cerr << "Error: Failed to update receiver metadata" << std::endl;
                return 1;
            }
            sender.reset();
            receiver.reset();
        }
        
        // Reset communication link for new iteration
        if (i > 0) {
            comm_link.reset();
        }
        
        // Start agents
        std::cout << "[Main] Starting agents..." << std::endl;
        sender.start();
        receiver.start();
        
        // Wait for completion
        receiver.wait_for_completion();
        
        // Shutdown communication link to unblock receiver thread
        comm_link.shutdown();
        
        // Join receiver thread now that comm_link is shutdown
        receiver.shutdown_threads();
        
        // Run aggregation
        std::string final_response = receiver.run_aggregation();
        
        // Shutdown sender
        sender.shutdown();
        
        std::cout << "\n[Main] === Execution Complete ===" << std::endl;
        std::cout << "[Main] Total processing time: " << receiver.get_total_processing_time() << "ms" << std::endl;
        std::cout << "[Main] Aggregation time: " << receiver.get_aggregation_time() << "ms" << std::endl;
        std::cout << "[Main] Total time: " 
                  << (receiver.get_total_processing_time() + receiver.get_aggregation_time()) 
                  << "ms" << std::endl;
    }
    
    return 0;
}
