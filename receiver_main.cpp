#include "receiverAgent.h"
#include "socket_communication.h"
#include "utils.h"
#include "arg.h"
#include "common.h"
#include <iostream>
#include <string>
#include <iomanip>
#include <sstream>

int main(int argc, char** argv) {
    // Parse receiver-specific parameters first
    std::string host = "localhost";
    int port = 8080;
    std::string sequence_root = "../datasets";
    int n_contexts = 3;
    int sample_idx = 1;
    std::string mode = "kvcache";
    bool verbose = false;  // Default to quiet mode
    
    // Filter out custom arguments and create new argv for common_params_parse
    std::vector<char*> filtered_argv;
    filtered_argv.push_back(argv[0]);
    
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if (arg == "--sequence-root" && i + 1 < argc) {
            sequence_root = argv[++i];
        } else if (arg == "--n-contexts" && i + 1 < argc) {
            n_contexts = std::atoi(argv[++i]);
        } else if (arg == "--sample-idx" && i + 1 < argc) {
            sample_idx = std::atoi(argv[++i]);
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--verbose" || arg == "-v") {
            verbose = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0] << " [options]\n"
                      << "Receiver-specific options:\n"
                      << "  --host HOST            Server hostname (default: localhost)\n"
                      << "  --port PORT            Server port (default: 8080)\n"
                      << "  --sequence-root DIR    Dataset root directory (default: ../datasets)\n"
                      << "  --n-contexts N         Number of contexts (default: 3)\n"
                      << "  --sample-idx IDX       Sample index (default: 1)\n"
                      << "  --mode MODE            Mode: 'kvcache' or 'raw' (default: kvcache)\n"
                      << "  --verbose, -v          Enable verbose logging\n"
                      << "\nLLM options:\n"
                      << "  -m, --model PATH       Model path (required)\n"
                      << "  -ngl N                 Number of GPU layers (default: 0)\n"
                      << "  --help, -h             Show this help message\n";
            return 0;
        } else {
            // Pass through to common_params_parse
            filtered_argv.push_back(argv[i]);
        }
    }
    
    // Parse standard llama.cpp parameters with filtered argv
    common_params params;
    int filtered_argc = filtered_argv.size();
    if (!common_params_parse(filtered_argc, filtered_argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    
    common_init();
    
    // Build sequence path
    std::ostringstream oss;
    oss << sequence_root << "/hafs_sequence/" << n_contexts << "contexts/" 
        << std::setfill('0') << std::setw(3) << sample_idx << ".csv";
    std::string sequence_path = oss.str();
    
    std::cout << "========================================" << std::endl;
    std::cout << "Receiver Main - Socket Communication" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Server: " << host << ":" << port << std::endl;
    std::cout << "Sequence path: " << sequence_path << std::endl;
    std::cout << "Mode: " << mode << std::endl;
    std::cout << "Model: " << params.model.path << std::endl;
    std::cout << "========================================\n" << std::endl;
    
    // Read metadata_dir list from sequence_path file
    std::vector<std::string> metadata_dirs = read_metadata_dirs(sequence_root, sequence_path);
    std::cout << "[Receiver] Loaded " << metadata_dirs.size() 
              << " metadata directories from " << sequence_path << std::endl;
    
    // Create socket client
    std::cout << "[Receiver] Creating SocketClient..." << std::endl;
    SocketClient socket_client(host, port);
    
    if (!socket_client.connect()) {
        std::cerr << "[Receiver] Failed to connect to server" << std::endl;
        return 1;
    }
    
    std::cout << "[Receiver] Connected to server successfully" << std::endl;
    
    // Create receiver agent
    std::cout << "[Receiver] Creating ReceiverAgent..." << std::endl;
    ReceiverAgent receiver(metadata_dirs[0], mode, verbose);
    receiver.set_socket_client(&socket_client);
    
    // Initialize receiver (loads model)
    std::cout << "[Receiver] Initializing ReceiverAgent..." << std::endl;
    if (!receiver.init(params)) {
        std::cerr << "[Receiver] Failed to initialize ReceiverAgent" << std::endl;
        socket_client.disconnect();
        return 1;
    }
    
    // Process all metadata directories
    for (size_t i = 0; i < metadata_dirs.size(); ++i) {
        const auto& metadata_dir = metadata_dirs[i];
        std::cout << "\n[Receiver] ============== Processing: " << metadata_dir << "==============" << std::endl;
        
        // Update metadata for subsequent iterations
        if (i > 0) {
            if(verbose) std::cout << "[Receiver] Updating metadata for receiver..." << std::endl;
            if (!receiver.update_metadata(metadata_dir)) {
                std::cerr << "[Receiver] Failed to update receiver metadata" << std::endl;
                socket_client.disconnect();
                return 1;
            }
            receiver.reset();
        }
        
        // Start receiver agent threads
        if(verbose) std::cout << "[Receiver] Starting receiver agent..." << std::endl;
        receiver.start();
        
        // Wait for completion
        receiver.wait_for_completion();
        
        // Shutdown threads
        receiver.shutdown_threads();
        
        // Run aggregation
        std::string final_response = receiver.run_aggregation();
        
        std::cout << "\n[Receiver] === Execution Complete ===" << std::endl;
        
        // Print detailed context timing
        auto tasks = receiver.get_all_tasks();
        std::cout << "[Receiver] ⏱️  Context timing details:" << std::endl;
        double total_compute_duration = 0.0;
        for (const auto& task : tasks) {
            if (task) {
                double compute_duration = task->compute_complete_time_ms - task->arrival_time_ms;
                total_compute_duration += compute_duration;
                std::cout << "[Receiver]   Context " << task->context_id << ":" << std::endl;
                std::cout << "[Receiver]     - Arrived at: " << task->arrival_time_ms << " ms (from request start)" << std::endl;
                std::cout << "[Receiver]     - Compute completed at: " << task->compute_complete_time_ms << " ms (from request start)" << std::endl;
                std::cout << "[Receiver]     - Compute duration: " << compute_duration << " ms" << std::endl;
            }
        }
        
        std::cout << "\n[Receiver] ⏱️  Summary:" << std::endl;
        std::cout << "[Receiver]   - Sum of all compute durations: " << total_compute_duration << " ms" << std::endl;
        std::cout << "[Receiver]   - Time until all contexts completed: " 
                  << receiver.get_total_processing_time() << " ms (from request start)" << std::endl;
        std::cout << "[Receiver]   - Thread shutdown wait time: " 
                  << receiver.get_thread_shutdown_time() << " ms" << std::endl;
        std::cout << "[Receiver]   - Aggregation started at: " 
                  << receiver.get_aggregation_start_time() << " ms (from request start)" << std::endl;
        std::cout << "[Receiver]   - Aggregation duration: " 
                  << receiver.get_aggregation_time() << " ms" << std::endl;
        std::cout << "[Receiver]   - End-to-end latency: " 
                  << receiver.get_e2e_latency() << " ms (request start → aggregation done)" << std::endl;
        std::cout << "[Receiver]   - Breakdown: processing(" << receiver.get_total_processing_time() 
                  << ") + shutdown(" << receiver.get_thread_shutdown_time() 
                  << ") + aggregation(" << receiver.get_aggregation_time() 
                  << ") = " << (receiver.get_total_processing_time() + receiver.get_thread_shutdown_time() + receiver.get_aggregation_time()) << " ms" << std::endl;
    }
    
    // Disconnect socket
    std::cout << "\n[Receiver] Disconnecting from server..." << std::endl;
    socket_client.disconnect();
    
    std::cout << "[Receiver] Shutdown complete" << std::endl;
    
    return 0;
}
