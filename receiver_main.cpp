#include "receiverAgent.h"
#include "socket_communication.h"
#include "utils.h"
#include "arg.h"
#include "common.h"
#include <iostream>
#include <string>
#include <iomanip>
#include <sstream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cmath>

// Statistics for a single context
struct ContextStats {
    int context_id;
    double arrival_time_ms;
    double compute_complete_time_ms;
    double compute_duration_ms;
    size_t kvcache_bytes;
};

// Statistics for a single query
struct QueryStats {
    std::string query_name;
    int n_contexts;
    double e2e_latency_ms;
    double processing_time_ms;
    double aggregation_time_ms;
    double total_compute_duration_ms;
    std::vector<ContextStats> context_stats;
};

// Print final summary across all queries
void print_final_summary(const std::vector<QueryStats>& all_stats) {
    if (all_stats.empty()) return;

    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "                    FINAL EXPERIMENT SUMMARY" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    // Overall statistics
    int total_queries = all_stats.size();
    int total_contexts = 0;
    double total_e2e_latency = 0.0;
    double total_processing_time = 0.0;
    double total_aggregation_time = 0.0;
    double total_compute_time = 0.0;
    size_t total_kvcache_bytes = 0;

    std::vector<double> e2e_latencies;
    std::vector<double> context_arrival_times;
    std::vector<double> context_compute_durations;

    for (const auto& qs : all_stats) {
        total_contexts += qs.n_contexts;
        total_e2e_latency += qs.e2e_latency_ms;
        total_processing_time += qs.processing_time_ms;
        total_aggregation_time += qs.aggregation_time_ms;
        total_compute_time += qs.total_compute_duration_ms;
        e2e_latencies.push_back(qs.e2e_latency_ms);

        for (const auto& cs : qs.context_stats) {
            total_kvcache_bytes += cs.kvcache_bytes;
            context_arrival_times.push_back(cs.arrival_time_ms);
            context_compute_durations.push_back(cs.compute_duration_ms);
        }
    }

    // Calculate averages and statistics
    double avg_e2e_latency = total_e2e_latency / total_queries;
    double avg_processing_time = total_processing_time / total_queries;
    double avg_aggregation_time = total_aggregation_time / total_queries;
    double avg_context_compute = context_compute_durations.empty() ? 0.0 :
        std::accumulate(context_compute_durations.begin(), context_compute_durations.end(), 0.0) / context_compute_durations.size();

    // Calculate stddev for E2E latency
    double e2e_variance = 0.0;
    for (double lat : e2e_latencies) {
        e2e_variance += (lat - avg_e2e_latency) * (lat - avg_e2e_latency);
    }
    double e2e_stddev = total_queries > 1 ? std::sqrt(e2e_variance / (total_queries - 1)) : 0.0;

    // Min/Max E2E latency
    double min_e2e = *std::min_element(e2e_latencies.begin(), e2e_latencies.end());
    double max_e2e = *std::max_element(e2e_latencies.begin(), e2e_latencies.end());

    // Throughput
    double total_time_sec = total_e2e_latency / 1000.0;
    double queries_per_sec = total_queries / total_time_sec;
    double contexts_per_sec = total_contexts / total_time_sec;
    double kvcache_throughput_mbps = (total_kvcache_bytes / 1024.0 / 1024.0) / total_time_sec;

    // Print summary
    std::cout << "\n📊 WORKLOAD OVERVIEW" << std::endl;
    std::cout << "├─ Total queries processed:    " << total_queries << std::endl;
    std::cout << "├─ Total contexts processed:   " << total_contexts << std::endl;
    std::cout << "├─ Total KV cache transferred: " << std::fixed << std::setprecision(2)
              << (total_kvcache_bytes / 1024.0 / 1024.0) << " MB" << std::endl;
    std::cout << "└─ Total experiment time:      " << std::fixed << std::setprecision(2)
              << total_e2e_latency << " ms" << std::endl;

    std::cout << "\n⏱️  LATENCY STATISTICS (per query)" << std::endl;
    std::cout << "├─ E2E Latency:" << std::endl;
    std::cout << "│  ├─ Average:  " << std::fixed << std::setprecision(2) << avg_e2e_latency << " ms" << std::endl;
    std::cout << "│  ├─ Std Dev:  " << std::fixed << std::setprecision(2) << e2e_stddev << " ms" << std::endl;
    std::cout << "│  ├─ Min:      " << std::fixed << std::setprecision(2) << min_e2e << " ms" << std::endl;
    std::cout << "│  └─ Max:      " << std::fixed << std::setprecision(2) << max_e2e << " ms" << std::endl;
    std::cout << "├─ Avg Processing Time:        " << std::fixed << std::setprecision(2) << avg_processing_time << " ms" << std::endl;
    std::cout << "├─ Avg Aggregation Time:       " << std::fixed << std::setprecision(2) << avg_aggregation_time << " ms" << std::endl;
    std::cout << "└─ Avg Context Compute Time:   " << std::fixed << std::setprecision(2) << avg_context_compute << " ms" << std::endl;

    std::cout << "\n🚀 THROUGHPUT" << std::endl;
    std::cout << "├─ Queries/sec:      " << std::fixed << std::setprecision(2) << queries_per_sec << std::endl;
    std::cout << "├─ Contexts/sec:     " << std::fixed << std::setprecision(2) << contexts_per_sec << std::endl;
    std::cout << "└─ KV Cache:         " << std::fixed << std::setprecision(2) << kvcache_throughput_mbps << " MB/s" << std::endl;

    // Per-query breakdown table
    std::cout << "\n📋 PER-QUERY BREAKDOWN" << std::endl;
    std::cout << "┌────────────────────────────┬──────────┬────────────┬─────────────┬─────────────┐" << std::endl;
    std::cout << "│ Query                      │ Contexts │ E2E (ms)   │ Process(ms) │ Aggr (ms)   │" << std::endl;
    std::cout << "├────────────────────────────┼──────────┼────────────┼─────────────┼─────────────┤" << std::endl;

    for (const auto& qs : all_stats) {
        std::string name = qs.query_name;
        if (name.length() > 26) name = name.substr(name.length() - 26);
        std::cout << "│ " << std::left << std::setw(26) << name << " │ "
                  << std::right << std::setw(8) << qs.n_contexts << " │ "
                  << std::setw(10) << std::fixed << std::setprecision(2) << qs.e2e_latency_ms << " │ "
                  << std::setw(11) << std::fixed << std::setprecision(2) << qs.processing_time_ms << " │ "
                  << std::setw(11) << std::fixed << std::setprecision(2) << qs.aggregation_time_ms << " │" << std::endl;
    }
    std::cout << "└────────────────────────────┴──────────┴────────────┴─────────────┴─────────────┘" << std::endl;

    // Per-context details (abbreviated)
    std::cout << "\n📦 CONTEXT TIMING DETAILS" << std::endl;
    std::cout << "┌────────────────────────────┬─────┬────────────┬────────────┬────────────┬────────────┐" << std::endl;
    std::cout << "│ Query                      │ Ctx │ Arrival(ms)│Complete(ms)│ Compute(ms)│ KVCache(MB)│" << std::endl;
    std::cout << "├────────────────────────────┼─────┼────────────┼────────────┼────────────┼────────────┤" << std::endl;

    for (const auto& qs : all_stats) {
        std::string name = qs.query_name;
        if (name.length() > 26) name = name.substr(name.length() - 26);
        for (const auto& cs : qs.context_stats) {
            std::cout << "│ " << std::left << std::setw(26) << name << " │ "
                      << std::right << std::setw(3) << cs.context_id << " │ "
                      << std::setw(10) << std::fixed << std::setprecision(2) << cs.arrival_time_ms << " │ "
                      << std::setw(10) << std::fixed << std::setprecision(2) << cs.compute_complete_time_ms << " │ "
                      << std::setw(10) << std::fixed << std::setprecision(2) << cs.compute_duration_ms << " │ "
                      << std::setw(10) << std::fixed << std::setprecision(2) << (cs.kvcache_bytes / 1024.0 / 1024.0) << " │" << std::endl;
            name = "";  // Only show query name once per query
        }
    }
    std::cout << "└────────────────────────────┴─────┴────────────┴────────────┴────────────┴────────────┘" << std::endl;

    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "                         END OF SUMMARY" << std::endl;
    std::cout << std::string(80, '=') << "\n" << std::endl;
}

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
    
    // Collect statistics for all queries
    std::vector<QueryStats> all_query_stats;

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

        // Collect stats for this query
        QueryStats qs;
        qs.query_name = metadata_dir;
        qs.e2e_latency_ms = receiver.get_e2e_latency();
        qs.processing_time_ms = receiver.get_total_processing_time();
        qs.aggregation_time_ms = receiver.get_aggregation_time();

        // Print detailed context timing and collect stats
        auto tasks = receiver.get_all_tasks();
        qs.n_contexts = tasks.size();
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

                // Collect context stats
                ContextStats cs;
                cs.context_id = task->context_id;
                cs.arrival_time_ms = task->arrival_time_ms;
                cs.compute_complete_time_ms = task->compute_complete_time_ms;
                cs.compute_duration_ms = compute_duration;
                cs.kvcache_bytes = task->kvcache_buffer.size();
                qs.context_stats.push_back(cs);
            }
        }
        qs.total_compute_duration_ms = total_compute_duration;
        all_query_stats.push_back(qs);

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

    // Print final summary across all queries
    print_final_summary(all_query_stats);

    // Disconnect socket
    std::cout << "[Receiver] Disconnecting from server..." << std::endl;
    socket_client.disconnect();

    std::cout << "[Receiver] Shutdown complete" << std::endl;

    return 0;
}
