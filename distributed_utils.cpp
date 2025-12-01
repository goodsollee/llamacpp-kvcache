#include "distributed_utils.h"
#include "experiment_utils.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#include <random>
#include <chrono>
#include <algorithm>

using json = nlohmann::json;

// FileSender simulation: reads metadata and sends files in random order with delays
void file_sender_thread(
    const std::string& metadata_dir,
    const json& metadata,
    ContextQueueManager& queue_manager,
    const std::string& mode
) {
    int n_contexts = metadata["n_contexts"];
    std::vector<int> context_ids;
    for (int i = 0; i < n_contexts; i++) {
        context_ids.push_back(i);
    }
    
    // Shuffle for random order arrival simulation
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(context_ids.begin(), context_ids.end(), g);
    
    std::cout << "[FileSender] Will send contexts in order: ";
    for (int id : context_ids) {
        std::cout << id << " ";
    }
    std::cout << std::endl;
    
    for (int id : context_ids) {
        // Random delay (1000~1400ms) - network delay simulation
        int delay_ms = 1000 + (g() % 400);
        std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        
        // Read files
        const auto& ctx = metadata["contexts"][id];
        std::string query_file = metadata_dir + "/" + ctx["query_file"].get<std::string>();
        int decoding_length = ctx["decoding_length"];
        
        auto task = std::make_shared<ContextTask>(id, decoding_length);
        task->query_content = read_text(query_file);
        
        if (mode == "kvcache") {
            // Load kvcache file into buffer
            std::string kvcache_file = metadata_dir + "/" + ctx["kvcache_file"].get<std::string>();
            FILE* fp = fopen(kvcache_file.c_str(), "rb");
            if (!fp) {
                fprintf(stderr, "[FileSender] Error: failed to open kvcache file %s\n", kvcache_file.c_str());
                continue;
            }
            fseek(fp, 0, SEEK_END);
            size_t file_size = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            task->kvcache_buffer.resize(file_size);
            size_t read_size = fread(task->kvcache_buffer.data(), 1, file_size, fp);
            fclose(fp);
            
            if (read_size != file_size) {
                fprintf(stderr, "[FileSender] Error: failed to read kvcache file completely\n");
                continue;
            }
            task->context_content = "";  // No context content in kvcache mode
        } else {
            // Raw mode: load context text file
            std::string context_file = metadata_dir + "/" + ctx["context_file"].get<std::string>();
            task->context_content = read_text(context_file);
            task->kvcache_buffer.clear();  // No kvcache in raw mode
        }
        task->status = ContextTask::READY;
        
        queue_manager.add_ready_task(task);
        
        std::cout << "[FileSender] Context " << id << " arrived (delay: " 
                  << delay_ms << "ms)" << std::endl;
    }
    
    std::cout << "[FileSender] All contexts sent!" << std::endl;
}

// ContextProcessor: Gets tasks from queue and processes them
void context_processor_thread(
    LLMEngine& engine,
    ContextQueueManager& queue_manager,
    const std::string& mode
) {
    while (true) {
        auto task = queue_manager.get_next_task();
        
        if (!task) {
            // shutdown signal
            std::cout << "[Processor] Received shutdown signal" << std::endl;
            break;
        }
        
        std::cout << "[Processor] Processing context " << task->context_id << " (mode: " << mode << ")" << std::endl;
        
        // Clear state for independent processing
        engine.clear_state();
        
        std::string response;
        auto decode_start = std::chrono::high_resolution_clock::now();
        
        if (mode == "kvcache") {
            // Load kvcache from buffer
            if (!engine.load_kvcache_from_buffer(task->kvcache_buffer)) {
                fprintf(stderr, "[Processor] Error: failed to load kvcache for context %d\n", task->context_id);
                queue_manager.mark_completed(task->context_id, "[ERROR: Failed to load kvcache]");
                continue;
            }
            
            // Decode with query only (kvcache already has context processed)
            std::string prompt = "\n\nQuestion: " + task->query_content + "\nAnswer:";
            response = engine.decode(prompt, task->decoding_length);
        } else {
            // Raw mode: process full context + query
            std::string prompt = task->context_content + "\n\nQuestion: " 
                               + task->query_content + "\nAnswer:";
            response = engine.decode(prompt, task->decoding_length);
        }
        
        auto decode_end = std::chrono::high_resolution_clock::now();
        double decode_time = std::chrono::duration<double, std::milli>(decode_end - decode_start).count();
        
        // Mark completed
        queue_manager.mark_completed(task->context_id, response);
        
        std::cout << "[Processor] Context " << task->context_id 
                  << " completed in " << decode_time << "ms. Response: " 
                  << response << std::endl;
    }
}

// Run distributed sequence experiment with metadata
void run_distributed_sequence(LLMEngine& engine, const std::string& metadata_dir, const std::string& mode) {
    std::string metadata_path = metadata_dir + "/metadata.json";
    std::ifstream f(metadata_path);
    if (!f.is_open()) {
        fprintf(stderr, "[Distributed] Failed to open metadata: %s\n", metadata_path.c_str());
        return;
    }
    json metadata = json::parse(f);
    f.close();
    
    int n_contexts = metadata["n_contexts"];
    std::string aggregate_query = metadata["aggregate_query"].get<std::string>();
    int aggregate_decoding_length = metadata["aggregate_decoding_length"];

    std::cout << "\n=== Distributed Sequence Runner ===" << std::endl;
    std::cout << "Metadata: " << metadata_dir << std::endl;
    std::cout << "Mode: " << mode << std::endl;
    std::cout << "Contexts: " << n_contexts << std::endl;
    std::cout << "Aggregate query: " << aggregate_query << std::endl << std::endl;

    // Create queue manager
    ContextQueueManager queue_manager(n_contexts);
    
    // Start threads
    std::cout << "[Distributed Utils] === Starting threads ===" << std::endl;
    std::thread sender_thread(file_sender_thread, metadata_dir, metadata, std::ref(queue_manager), mode);
    std::thread processor_thread(context_processor_thread, std::ref(engine), std::ref(queue_manager), mode);
    
    // Wait for all contexts to complete
    std::cout << "[Distributed Utils] Waiting for all contexts to complete..." << std::endl;
    auto wait_start = std::chrono::high_resolution_clock::now();
    queue_manager.wait_for_all_completed();
    auto wait_end = std::chrono::high_resolution_clock::now();
    double total_time = std::chrono::duration<double, std::milli>(wait_end - wait_start).count();
    
    // Shutdown
    queue_manager.shutdown();
    sender_thread.join();
    processor_thread.join();
    
    std::cout << "[Distributed Utils] All contexts completed in " << total_time << "ms!" << std::endl;
    
    // Aggregation phase
    std::cout << "[Distributed Utils] === Aggregation Phase ===" << std::endl;
    auto responses = queue_manager.get_all_responses();
    
    std::ostringstream aggregated_context;
    for (size_t i = 0; i < responses.size(); i++) {
        if (!responses[i].empty()) {
            aggregated_context << "Context " << i << " response: " << responses[i] << "\n\n";
        }
    }
    
    engine.clear_state();
    std::string aggregate_prompt = aggregated_context.str() + 
                                   "\n\nBased on the above responses, " + 
                                   aggregate_query + "\nAnswer:";
    
    std::cout << "[Distributed Utils] Aggregate prompt:\n" << aggregate_prompt << std::endl;
    
    auto agg_start = std::chrono::high_resolution_clock::now();
    std::string aggregate_response = engine.decode(aggregate_prompt, aggregate_decoding_length);
    auto agg_end = std::chrono::high_resolution_clock::now();
    double agg_time = std::chrono::duration<double, std::milli>(agg_end - agg_start).count();

    std::cout << "[Distributed Utils] === Final Aggregate Response ===" << std::endl;
    std::cout << aggregate_response << std::endl;
    std::cout << "[Distributed Utils] Aggregation time: " << agg_time << "ms" << std::endl;

    std::cout << "[Distributed Utils] === Performance Summary ===" << std::endl;
    std::cout << "[Distributed Utils] Total context processing time: " << total_time << "ms" << std::endl;
    std::cout << "[Distributed Utils] Aggregation time: " << agg_time << "ms" << std::endl;
    std::cout << "[Distributed Utils] Total time: " << (total_time + agg_time) << "ms" << std::endl;
}
