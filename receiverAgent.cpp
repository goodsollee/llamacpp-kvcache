#include "receiverAgent.h"
#include "senderAgent.h"
#include "experiment_utils.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <chrono>

using json = nlohmann::json;

ReceiverAgent::ReceiverAgent(const std::string& metadata_dir,
                             const std::string& mode, SenderAgent* sender)
    : engine_(nullptr)
    , queue_manager_(nullptr)
    , metadata_dir_(metadata_dir)
    , mode_(mode)
    , sender_(sender)
    , total_processing_time_(0.0)
    , aggregation_time_(0.0)
{
    if (!load_metadata()) {
        fprintf(stderr, "[ReceiverAgent] Failed to load metadata\n");
        return;
    }
    
    int n_contexts = metadata_["n_contexts"];
    queue_manager_ = std::make_unique<ContextQueueManager>(n_contexts);
}

ReceiverAgent::~ReceiverAgent() {
    if (processor_thread_.joinable()) {
        processor_thread_.join();
    }
    if (requester_thread_.joinable()) {
        requester_thread_.join();
    }
}

bool ReceiverAgent::update_metadata(const std::string& metadata_dir) {
    metadata_dir_ = metadata_dir;
    if (!load_metadata()) {
        return false;
    }
    
    // Recreate queue manager with new context count
    int n_contexts = metadata_["n_contexts"];
    queue_manager_ = std::make_unique<ContextQueueManager>(n_contexts);
    
    return true;
}

void ReceiverAgent::reset() {
    // Reset timing statistics
    total_processing_time_ = 0.0;
    aggregation_time_ = 0.0;
}

bool ReceiverAgent::init(const common_params& params) {
    std::cout << "[ReceiverAgent] Initializing LLMEngine..." << std::endl;
    engine_ = std::make_unique<LLMEngine>();
    
    if (!engine_->load_model(params.model.path, params)) {
        fprintf(stderr, "[ReceiverAgent] Failed to load model\n");
        return false;
    }
    
    std::cout << "[ReceiverAgent] Model loaded successfully" << std::endl;
    return true;
}

bool ReceiverAgent::load_metadata() {
    std::string metadata_path = metadata_dir_ + "/metadata.json";
    std::ifstream f(metadata_path);
    if (!f.is_open()) {
        fprintf(stderr, "[ReceiverAgent] Failed to open metadata: %s\n", metadata_path.c_str());
        return false;
    }
    metadata_ = json::parse(f);
    f.close();
    
    std::cout << "[ReceiverAgent] Loaded metadata with " 
              << metadata_["n_contexts"] << " contexts" << std::endl;
    return true;
}

void ReceiverAgent::start() {
    processor_thread_ = std::thread(&ReceiverAgent::processor_loop, this);
    requester_thread_ = std::thread(&ReceiverAgent::requester_loop, this);
    std::cout << "[ReceiverAgent] Started processor and requester threads" << std::endl;
}

void ReceiverAgent::wait_for_completion() {
    std::cout << "[ReceiverAgent] Waiting for all contexts to complete..." << std::endl;
    auto wait_start = std::chrono::high_resolution_clock::now();
    
    queue_manager_->wait_for_all_completed();
    
    auto wait_end = std::chrono::high_resolution_clock::now();
    total_processing_time_ = std::chrono::duration<double, std::milli>(wait_end - wait_start).count();
    
    std::cout << "[ReceiverAgent] All contexts completed in " 
              << total_processing_time_ << "ms!" << std::endl;
    
    // Shutdown threads
    queue_manager_->shutdown();
    if (processor_thread_.joinable()) {
        processor_thread_.join();
    }
    if (requester_thread_.joinable()) {
        requester_thread_.join();
    }
}

void ReceiverAgent::receive_task(std::shared_ptr<ContextTask> task) {
    queue_manager_->add_ready_task(task);
    std::cout << "[ReceiverAgent] Received context " << task->context_id << std::endl;
}

void ReceiverAgent::processor_loop() {
    while (true) {
        auto task = queue_manager_->get_next_task();
        
        if (!task) {
            // shutdown signal
            std::cout << "[ReceiverAgent::Processor] Received shutdown signal" << std::endl;
            break;
        }
        
        std::cout << "[ReceiverAgent::Processor] Processing context " 
                  << task->context_id << " (mode: " << mode_ << ")" << std::endl;
        
        // Clear state for independent processing
        engine_->clear_state();
        
        std::string response;
        auto decode_start = std::chrono::high_resolution_clock::now();
        
        if (mode_ == "kvcache") {
            // Load kvcache from buffer
            if (!engine_->load_kvcache_from_buffer(task->kvcache_buffer)) {
                fprintf(stderr, "[ReceiverAgent::Processor] Error: failed to load kvcache for context %d\n", 
                        task->context_id);
                queue_manager_->mark_completed(task->context_id, "[ERROR: Failed to load kvcache]");
                continue;
            }
            
            // Decode with query only (kvcache already has context processed)
            std::string prompt = "\n\nQuestion: " + task->query_content + "\nAnswer:";
            response = engine_->decode(prompt, task->decoding_length);
        } else {
            // Raw mode: process full context + query
            std::string prompt = task->context_content + "\n\nQuestion: " 
                               + task->query_content + "\nAnswer:";
            response = engine_->decode(prompt, task->decoding_length);
        }
        
        auto decode_end = std::chrono::high_resolution_clock::now();
        double decode_time = std::chrono::duration<double, std::milli>(decode_end - decode_start).count();
        
        // Mark completed
        queue_manager_->mark_completed(task->context_id, response);
        
        std::cout << "[ReceiverAgent::Processor] Context " << task->context_id 
                  << " completed in " << decode_time << "ms. Response: " 
                  << response << std::endl;
    }
}

void ReceiverAgent::requester_loop() {
    if (!sender_) {
        fprintf(stderr, "[ReceiverAgent::Requester] No sender set!\n");
        return;
    }
    
    int n_contexts = metadata_["n_contexts"];
    
    std::cout << "[ReceiverAgent::Requester] Requesting " << n_contexts << " contexts" << std::endl;
    
    // 순차적으로 모든 context 요청
    for (int i = 0; i < n_contexts; i++) {
        sender_->request_context(i);
        std::cout << "[ReceiverAgent::Requester] Requested context " << i << std::endl;
        
        // 요청 간 약간의 딜레이 (옵션)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    
    std::cout << "[ReceiverAgent::Requester] All context requests sent" << std::endl;
}

std::string ReceiverAgent::run_aggregation() {
    std::cout << "[ReceiverAgent] === Aggregation Phase ===" << std::endl;
    
    auto responses = queue_manager_->get_all_responses();
    std::string aggregate_query = metadata_["aggregate_query"].get<std::string>();
    int aggregate_decoding_length = metadata_["aggregate_decoding_length"];
    
    std::ostringstream aggregated_context;
    for (size_t i = 0; i < responses.size(); i++) {
        if (!responses[i].empty()) {
            aggregated_context << "Context " << i << " response: " << responses[i] << "\n\n";
        }
    }
    
    engine_->clear_state();
    std::string aggregate_prompt = aggregated_context.str() + 
                                   "\n\nBased on the above responses, " + 
                                   aggregate_query + "\nAnswer:";
    
    std::cout << "[ReceiverAgent] Aggregate prompt:\n" << aggregate_prompt << std::endl;
    
    auto agg_start = std::chrono::high_resolution_clock::now();
    std::string aggregate_response = engine_->decode(aggregate_prompt, aggregate_decoding_length);
    auto agg_end = std::chrono::high_resolution_clock::now();
    aggregation_time_ = std::chrono::duration<double, std::milli>(agg_end - agg_start).count();

    std::cout << "[ReceiverAgent] === Final Aggregate Response ===" << std::endl;
    std::cout << aggregate_response << std::endl;
    std::cout << "[ReceiverAgent] Aggregation time: " << aggregation_time_ << "ms" << std::endl;
    
    std::cout << "[ReceiverAgent] === Performance Summary ===" << std::endl;
    std::cout << "[ReceiverAgent] Total context processing time: " << total_processing_time_ << "ms" << std::endl;
    std::cout << "[ReceiverAgent] Aggregation time: " << aggregation_time_ << "ms" << std::endl;
    std::cout << "[ReceiverAgent] Total time: " << (total_processing_time_ + aggregation_time_) << "ms" << std::endl;
    
    return aggregate_response;
}
