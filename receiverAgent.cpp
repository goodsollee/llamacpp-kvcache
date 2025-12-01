#include "receiverAgent.h"
#include "socket_communication.h"
#include "message_serializer.h"
#include "utils.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <chrono>

using json = nlohmann::json;

ReceiverAgent::ReceiverAgent(const std::string& metadata_dir,
                             const std::string& mode,
                             bool verbose)
    : engine_(nullptr)
    , queue_manager_(nullptr)
    , metadata_dir_(metadata_dir)
    , mode_(mode)
    , socket_client_(nullptr)
    , verbose_(verbose)
    , total_processing_time_(0.0)
    , aggregation_time_(0.0)
    , e2e_latency_(0.0)
    , aggregation_start_time_ms_(0.0)
    , thread_shutdown_time_ms_(0.0)
{
    if (!load_metadata()) {
        fprintf(stderr, "[ReceiverAgent] Failed to load metadata\n");
        return;
    }
    
    int n_contexts = metadata_["n_contexts"];
    queue_manager_ = std::make_unique<ContextQueueManager>(n_contexts, verbose_);
}

ReceiverAgent::~ReceiverAgent() {
    if (processor_thread_.joinable()) {
        processor_thread_.join();
    }
    if (requester_thread_.joinable()) {
        requester_thread_.join();
    }
    if (receiver_thread_.joinable()) {
        receiver_thread_.join();
    }
}

bool ReceiverAgent::update_metadata(const std::string& metadata_dir) {
    metadata_dir_ = metadata_dir;
    if (!load_metadata()) {
        return false;
    }
    
    // Recreate queue manager with new context count
    int n_contexts = metadata_["n_contexts"];
    queue_manager_ = std::make_unique<ContextQueueManager>(n_contexts, verbose_);
    
    return true;
}

void ReceiverAgent::reset() {
    // Reset timing statistics
    total_processing_time_ = 0.0;
    aggregation_time_ = 0.0;
    e2e_latency_ = 0.0;
    aggregation_start_time_ms_ = 0.0;
    thread_shutdown_time_ms_ = 0.0;
}

bool ReceiverAgent::init(const common_params& params) {
    if (verbose_) {
        std::cout << "[ReceiverAgent] Initializing LLMEngine..." << std::endl;
    }
    engine_ = std::make_unique<LLMEngine>();
    engine_->set_verbose(verbose_);
    
    if (!engine_->load_model(params.model.path, params)) {
        fprintf(stderr, "[ReceiverAgent] Failed to load model\n");
        return false;
    }
    
    std::cout << "[ReceiverAgent] Model loaded successfully" << std::endl;
    return true;
}

void ReceiverAgent::set_socket_client(SocketClient* socket_client) {
    socket_client_ = socket_client;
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
    
    if(verbose_) std::cout << "[ReceiverAgent] Loaded metadata with " 
              << metadata_["n_contexts"] << " contexts" << std::endl;
    return true;
}

void ReceiverAgent::start() {
    processor_thread_ = std::thread(&ReceiverAgent::processor_loop, this);
    requester_thread_ = std::thread(&ReceiverAgent::requester_loop, this);
    receiver_thread_ = std::thread(&ReceiverAgent::receiver_loop, this);
    if(verbose_) std::cout << "[ReceiverAgent] Started processor, requester, and receiver threads" << std::endl;
}

void ReceiverAgent::wait_for_completion() {
    if(verbose_) std::cout << "[ReceiverAgent] Waiting for all contexts to complete..." << std::endl;
    
    queue_manager_->wait_for_all_completed();
    
    auto wait_end = std::chrono::high_resolution_clock::now();
    // Total processing time = from request start to last context completion
    total_processing_time_ = std::chrono::duration<double, std::milli>(wait_end - request_start_time_).count();
    
    if(verbose_) std::cout << "[ReceiverAgent] All contexts completed (" 
              << total_processing_time_ << " ms from request start)!" << std::endl;
    
    // Shutdown queue manager to unblock processor and requester threads
    queue_manager_->shutdown();
    if (processor_thread_.joinable()) {
        processor_thread_.join();
    }
    if (requester_thread_.joinable()) {
        requester_thread_.join();
    }
    
    if(verbose_) std::cout << "[ReceiverAgent] Processor and requester threads joined" << std::endl;
}

void ReceiverAgent::shutdown_threads() {
    // Join receiver thread (should be called after comm_link shutdown)
    auto shutdown_start = std::chrono::high_resolution_clock::now();
    if (receiver_thread_.joinable()) {
        receiver_thread_.join();
    }
    auto shutdown_end = std::chrono::high_resolution_clock::now();
    thread_shutdown_time_ms_ = std::chrono::duration<double, std::milli>(shutdown_end - shutdown_start).count();
    if(verbose_) std::cout << "[ReceiverAgent] All threads shutdown complete (waited " 
              << thread_shutdown_time_ms_ << " ms for receiver thread)" << std::endl;
}

void ReceiverAgent::receiver_loop() {
    if(verbose_) std::cout << "[ReceiverAgent::Receiver] Started receiving responses from sender" << std::endl;
    
    while (true) {
        // Receive response from sender via socket
        auto message_opt = socket_client_->receive_message(10);  // 10ms 
        
        if (!message_opt.has_value()) {
            // Timeout or error - check if all contexts are completed
            if (queue_manager_->is_all_completed()) {
                if(verbose_) std::cout << "[ReceiverAgent::Receiver] All contexts received, exiting" << std::endl;
                break;
            }
            continue;  // Timeout, retry
        }
        
        // Deserialize response
        SimpleContextResponse response;
        try {
            response = MessageSerializer::deserialize_response(message_opt.value());
        } catch (const std::exception& e) {
            std::cerr << "[ReceiverAgent::Receiver] Failed to deserialize response: " << e.what() << std::endl;
            continue;
        }
        
        // Create ContextTask from received buffer
        auto task = create_context_task(response.context_id, response.context_buffer);
        
        if (task) {
            // Record arrival time in the task
            auto arrival_time = std::chrono::high_resolution_clock::now();
            task->arrival_time_ms = std::chrono::duration<double, std::milli>(arrival_time - request_start_time_).count();
            
            // Add to ready queue for processing
            queue_manager_->add_ready_task(task);
            if(verbose_) std::cout << "[ReceiverAgent::Receiver] ⏱️  Context " << task->context_id 
                      << " arrived at " << task->arrival_time_ms << " ms (buffer size: " 
                      << response.context_buffer.size() << " bytes)" << std::endl;
        } else {
            std::cerr << "[ReceiverAgent::Receiver] Failed to create task for context " 
                      << response.context_id << std::endl;
        }
    }
    
    if(verbose_) std::cout << "[ReceiverAgent::Receiver] Receiver loop exited" << std::endl;
}

std::shared_ptr<ContextTask> ReceiverAgent::create_context_task(
    int context_id, 
    const std::vector<uint8_t>& context_buffer) {
    
    const auto& ctx = metadata_["contexts"][context_id];
    int decoding_length = ctx["decoding_length"];
    
    auto task = std::make_shared<ContextTask>(context_id, decoding_length);
    
    // Load query file from local storage
    std::string query_file = metadata_dir_ + "/" + ctx["query_file"].get<std::string>();
    task->query_content = read_text(query_file);
    
    // Process received buffer based on mode
    if (mode_ == "kvcache") {
        // Buffer contains kvcache data
        task->kvcache_buffer = context_buffer;
        task->context_content = "";
    } else {
        // Buffer contains context text - convert to string
        task->context_content = std::string(
            reinterpret_cast<const char*>(context_buffer.data()),
            context_buffer.size()
        );
        task->kvcache_buffer.clear();
    }
    
    task->status = ContextTask::READY;
    return task;
}

void ReceiverAgent::processor_loop() {
    while (true) {
        auto task = queue_manager_->get_next_task();
        
        if (!task) {
            // shutdown signal
            if(verbose_) std::cout << "[ReceiverAgent::Processor] Received shutdown signal" << std::endl;
            break;
        }
        
        if(verbose_) std::cout << "[ReceiverAgent::Processor] Processing context " 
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
        
        // Record compute complete time
        task->compute_complete_time_ms = std::chrono::duration<double, std::milli>(decode_end - request_start_time_).count();
        
        // Mark completed
        queue_manager_->mark_completed(task->context_id, response);
        
        if(verbose_) std::cout << "[ReceiverAgent::Processor] ⏱️  Context " << task->context_id 
                  << " completed at " << task->compute_complete_time_ms << " ms (decode: " 
                  << decode_time << " ms). Response: " << response << std::endl;
    }
}

void ReceiverAgent::requester_loop() {
    if (!socket_client_) {
        fprintf(stderr, "[ReceiverAgent::Requester] No socket client set!\n");
        return;
    }
    
    int n_contexts = metadata_["n_contexts"];
    
    // Record request start time
    request_start_time_ = std::chrono::high_resolution_clock::now();
    if(verbose_) std::cout << "[ReceiverAgent::Requester] Requesting " << n_contexts << " contexts" << std::endl;
    
    // Extract relative path from metadata_dir (remove leading "../datasets/" if present)
    std::string relative_metadata_path = metadata_dir_;
    size_t datasets_pos = relative_metadata_path.find("datasets/");
    if (datasets_pos != std::string::npos) {
        relative_metadata_path = relative_metadata_path.substr(datasets_pos + 9); // Skip "datasets/"
    }
    
    // 순차적으로 모든 context 요청 - SimpleContextRequest로 파일 경로만 전달
    for (int i = 0; i < n_contexts; i++) {
        const auto& ctx = metadata_["contexts"][i];
        
        // SimpleContextRequest 생성 - context_file_path만 포함
        SimpleContextRequest req;
        req.context_id = i;
        
        std::string file_path;
        if (mode_ == "kvcache") {
            file_path = ctx["kvcache_file"].get<std::string>();
        } else {
            file_path = ctx["context_file"].get<std::string>();
        }
        
        // Prepend relative metadata path to create full path from datasets root
        req.context_file_path = relative_metadata_path + "/" + file_path;
        
        // Serialize and send request
        std::vector<uint8_t> request_msg = MessageSerializer::serialize_request(req);
        if (!socket_client_->send_message(request_msg)) {
            std::cerr << "[ReceiverAgent::Requester] Failed to send request for context " << i << std::endl;
            continue;
        }
        
        if(verbose_) std::cout << "[ReceiverAgent::Requester] Requested context " << i 
                  << " (file: " << req.context_file_path << ")" << std::endl;
        
        // 요청 간 약간의 딜레이 (옵션)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    
    if(verbose_) std::cout << "[ReceiverAgent::Requester] All context requests sent" << std::endl;
}

std::string ReceiverAgent::run_aggregation() {
    // Record when aggregation starts
    auto agg_phase_start = std::chrono::high_resolution_clock::now();
    aggregation_start_time_ms_ = std::chrono::duration<double, std::milli>(agg_phase_start - request_start_time_).count();
    
    if(verbose_) std::cout << "[ReceiverAgent] === Aggregation Phase (started at " 
              << aggregation_start_time_ms_ << " ms) ===" << std::endl;
    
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
    
    if(verbose_) std::cout << "[ReceiverAgent] Aggregate prompt:\n" << aggregate_prompt << std::endl;
    
    auto agg_start = std::chrono::high_resolution_clock::now();
    std::string aggregate_response = engine_->decode(aggregate_prompt, aggregate_decoding_length);
    auto agg_end = std::chrono::high_resolution_clock::now();
    aggregation_time_ = std::chrono::duration<double, std::milli>(agg_end - agg_start).count();
    
    // Calculate end-to-end latency
    e2e_latency_ = std::chrono::duration<double, std::milli>(agg_end - request_start_time_).count();

    if(verbose_) std::cout << "[ReceiverAgent] === Final Aggregate Response ===" << std::endl;
    if(verbose_) std::cout << aggregate_response << std::endl;
    // std::cout << "[ReceiverAgent] Aggregation time: " << aggregation_time_ << "ms" << std::endl;
    
    return aggregate_response;
}

std::vector<std::shared_ptr<ContextTask>> ReceiverAgent::get_all_tasks() const {
    return queue_manager_->get_all_tasks();
}
