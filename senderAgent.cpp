#include "senderAgent.h"
#include "communication_link.h"
#include "experiment_utils.h"
#include <fstream>
#include <iostream>
#include <random>
#include <chrono>

SenderAgent::SenderAgent(const std::string& base_dir, const std::string& mode)
    : base_dir_(base_dir)
    , mode_(mode)
    , comm_link_(nullptr)
    , shutdown_flag_(false)
{
    std::cout << "[SenderAgent] Initialized with base_dir: " << base_dir_ << std::endl;
}

SenderAgent::~SenderAgent() {
    shutdown();
}

void SenderAgent::update_base_dir(const std::string& base_dir) {
    base_dir_ = base_dir;
    std::cout << "[SenderAgent] Updated base_dir to: " << base_dir_ << std::endl;
}

void SenderAgent::reset() {
    // No internal queue to reset anymore
    // All state managed by CommunicationLink
}

void SenderAgent::set_comm_link(CommunicationLink* comm_link) {
    comm_link_ = comm_link;
}

void SenderAgent::start() {
    shutdown_flag_ = false;
    listener_thread_ = std::thread(&SenderAgent::listener_loop, this);
    std::cout << "[SenderAgent] Started listener thread" << std::endl;
}

void SenderAgent::shutdown() {
    if (shutdown_flag_) return;
    
    shutdown_flag_ = true;
    
    if (listener_thread_.joinable()) {
        listener_thread_.join();
    }
    std::cout << "[SenderAgent] Shutdown complete" << std::endl;
}

void SenderAgent::listener_loop() {
    while (!shutdown_flag_) {
        // Receive request from receiver via communication link
        auto request_opt = comm_link_->receive_request_from_receiver();
        
        if (!request_opt.has_value()) {
            // Shutdown signal
            std::cout << "[SenderAgent] Listener loop exiting" << std::endl;
            break;
        }
        
        ContextRequest request = request_opt.value();
        std::cout << "[SenderAgent] Received request for context " << request.context_id << std::endl;
        
        // Load context from files
        auto task = load_context(request);
        if (task && comm_link_) {
            // Calculate total bytes sent
            size_t total_bytes = task->query_content.size() + 
                                task->context_content.size() + 
                                task->kvcache_buffer.size();
            
            // Send task to receiver via communication link (with network delay)
            comm_link_->send_task_to_receiver(task);
            std::cout << "[SenderAgent] Sent context " << request.context_id
                      << " to receiver (size: " << total_bytes << " bytes)" << std::endl;
        }
    }
    
    std::cout << "[SenderAgent] Listener loop exited" << std::endl;
}

std::shared_ptr<ContextTask> SenderAgent::load_context(const ContextRequest& request) {
    auto task = std::make_shared<ContextTask>(request.context_id, request.decoding_length);
    
    // Load query file
    std::string query_file = base_dir_ + "/" + request.query_file;
    task->query_content = read_text(query_file);
    
    if (mode_ == "kvcache") {
        // Load kvcache file into buffer
        std::string kvcache_file = base_dir_ + "/" + request.kvcache_file;
        FILE* fp = fopen(kvcache_file.c_str(), "rb");
        if (!fp) {
            fprintf(stderr, "[SenderAgent] Error: failed to open kvcache file %s\n", kvcache_file.c_str());
            return nullptr;
        }
        fseek(fp, 0, SEEK_END);
        size_t file_size = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        task->kvcache_buffer.resize(file_size);
        size_t read_size = fread(task->kvcache_buffer.data(), 1, file_size, fp);
        fclose(fp);
        
        if (read_size != file_size) {
            fprintf(stderr, "[SenderAgent] Error: failed to read kvcache file completely\n");
            return nullptr;
        }
        task->context_content = "";  // No context content in kvcache mode
    } else {
        // Raw mode: load context text file
        std::string context_file = base_dir_ + "/" + request.context_file;
        task->context_content = read_text(context_file);
        task->kvcache_buffer.clear();  // No kvcache in raw mode
    }
    
    task->status = ContextTask::READY;
    return task;
}
