#include "senderAgent.h"
#include "receiverAgent.h"
#include "experiment_utils.h"
#include <fstream>
#include <iostream>
#include <random>
#include <chrono>

using json = nlohmann::json;

SenderAgent::SenderAgent(const std::string& metadata_dir, const std::string& mode)
    : metadata_dir_(metadata_dir)
    , mode_(mode)
    , receiver_(nullptr)
    , shutdown_flag_(false)
{
    if (!load_metadata()) {
        fprintf(stderr, "[SenderAgent] Failed to load metadata\n");
    }
}

SenderAgent::~SenderAgent() {
    shutdown();
}

bool SenderAgent::update_metadata(const std::string& metadata_dir) {
    metadata_dir_ = metadata_dir;
    return load_metadata();
}

void SenderAgent::reset() {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    // Clear the request queue
    while (!request_queue_.empty()) {
        request_queue_.pop();
    }
}

bool SenderAgent::load_metadata() {
    std::string metadata_path = metadata_dir_ + "/metadata.json";
    std::ifstream f(metadata_path);
    if (!f.is_open()) {
        fprintf(stderr, "[SenderAgent] Failed to open metadata: %s\n", metadata_path.c_str());
        return false;
    }
    metadata_ = json::parse(f);
    f.close();
    
    std::cout << "[SenderAgent] Loaded metadata with " 
              << metadata_["n_contexts"] << " contexts" << std::endl;
    return true;
}

void SenderAgent::set_receiver(ReceiverAgent* receiver) {
    receiver_ = receiver;
}

void SenderAgent::start() {
    shutdown_flag_ = false;
    listener_thread_ = std::thread(&SenderAgent::listener_loop, this);
    std::cout << "[SenderAgent] Started listener thread" << std::endl;
}

void SenderAgent::shutdown() {
    if (shutdown_flag_) return;
    
    shutdown_flag_ = true;
    queue_cv_.notify_all();
    
    if (listener_thread_.joinable()) {
        listener_thread_.join();
    }
    std::cout << "[SenderAgent] Shutdown complete" << std::endl;
}

void SenderAgent::request_context(int context_id) {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    request_queue_.push(context_id);
    queue_cv_.notify_one();
    std::cout << "[SenderAgent] Received request for context " << context_id << std::endl;
}

void SenderAgent::listener_loop() {
    std::random_device rd;
    std::mt19937 g(rd());
    
    while (!shutdown_flag_) {
        int context_id = -1;
        
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this]() {
                return !request_queue_.empty() || shutdown_flag_;
            });
            
            if (shutdown_flag_) break;
            
            if (!request_queue_.empty()) {
                context_id = request_queue_.front();
                request_queue_.pop();
            }
        }
        
        if (context_id >= 0) {
            // Network delay simulation (1000~1400ms)
            int delay_ms = 1000 + (g() % 400);
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            
            // Load context and send to receiver
            auto task = load_context(context_id);
            if (task && receiver_) {
                receiver_->receive_task(task);
                std::cout << "[SenderAgent] Sent context " << context_id 
                          << " to receiver (delay: " << delay_ms << "ms)" << std::endl;
            }
        }
    }
    
    std::cout << "[SenderAgent] Listener loop exited" << std::endl;
}

std::shared_ptr<ContextTask> SenderAgent::load_context(int context_id) {
    if (context_id < 0 || context_id >= metadata_["n_contexts"].get<int>()) {
        fprintf(stderr, "[SenderAgent] Invalid context_id: %d\n", context_id);
        return nullptr;
    }
    
    const auto& ctx = metadata_["contexts"][context_id];
    std::string query_file = metadata_dir_ + "/" + ctx["query_file"].get<std::string>();
    int decoding_length = ctx["decoding_length"];
    
    auto task = std::make_shared<ContextTask>(context_id, decoding_length);
    task->query_content = read_text(query_file);
    
    if (mode_ == "kvcache") {
        // Load kvcache file into buffer
        std::string kvcache_file = metadata_dir_ + "/" + ctx["kvcache_file"].get<std::string>();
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
        std::string context_file = metadata_dir_ + "/" + ctx["context_file"].get<std::string>();
        task->context_content = read_text(context_file);
        task->kvcache_buffer.clear();  // No kvcache in raw mode
    }
    
    task->status = ContextTask::READY;
    return task;
}
