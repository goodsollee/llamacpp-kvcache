#include "communication_link.h"
#include <iostream>
#include <random>
#include <chrono>
#include <thread>

CommunicationLink::CommunicationLink()
    : min_delay_ms_(1000)
    , max_delay_ms_(1400)
    , simulate_delay_(true)
    , shutdown_flag_(false)
{
    std::cout << "[CommunicationLink] Initialized with delay range: " 
              << min_delay_ms_ << "-" << max_delay_ms_ << "ms" << std::endl;
}

CommunicationLink::~CommunicationLink() {
    shutdown();
}

void CommunicationLink::set_delay_range(int min_ms, int max_ms) {
    min_delay_ms_ = min_ms;
    max_delay_ms_ = max_ms;
    std::cout << "[CommunicationLink] Updated delay range: " 
              << min_delay_ms_ << "-" << max_delay_ms_ << "ms" << std::endl;
}

void CommunicationLink::enable_delay_simulation(bool enable) {
    simulate_delay_ = enable;
    std::cout << "[CommunicationLink] Delay simulation " 
              << (enable ? "enabled" : "disabled") << std::endl;
}

void CommunicationLink::shutdown() {
    if (shutdown_flag_) return;
    
    shutdown_flag_ = true;
    s2r_cv_.notify_all();
    r2s_cv_.notify_all();
    
    std::cout << "[CommunicationLink] Shutdown" << std::endl;
}

void CommunicationLink::reset() {
    // Clear all queues
    {
        std::lock_guard<std::mutex> lock(s2r_mutex_);
        while (!s2r_queue_.empty()) {
            s2r_queue_.pop();
        }
    }
    {
        std::lock_guard<std::mutex> lock(r2s_mutex_);
        while (!r2s_queue_.empty()) {
            r2s_queue_.pop();
        }
    }
    
    // Reset shutdown flag
    shutdown_flag_ = false;
    
    std::cout << "[CommunicationLink] Reset complete" << std::endl;
}

void CommunicationLink::simulate_network_delay() {
    if (!simulate_delay_) return;
    
    static std::random_device rd;
    static std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(min_delay_ms_, max_delay_ms_);
    
    int delay_ms = dis(gen);
    std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
}

// Sender → Receiver
void CommunicationLink::send_response_to_receiver(const SimpleContextResponse& response) {
    // Simulate network delay before sending
    simulate_network_delay();
    
    {
        std::lock_guard<std::mutex> lock(s2r_mutex_);
        s2r_queue_.push(response);
    }
    s2r_cv_.notify_one();
    
    std::cout << "[CommunicationLink] Response for context " << response.context_id 
              << " sent to receiver (size: " << response.context_buffer.size() 
              << " bytes, queue size: " << s2r_queue_.size() << ")" << std::endl;
}

std::optional<SimpleContextResponse> CommunicationLink::receive_response_from_sender(int timeout_ms) {
    std::unique_lock<std::mutex> lock(s2r_mutex_);
    
    if (timeout_ms < 0) {
        // Wait indefinitely
        s2r_cv_.wait(lock, [this]() {
            return !s2r_queue_.empty() || shutdown_flag_;
        });
    } else {
        // Wait with timeout
        s2r_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this]() {
            return !s2r_queue_.empty() || shutdown_flag_;
        });
    }
    
    if (shutdown_flag_ || s2r_queue_.empty()) {
        return std::nullopt;
    }
    
    SimpleContextResponse response = s2r_queue_.front();
    s2r_queue_.pop();
    
    std::cout << "[CommunicationLink] Response for context " << response.context_id 
              << " received by receiver (size: " << response.context_buffer.size() 
              << " bytes, queue size: " << s2r_queue_.size() << ")" << std::endl;
    
    return response;
}

// Receiver → Sender
void CommunicationLink::send_request_to_sender(const SimpleContextRequest& request) {
    {
        std::lock_guard<std::mutex> lock(r2s_mutex_);
        r2s_queue_.push(request);
    }
    r2s_cv_.notify_one();
    
    std::cout << "[CommunicationLink] Request for context " << request.context_id 
              << " (file: " << request.context_file_path << ") sent to sender "
              << "(queue size: " << r2s_queue_.size() << ")" << std::endl;
}

std::optional<SimpleContextRequest> CommunicationLink::receive_request_from_receiver(int timeout_ms) {
    std::unique_lock<std::mutex> lock(r2s_mutex_);
    
    if (timeout_ms < 0) {
        // Wait indefinitely
        r2s_cv_.wait(lock, [this]() {
            return !r2s_queue_.empty() || shutdown_flag_;
        });
    } else {
        // Wait with timeout
        r2s_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this]() {
            return !r2s_queue_.empty() || shutdown_flag_;
        });
    }
    
    if (shutdown_flag_ || r2s_queue_.empty()) {
        return std::nullopt;
    }
    
    SimpleContextRequest request = r2s_queue_.front();
    r2s_queue_.pop();
    
    std::cout << "[CommunicationLink] Request for context " << request.context_id 
              << " (file: " << request.context_file_path << ") received by sender "
              << "(queue size: " << r2s_queue_.size() << ")" << std::endl;
    
    return request;
}
