#include "senderAgent.h"
#include "socket_communication.h"
#include "message_serializer.h"
#include "utils.h"
#include <fstream>
#include <iostream>
#include <random>
#include <chrono>

SenderAgent::SenderAgent(const std::string& base_dir)
    : base_dir_(base_dir)
    , socket_server_(nullptr)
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

void SenderAgent::set_socket_server(SocketServer* socket_server) {
    socket_server_ = socket_server;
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
        // Receive request from receiver via socket
        auto message_opt = socket_server_->receive_message(1000);  // 1 second timeout
        
        if (!message_opt.has_value()) {
            // Timeout or error - check shutdown flag
            if (shutdown_flag_) {
                std::cout << "[SenderAgent] Listener loop exiting" << std::endl;
                break;
            }
            // Check if connection is lost
            if (!socket_server_->is_connected()) {
                std::cout << "[SenderAgent] Connection lost, exiting listener loop" << std::endl;
                break;
            }
            continue;  // Timeout, retry
        }
        
        // Deserialize request
        SimpleContextRequest request;
        try {
            request = MessageSerializer::deserialize_request(message_opt.value());
        } catch (const std::exception& e) {
            std::cerr << "[SenderAgent] Failed to deserialize request: " << e.what() << std::endl;
            continue;
        }
        
        std::cout << "[SenderAgent] Received request for context " << request.context_id 
                  << " (file: " << request.context_file_path << ")" << std::endl;
        
        // Read file to buffer
        std::string file_path = base_dir_ + "/" + request.context_file_path;
        std::vector<uint8_t> buffer = read_file_to_buffer(file_path);
        
        if (!buffer.empty() && socket_server_) {
            // Send response to receiver via socket
            SimpleContextResponse response;
            response.context_id = request.context_id;
            response.context_buffer = std::move(buffer);
            
            // Serialize and send
            std::vector<uint8_t> response_msg = MessageSerializer::serialize_response(response);
            if (socket_server_->send_message(response_msg)) {
                std::cout << "[SenderAgent] Sent context " << request.context_id
                          << " to receiver (size: " << response.context_buffer.size() << " bytes)" << std::endl;
            } else {
                std::cerr << "[SenderAgent] Failed to send response for context " << request.context_id << std::endl;
                // Connection lost, exit loop
                std::cout << "[SenderAgent] Connection lost, exiting listener loop" << std::endl;
                break;
            }
        } else {
            std::cerr << "[SenderAgent] Failed to read file: " << file_path << std::endl;
        }
    }
    
    std::cout << "[SenderAgent] Listener loop exited" << std::endl;
}

std::vector<uint8_t> SenderAgent::read_file_to_buffer(const std::string& file_path) {
    FILE* fp = fopen(file_path.c_str(), "rb");
    if (!fp) {
        fprintf(stderr, "[SenderAgent] Error: failed to open file %s\n", file_path.c_str());
        return {};
    }
    
    fseek(fp, 0, SEEK_END);
    size_t file_size = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    
    std::vector<uint8_t> buffer(file_size);
    size_t read_size = fread(buffer.data(), 1, file_size, fp);
    fclose(fp);
    
    if (read_size != file_size) {
        fprintf(stderr, "[SenderAgent] Error: failed to read file completely: %s\n", file_path.c_str());
        return {};
    }
    
    return buffer;
}
