#ifndef SENDER_AGENT_H
#define SENDER_AGENT_H

#include <string>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include "context_task.h"

class SocketServer; // Forward declaration

class SenderAgent {
public:
    SenderAgent(const std::string& base_dir);
    ~SenderAgent();
    
    // SocketServer 설정
    void set_socket_server(SocketServer* socket_server);
    
    // Update base directory for next iteration
    void update_base_dir(const std::string& base_dir);
    
    // Reset agent state for reuse
    void reset();
    
    // Agent 시작 (listener thread)
    void start();
    
    // Agent 종료
    void shutdown();
    
private:
    std::string base_dir_;  // Base directory for file loading
    std::string mode_;
    SocketServer* socket_server_;
    
    std::atomic<bool> shutdown_flag_;
    
    std::thread listener_thread_;
    
    // 요청 처리 루프
    void listener_loop();
    
    // 파일을 buffer로 읽기
    std::vector<uint8_t> read_file_to_buffer(const std::string& file_path);
};

#endif // SENDER_AGENT_H
