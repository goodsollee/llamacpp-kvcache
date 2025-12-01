#ifndef SENDER_AGENT_H
#define SENDER_AGENT_H

#include <string>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include "context_task.h"

class CommunicationLink; // Forward declaration

class SenderAgent {
public:
    SenderAgent(const std::string& base_dir, const std::string& mode);
    ~SenderAgent();
    
    // CommunicationLink 설정
    void set_comm_link(CommunicationLink* comm_link);
    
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
    CommunicationLink* comm_link_;
    
    std::atomic<bool> shutdown_flag_;
    
    std::thread listener_thread_;
    
    // 요청 처리 루프
    void listener_loop();
    
    // Context 파일 로드 (ContextRequest 기반)
    std::shared_ptr<ContextTask> load_context(const ContextRequest& request);
};

#endif // SENDER_AGENT_H
