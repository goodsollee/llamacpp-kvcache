#ifndef SENDER_AGENT_H
#define SENDER_AGENT_H

#include <string>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <nlohmann/json.hpp>
#include "context_task.h"

class ReceiverAgent; // Forward declaration

class SenderAgent {
public:
    SenderAgent(const std::string& metadata_dir, const std::string& mode);
    ~SenderAgent();
    
    // ReceiverAgent 참조 설정
    void set_receiver(ReceiverAgent* receiver);
    
    // Update metadata directory for next iteration
    bool update_metadata(const std::string& metadata_dir);
    
    // Reset agent state for reuse
    void reset();
    
    // Agent 시작 (listener thread)
    void start();
    
    // Agent 종료
    void shutdown();
    
    // ReceiverAgent가 context를 요청하는 인터페이스
    void request_context(int context_id);
    
private:
    std::string metadata_dir_;
    std::string mode_;
    nlohmann::json metadata_;
    ReceiverAgent* receiver_;
    
    std::queue<int> request_queue_;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::atomic<bool> shutdown_flag_;
    
    std::thread listener_thread_;
    
    // 요청 처리 루프
    void listener_loop();
    
    // Context 파일 로드
    std::shared_ptr<ContextTask> load_context(int context_id);
    
    // Load metadata from file
    bool load_metadata();
};

#endif // SENDER_AGENT_H
