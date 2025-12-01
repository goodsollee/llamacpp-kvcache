#ifndef RECEIVER_AGENT_H
#define RECEIVER_AGENT_H

#include <string>
#include <thread>
#include <memory>
#include <nlohmann/json.hpp>
#include "LLMEngine.h"
#include "context_queue_manager.h"
#include "context_task.h"

class CommunicationLink; // Forward declaration

class ReceiverAgent {
public:
    ReceiverAgent(const std::string& metadata_dir, 
                  const std::string& mode);
    ~ReceiverAgent();
    
    // LLMEngine 초기화
    bool init(const common_params& params);
    
    // CommunicationLink 설정
    void set_comm_link(CommunicationLink* comm_link);
    
    // Update metadata directory for next iteration
    bool update_metadata(const std::string& metadata_dir);
    
    // Reset agent state for reuse
    void reset();
    
    // Agent 시작 (processor, requester threads)
    void start();
    
    // 모든 context 처리 완료 대기
    void wait_for_completion();
    
    // Shutdown all threads (call after comm_link shutdown)
    void shutdown_threads();
    
    // Aggregation 단계 실행
    std::string run_aggregation();
    
    // 성능 통계 가져오기
    double get_total_processing_time() const { return total_processing_time_; }
    double get_aggregation_time() const { return aggregation_time_; }
    
private:
    std::unique_ptr<LLMEngine> engine_;
    std::unique_ptr<ContextQueueManager> queue_manager_;
    nlohmann::json metadata_;
    std::string metadata_dir_;
    std::string mode_;
    CommunicationLink* comm_link_;
    
    std::thread processor_thread_;
    std::thread requester_thread_;
    std::thread receiver_thread_;  // New thread for receiving tasks
    
    double total_processing_time_;
    double aggregation_time_;
    
    // Load metadata from file
    bool load_metadata();
    
    // Processor thread 로직
    void processor_loop();
    
    // Requester thread 로직 (sender에게 요청)
    void requester_loop();
    
    // Receiver thread 로직 (sender로부터 task 수신)
    void receiver_loop();
};

#endif // RECEIVER_AGENT_H
