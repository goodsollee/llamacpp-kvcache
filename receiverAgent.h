#ifndef RECEIVER_AGENT_H
#define RECEIVER_AGENT_H

#include <string>
#include <thread>
#include <memory>
#include <nlohmann/json.hpp>
#include "LLMEngine.h"
#include "context_queue_manager.h"
#include "context_task.h"

class SenderAgent; // Forward declaration

class ReceiverAgent {
public:
    ReceiverAgent(const std::string& metadata_dir, 
                  const std::string& mode, SenderAgent* sender);
    ~ReceiverAgent();
    
    // LLMEngine 초기화
    bool init(const common_params& params);
    
    // Update metadata directory for next iteration
    bool update_metadata(const std::string& metadata_dir);
    
    // Reset agent state for reuse
    void reset();
    
    // Agent 시작 (processor, requester threads)
    void start();
    
    // 모든 context 처리 완료 대기
    void wait_for_completion();
    
    // Aggregation 단계 실행
    std::string run_aggregation();
    
    // SenderAgent가 task를 전달하는 인터페이스
    void receive_task(std::shared_ptr<ContextTask> task);
    
    // 성능 통계 가져오기
    double get_total_processing_time() const { return total_processing_time_; }
    double get_aggregation_time() const { return aggregation_time_; }
    
private:
    std::unique_ptr<LLMEngine> engine_;
    std::unique_ptr<ContextQueueManager> queue_manager_;
    nlohmann::json metadata_;
    std::string metadata_dir_;
    std::string mode_;
    SenderAgent* sender_;
    
    std::thread processor_thread_;
    std::thread requester_thread_;
    
    double total_processing_time_;
    double aggregation_time_;
    
    // Load metadata from file
    bool load_metadata();
    
    // Processor thread 로직
    void processor_loop();
    
    // Requester thread 로직 (sender에게 요청)
    void requester_loop();
};

#endif // RECEIVER_AGENT_H
