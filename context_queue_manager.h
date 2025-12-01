#ifndef CONTEXT_QUEUE_MANAGER_H
#define CONTEXT_QUEUE_MANAGER_H

#include "context_task.h"
#include <queue>
#include <unordered_map>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <vector>

class ContextQueueManager {
public:
    ContextQueueManager(int total_contexts, bool verbose = true);
    ~ContextQueueManager();
    
    // FileSender thread에서 호출: 파일 도착했을 때
    void add_ready_task(std::shared_ptr<ContextTask> task);
    
    // ContextProcessor thread에서 호출: 처리할 task 가져오기 (blocking)
    std::shared_ptr<ContextTask> get_next_task();
    
    // ContextProcessor thread에서 호출: 처리 완료 표시
    void mark_completed(int context_id, const std::string& response);
    
    // Main thread에서 호출: 모든 context 완료 대기
    void wait_for_all_completed();
    
    // Check if all contexts are completed
    bool is_all_completed() const;
    
    // 완료된 context들의 response 가져오기 (context_id 순서대로)
    std::vector<std::string> get_all_responses();
    
    // Get all tasks (for timing information)
    std::vector<std::shared_ptr<ContextTask>> get_all_tasks() const;
    
    // 종료 신호
    void shutdown();
    
private:
    int total_contexts_;
    std::atomic<int> completed_count_;
    
    std::queue<std::shared_ptr<ContextTask>> ready_queue_;
    std::unordered_map<int, std::shared_ptr<ContextTask>> all_tasks_;
    
    std::mutex queue_mutex_;
    std::condition_variable cv_ready_;      // task가 ready되었음을 알림
    std::condition_variable cv_completed_;  // 모든 task 완료 알림
    
    std::atomic<bool> shutdown_flag_;
    bool verbose_;
};

#endif // CONTEXT_QUEUE_MANAGER_H
