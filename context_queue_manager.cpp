#include "context_queue_manager.h"
#include <iostream>

ContextQueueManager::ContextQueueManager(int total_contexts, bool verbose)
    : total_contexts_(total_contexts),
      completed_count_(0),
      shutdown_flag_(false),
      verbose_(verbose) {
}

ContextQueueManager::~ContextQueueManager() {
    shutdown();
}

void ContextQueueManager::add_ready_task(std::shared_ptr<ContextTask> task) {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        
        // Store in all_tasks map
        all_tasks_[task->context_id] = task;
        
        // Add to ready queue
        ready_queue_.push(task);
        
        if(verbose_) std::cout << "[QueueManager] Task " << task->context_id 
                  << " added to ready queue (queue size: " << ready_queue_.size() << ")" << std::endl;
    }
    
    // Notify waiting processor thread
    cv_ready_.notify_one();
}

std::shared_ptr<ContextTask> ContextQueueManager::get_next_task() {
    std::unique_lock<std::mutex> lock(queue_mutex_);
    
    // Wait until queue has task or shutdown
    cv_ready_.wait(lock, [this]() {
        return !ready_queue_.empty() || shutdown_flag_.load();
    });
    
    // Check if shutdown
    if (shutdown_flag_.load() && ready_queue_.empty()) {
        return nullptr;
    }
    
    // Get task from queue
    auto task = ready_queue_.front();
    ready_queue_.pop();
    
    task->status = ContextTask::PROCESSING;
    
    if(verbose_) std::cout << "[QueueManager] Task " << task->context_id 
              << " retrieved from queue (remaining: " << ready_queue_.size() << ")" << std::endl;
    
    return task;
}

void ContextQueueManager::mark_completed(int context_id, const std::string& response) {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        
        auto it = all_tasks_.find(context_id);
        if (it != all_tasks_.end()) {
            it->second->response = response;
            it->second->status = ContextTask::COMPLETED;
        }
    }
    
    int current_count = ++completed_count_;
    
    if(verbose_) std::cout << "[QueueManager] Task " << context_id 
              << " marked completed (" << current_count << "/" << total_contexts_ << ")" << std::endl;
    
    // Notify if all completed
    if (current_count == total_contexts_) {
        cv_completed_.notify_all();
    }
}

void ContextQueueManager::wait_for_all_completed() {
    std::unique_lock<std::mutex> lock(queue_mutex_);
    
    cv_completed_.wait(lock, [this]() {
        return completed_count_.load() >= total_contexts_;
    });
    
    if(verbose_) std::cout << "[QueueManager] All tasks completed!" << std::endl;
}

bool ContextQueueManager::is_all_completed() const {
    return completed_count_.load() >= total_contexts_;
}

std::vector<std::string> ContextQueueManager::get_all_responses() {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    
    std::vector<std::string> responses(total_contexts_);
    
    for (const auto& pair : all_tasks_) {
        int id = pair.first;
        const auto& task = pair.second;
        
        if (id >= 0 && id < total_contexts_) {
            responses[id] = task->response;
        }
    }
    
    return responses;
}

std::vector<std::shared_ptr<ContextTask>> ContextQueueManager::get_all_tasks() const {
    std::lock_guard<std::mutex> lock(const_cast<std::mutex&>(queue_mutex_));
    
    std::vector<std::shared_ptr<ContextTask>> tasks(total_contexts_);
    for (const auto& pair : all_tasks_) {
        if (pair.first < total_contexts_) {
            tasks[pair.first] = pair.second;
        }
    }
    return tasks;
}

void ContextQueueManager::shutdown() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        shutdown_flag_ = true;
    }
    
    cv_ready_.notify_all();
    cv_completed_.notify_all();
}
