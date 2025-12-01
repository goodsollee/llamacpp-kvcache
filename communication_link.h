#ifndef COMMUNICATION_LINK_H
#define COMMUNICATION_LINK_H

#include <queue>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <optional>
#include "context_task.h"

/**
 * CommunicationLink: Emulates network communication between SenderAgent and ReceiverAgent
 * 
 * Provides bidirectional message queues with configurable network delay simulation:
 * - Receiver → Sender: ContextRequest messages
 * - Sender → Receiver: ContextTask messages
 */
class CommunicationLink {
public:
    CommunicationLink();
    ~CommunicationLink();
    
    // Configuration
    void set_delay_range(int min_ms, int max_ms);
    void enable_delay_simulation(bool enable);
    
    // Sender-side API
    void send_task_to_receiver(std::shared_ptr<ContextTask> task);
    std::optional<ContextRequest> receive_request_from_receiver(int timeout_ms = -1);
    
    // Receiver-side API
    void send_request_to_sender(const ContextRequest& request);
    std::shared_ptr<ContextTask> receive_task_from_sender(int timeout_ms = -1);
    
    // Shutdown and reset
    void shutdown();
    void reset();
    
private:
    // Sender → Receiver direction
    std::queue<std::shared_ptr<ContextTask>> s2r_queue_;
    std::mutex s2r_mutex_;
    std::condition_variable s2r_cv_;
    
    // Receiver → Sender direction
    std::queue<ContextRequest> r2s_queue_;
    std::mutex r2s_mutex_;
    std::condition_variable r2s_cv_;
    
    // Network simulation parameters
    int min_delay_ms_;
    int max_delay_ms_;
    bool simulate_delay_;
    bool shutdown_flag_;
    
    // Simulate network delay
    void simulate_network_delay();
};

#endif // COMMUNICATION_LINK_H
