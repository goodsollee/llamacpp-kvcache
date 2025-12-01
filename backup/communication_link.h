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
 * - Receiver → Sender: SimpleContextRequest messages (context_id, file_path)
 * - Sender → Receiver: SimpleContextResponse messages (context_id, buffer)
 */
class CommunicationLink {
public:
    CommunicationLink();
    ~CommunicationLink();
    
    // Configuration
    void set_delay_range(int min_ms, int max_ms);
    void enable_delay_simulation(bool enable);
    
    // Sender-side API
    void send_response_to_receiver(const SimpleContextResponse& response);
    std::optional<SimpleContextRequest> receive_request_from_receiver(int timeout_ms = -1);
    
    // Receiver-side API
    void send_request_to_sender(const SimpleContextRequest& request);
    std::optional<SimpleContextResponse> receive_response_from_sender(int timeout_ms = -1);
    
    // Shutdown and reset
    void shutdown();
    void reset();
    
private:
    // Sender → Receiver direction
    std::queue<SimpleContextResponse> s2r_queue_;
    std::mutex s2r_mutex_;
    std::condition_variable s2r_cv_;
    
    // Receiver → Sender direction
    std::queue<SimpleContextRequest> r2s_queue_;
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
