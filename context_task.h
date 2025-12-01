#ifndef CONTEXT_TASK_H
#define CONTEXT_TASK_H

#include <string>
#include <atomic>
#include <vector>

// Simplified request: Receiver → Sender (only context file path)
struct SimpleContextRequest {
    int context_id;
    std::string context_file_path;  // Path to context or kvcache file
};

// Simplified response: Sender → Receiver (only file buffer)
struct SimpleContextResponse {
    int context_id;
    std::vector<uint8_t> context_buffer;  // File contents
};

struct ContextTask {
    int context_id;
    std::string context_content;
    std::string query_content;
    int decoding_length;
    std::vector<uint8_t> kvcache_buffer;  // For kvcache mode
    
    enum Status { 
        PENDING,      // 아직 파일 도착 안함
        READY,        // 파일 도착, 처리 대기
        PROCESSING,   // 현재 처리 중
        COMPLETED     // 처리 완료
    };
    
    std::atomic<Status> status;
    std::string response;  // decode 결과 저장
    
    double arrival_time_ms;       // Time when context arrived (ms from request start)
    double compute_complete_time_ms;  // Time when compute finished (ms from request start)
    
    ContextTask(int id, int decode_len) 
        : context_id(id), decoding_length(decode_len), status(PENDING),
          arrival_time_ms(-1.0), compute_complete_time_ms(-1.0) {}
};

#endif // CONTEXT_TASK_H
