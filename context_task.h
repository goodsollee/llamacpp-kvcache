#ifndef CONTEXT_TASK_H
#define CONTEXT_TASK_H

#include <string>
#include <atomic>
#include <vector>

// Request structure sent from ReceiverAgent to SenderAgent
struct ContextRequest {
    int context_id;
    std::string query_file;      // Query file path (relative to base_dir)
    std::string context_file;    // Context file path for raw mode
    std::string kvcache_file;    // KVCache file path for kvcache mode
    int decoding_length;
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
    
    ContextTask(int id, int decode_len) 
        : context_id(id), decoding_length(decode_len), status(PENDING) {}
};

#endif // CONTEXT_TASK_H
