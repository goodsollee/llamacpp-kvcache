#ifndef MESSAGE_SERIALIZER_H
#define MESSAGE_SERIALIZER_H

#include <vector>
#include <cstdint>
#include "context_task.h"

/**
 * MessageSerializer: Serializes and deserializes messages for socket communication
 * 
 * Message format:
 * - Header: [4 bytes: message_type] [4 bytes: payload_size]
 * - Payload: message-specific data
 * 
 * Request format (Receiver -> Sender):
 *   [context_id(4)] [path_length(4)] [path_string(N)]
 * 
 * Response format (Sender -> Receiver):
 *   [context_id(4)] [buffer_length(4)] [buffer_data(N)]
 */

enum class MessageType : uint32_t {
    CONTEXT_REQUEST = 1,
    CONTEXT_RESPONSE = 2
};

class MessageSerializer {
public:
    // Serialize messages to byte buffer
    static std::vector<uint8_t> serialize_request(const SimpleContextRequest& request);
    static std::vector<uint8_t> serialize_response(const SimpleContextResponse& response);
    
    // Deserialize byte buffer to messages
    static SimpleContextRequest deserialize_request(const std::vector<uint8_t>& buffer);
    static SimpleContextResponse deserialize_response(const std::vector<uint8_t>& buffer);
    
    // Get message type from buffer (reads first 4 bytes)
    static MessageType get_message_type(const std::vector<uint8_t>& buffer);
    
private:
    // Helper functions for writing primitive types
    static void write_uint32(std::vector<uint8_t>& buffer, uint32_t value);
    static void write_string(std::vector<uint8_t>& buffer, const std::string& str);
    static void write_bytes(std::vector<uint8_t>& buffer, const std::vector<uint8_t>& data);
    
    // Helper functions for reading primitive types
    static uint32_t read_uint32(const uint8_t* data, size_t& offset);
    static std::string read_string(const uint8_t* data, size_t& offset);
    static std::vector<uint8_t> read_bytes(const uint8_t* data, size_t& offset, size_t length);
};

#endif // MESSAGE_SERIALIZER_H
