#include "message_serializer.h"
#include <cstring>
#include <stdexcept>

// Write uint32_t in network byte order (big-endian)
void MessageSerializer::write_uint32(std::vector<uint8_t>& buffer, uint32_t value) {
    buffer.push_back((value >> 24) & 0xFF);
    buffer.push_back((value >> 16) & 0xFF);
    buffer.push_back((value >> 8) & 0xFF);
    buffer.push_back(value & 0xFF);
}

// Write string as [length(4)] [data(N)]
void MessageSerializer::write_string(std::vector<uint8_t>& buffer, const std::string& str) {
    write_uint32(buffer, static_cast<uint32_t>(str.size()));
    buffer.insert(buffer.end(), str.begin(), str.end());
}

// Write bytes as [length(4)] [data(N)]
void MessageSerializer::write_bytes(std::vector<uint8_t>& buffer, const std::vector<uint8_t>& data) {
    write_uint32(buffer, static_cast<uint32_t>(data.size()));
    buffer.insert(buffer.end(), data.begin(), data.end());
}

// Read uint32_t from network byte order
uint32_t MessageSerializer::read_uint32(const uint8_t* data, size_t& offset) {
    uint32_t value = (static_cast<uint32_t>(data[offset]) << 24) |
                     (static_cast<uint32_t>(data[offset + 1]) << 16) |
                     (static_cast<uint32_t>(data[offset + 2]) << 8) |
                     static_cast<uint32_t>(data[offset + 3]);
    offset += 4;
    return value;
}

// Read string
std::string MessageSerializer::read_string(const uint8_t* data, size_t& offset) {
    uint32_t length = read_uint32(data, offset);
    std::string str(reinterpret_cast<const char*>(data + offset), length);
    offset += length;
    return str;
}

// Read bytes
std::vector<uint8_t> MessageSerializer::read_bytes(const uint8_t* data, size_t& offset, size_t length) {
    std::vector<uint8_t> bytes(data + offset, data + offset + length);
    offset += length;
    return bytes;
}

// Serialize request: [type(4)] [payload_size(4)] [context_id(4)] [path_length(4)] [path_string(N)]
std::vector<uint8_t> MessageSerializer::serialize_request(const SimpleContextRequest& request) {
    std::vector<uint8_t> buffer;
    
    // Calculate payload size
    uint32_t payload_size = 4 + 4 + static_cast<uint32_t>(request.context_file_path.size());
    
    // Write header
    write_uint32(buffer, static_cast<uint32_t>(MessageType::CONTEXT_REQUEST));
    write_uint32(buffer, payload_size);
    
    // Write payload
    write_uint32(buffer, static_cast<uint32_t>(request.context_id));
    write_string(buffer, request.context_file_path);
    
    return buffer;
}

// Serialize response: [type(4)] [payload_size(4)] [context_id(4)] [buffer_length(4)] [buffer_data(N)]
std::vector<uint8_t> MessageSerializer::serialize_response(const SimpleContextResponse& response) {
    std::vector<uint8_t> buffer;
    
    // Calculate payload size
    uint32_t payload_size = 4 + 4 + static_cast<uint32_t>(response.context_buffer.size());
    
    // Write header
    write_uint32(buffer, static_cast<uint32_t>(MessageType::CONTEXT_RESPONSE));
    write_uint32(buffer, payload_size);
    
    // Write payload
    write_uint32(buffer, static_cast<uint32_t>(response.context_id));
    write_bytes(buffer, response.context_buffer);
    
    return buffer;
}

// Deserialize request
SimpleContextRequest MessageSerializer::deserialize_request(const std::vector<uint8_t>& buffer) {
    if (buffer.size() < 8) {
        throw std::runtime_error("Buffer too small for message header");
    }
    
    size_t offset = 0;
    uint32_t message_type = read_uint32(buffer.data(), offset);
    uint32_t payload_size = read_uint32(buffer.data(), offset);
    
    if (message_type != static_cast<uint32_t>(MessageType::CONTEXT_REQUEST)) {
        throw std::runtime_error("Invalid message type for request");
    }
    
    if (buffer.size() < 8 + payload_size) {
        throw std::runtime_error("Buffer size mismatch");
    }
    
    SimpleContextRequest request;
    request.context_id = static_cast<int>(read_uint32(buffer.data(), offset));
    request.context_file_path = read_string(buffer.data(), offset);
    
    return request;
}

// Deserialize response
SimpleContextResponse MessageSerializer::deserialize_response(const std::vector<uint8_t>& buffer) {
    if (buffer.size() < 8) {
        throw std::runtime_error("Buffer too small for message header");
    }
    
    size_t offset = 0;
    uint32_t message_type = read_uint32(buffer.data(), offset);
    uint32_t payload_size = read_uint32(buffer.data(), offset);
    
    if (message_type != static_cast<uint32_t>(MessageType::CONTEXT_RESPONSE)) {
        throw std::runtime_error("Invalid message type for response");
    }
    
    if (buffer.size() < 8 + payload_size) {
        throw std::runtime_error("Buffer size mismatch");
    }
    
    SimpleContextResponse response;
    response.context_id = static_cast<int>(read_uint32(buffer.data(), offset));
    
    uint32_t buffer_length = read_uint32(buffer.data(), offset);
    response.context_buffer = read_bytes(buffer.data(), offset, buffer_length);
    
    return response;
}

// Get message type from buffer
MessageType MessageSerializer::get_message_type(const std::vector<uint8_t>& buffer) {
    if (buffer.size() < 4) {
        throw std::runtime_error("Buffer too small to read message type");
    }
    
    size_t offset = 0;
    uint32_t type = read_uint32(buffer.data(), offset);
    return static_cast<MessageType>(type);
}
