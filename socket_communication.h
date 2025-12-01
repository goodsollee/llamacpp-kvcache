#ifndef SOCKET_COMMUNICATION_H
#define SOCKET_COMMUNICATION_H

#include <string>
#include <vector>
#include <cstdint>
#include <optional>
#include <atomic>

/**
 * SocketServer: TCP server for Sender agent
 * 
 * Usage:
 *   SocketServer server(8080);
 *   server.start();  // Listen and accept one client connection
 *   server.send_message(data);
 *   auto msg = server.receive_message();
 *   server.stop();
 */
class SocketServer {
public:
    explicit SocketServer(int port);
    ~SocketServer();
    
    // Start server (listen and accept one client)
    bool start();
    
    // Stop server and close connections
    void stop();
    
    // Send message (blocking)
    bool send_message(const std::vector<uint8_t>& message);
    
    // Receive message (blocking with optional timeout)
    // Returns nullopt on timeout or error
    std::optional<std::vector<uint8_t>> receive_message(int timeout_ms = -1);
    
    // Check if server is connected to a client
    bool is_connected() const { return client_fd_ != -1; }
    
private:
    int server_fd_;
    int client_fd_;
    int port_;
    std::atomic<bool> shutdown_flag_;
    
    // Helper: send exact number of bytes
    bool send_exact(const uint8_t* data, size_t size);
    
    // Helper: receive exact number of bytes
    bool receive_exact(uint8_t* data, size_t size, int timeout_ms);
};

/**
 * SocketClient: TCP client for Receiver agent
 * 
 * Usage:
 *   SocketClient client("localhost", 8080);
 *   client.connect();
 *   client.send_message(data);
 *   auto msg = client.receive_message();
 *   client.disconnect();
 */
class SocketClient {
public:
    SocketClient(const std::string& host, int port);
    ~SocketClient();
    
    // Connect to server
    bool connect();
    
    // Disconnect from server
    void disconnect();
    
    // Send message (blocking)
    bool send_message(const std::vector<uint8_t>& message);
    
    // Receive message (blocking with optional timeout)
    // Returns nullopt on timeout or error
    std::optional<std::vector<uint8_t>> receive_message(int timeout_ms = -1);
    
    // Check if connected
    bool is_connected() const { return socket_fd_ != -1; }
    
private:
    int socket_fd_;
    std::string host_;
    int port_;
    std::atomic<bool> shutdown_flag_;
    
    // Helper: send exact number of bytes
    bool send_exact(const uint8_t* data, size_t size);
    
    // Helper: receive exact number of bytes
    bool receive_exact(uint8_t* data, size_t size, int timeout_ms);
};

#endif // SOCKET_COMMUNICATION_H
