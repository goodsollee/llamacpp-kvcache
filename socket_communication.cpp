#include "socket_communication.h"
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>
#include <cstring>
#include <iostream>
#include <stdexcept>

// ============================================================================
// SocketServer Implementation
// ============================================================================

SocketServer::SocketServer(int port) 
    : server_fd_(-1), client_fd_(-1), port_(port), shutdown_flag_(false) {
}

SocketServer::~SocketServer() {
    stop();
}

bool SocketServer::start() {
    // Create socket
    server_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd_ < 0) {
        std::cerr << "[SocketServer] Failed to create socket: " << strerror(errno) << std::endl;
        return false;
    }
    
    // Set socket options (reuse address)
    int opt = 1;
    if (setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0) {
        std::cerr << "[SocketServer] Failed to set SO_REUSEADDR: " << strerror(errno) << std::endl;
        close(server_fd_);
        server_fd_ = -1;
        return false;
    }
    
    // Disable Nagle's algorithm for low latency
    if (setsockopt(server_fd_, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt)) < 0) {
        std::cerr << "[SocketServer] Warning: Failed to set TCP_NODELAY" << std::endl;
    }
    
    // Bind to port
    struct sockaddr_in address;
    memset(&address, 0, sizeof(address));
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = INADDR_ANY;
    address.sin_port = htons(port_);
    
    if (bind(server_fd_, (struct sockaddr*)&address, sizeof(address)) < 0) {
        std::cerr << "[SocketServer] Failed to bind to port " << port_ 
                  << ": " << strerror(errno) << std::endl;
        close(server_fd_);
        server_fd_ = -1;
        return false;
    }
    
    // Listen for connections
    if (listen(server_fd_, 1) < 0) {
        std::cerr << "[SocketServer] Failed to listen: " << strerror(errno) << std::endl;
        close(server_fd_);
        server_fd_ = -1;
        return false;
    }
    
    std::cout << "[SocketServer] Listening on port " << port_ << "..." << std::endl;
    
    // Accept one client connection with timeout polling
    struct sockaddr_in client_addr;
    socklen_t client_len = sizeof(client_addr);
    
    // Set server socket to non-blocking for accept
    int flags = fcntl(server_fd_, F_GETFL, 0);
    fcntl(server_fd_, F_SETFL, flags | O_NONBLOCK);
    
    // Poll for incoming connection with timeout
    while (!shutdown_flag_) {
        struct pollfd pfd;
        pfd.fd = server_fd_;
        pfd.events = POLLIN;
        
        int ret = poll(&pfd, 1, 1000);  // 1 second timeout
        if (ret < 0) {
            if (errno == EINTR) continue;
            std::cerr << "[SocketServer] Poll failed: " << strerror(errno) << std::endl;
            close(server_fd_);
            server_fd_ = -1;
            return false;
        }
        if (ret == 0) continue;  // Timeout, check shutdown flag
        
        // Connection available
        client_fd_ = accept(server_fd_, (struct sockaddr*)&client_addr, &client_len);
        if (client_fd_ >= 0) break;
        
        if (errno != EAGAIN && errno != EWOULDBLOCK) {
            std::cerr << "[SocketServer] Failed to accept connection: " << strerror(errno) << std::endl;
            close(server_fd_);
            server_fd_ = -1;
            return false;
        }
    }
    
    if (shutdown_flag_) {
        close(server_fd_);
        server_fd_ = -1;
        return false;
    }
    
    // Restore blocking mode
    fcntl(server_fd_, F_SETFL, flags);
    
    // Disable Nagle's algorithm on client socket
    if (setsockopt(client_fd_, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt)) < 0) {
        std::cerr << "[SocketServer] Warning: Failed to set TCP_NODELAY on client" << std::endl;
    }
    
    std::cout << "[SocketServer] Client connected from " 
              << inet_ntoa(client_addr.sin_addr) << ":" << ntohs(client_addr.sin_port) 
              << std::endl;
    
    return true;
}

void SocketServer::stop() {
    shutdown_flag_ = true;
    
    if (client_fd_ >= 0) {
        close(client_fd_);
        client_fd_ = -1;
    }
    
    if (server_fd_ >= 0) {
        close(server_fd_);
        server_fd_ = -1;
    }
}

bool SocketServer::send_exact(const uint8_t* data, size_t size) {
    size_t sent = 0;
    while (sent < size) {
        ssize_t n = send(client_fd_, data + sent, size - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            static bool error_printed = false;
            if (!error_printed) {
                std::cerr << "[SocketServer] Send failed: " << strerror(errno) << std::endl;
                error_printed = true;
            }
            return false;
        }
        if (n == 0) {
            static bool closed_printed = false;
            if (!closed_printed) {
                std::cerr << "[SocketServer] Connection closed by peer" << std::endl;
                closed_printed = true;
            }
            return false;
        }
        sent += n;
    }
    return true;
}

bool SocketServer::receive_exact(uint8_t* data, size_t size, int timeout_ms) {
    size_t received = 0;
    
    while (received < size) {
        if (shutdown_flag_) return false;
        
        // Use poll for timeout
        if (timeout_ms >= 0) {
            struct pollfd pfd;
            pfd.fd = client_fd_;
            pfd.events = POLLIN;
            
            int ret = poll(&pfd, 1, timeout_ms);
            if (ret < 0) {
                if (errno == EINTR) continue;
                std::cerr << "[SocketServer] Poll failed: " << strerror(errno) << std::endl;
                return false;
            }
            if (ret == 0) {
                // Timeout
                return false;
            }
        }
        
        ssize_t n = recv(client_fd_, data + received, size - received, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            static bool error_printed = false;
            if (!error_printed) {
                std::cerr << "[SocketServer] Receive failed: " << strerror(errno) << std::endl;
                error_printed = true;
            }
            return false;
        }
        if (n == 0) {
            static bool closed_printed = false;
            if (!closed_printed) {
                std::cerr << "[SocketServer] Connection closed by peer" << std::endl;
                closed_printed = true;
            }
            return false;
        }
        received += n;
    }
    
    return true;
}

bool SocketServer::send_message(const std::vector<uint8_t>& message) {
    if (client_fd_ < 0) {
        static bool error_printed = false;
        if (!error_printed) {
            std::cerr << "[SocketServer] Not connected" << std::endl;
            error_printed = true;
        }
        return false;
    }
    
    // Send message size first (4 bytes, network byte order)
    uint32_t size = message.size();
    uint8_t size_buf[4];
    size_buf[0] = (size >> 24) & 0xFF;
    size_buf[1] = (size >> 16) & 0xFF;
    size_buf[2] = (size >> 8) & 0xFF;
    size_buf[3] = size & 0xFF;
    
    if (!send_exact(size_buf, 4)) {
        return false;
    }
    
    // Send message data
    return send_exact(message.data(), message.size());
}

std::optional<std::vector<uint8_t>> SocketServer::receive_message(int timeout_ms) {
    if (client_fd_ < 0) {
        std::cerr << "[SocketServer] Not connected" << std::endl;
        return std::nullopt;
    }
    
    // Receive message size (4 bytes)
    uint8_t size_buf[4];
    if (!receive_exact(size_buf, 4, timeout_ms)) {
        return std::nullopt;
    }
    
    uint32_t size = (static_cast<uint32_t>(size_buf[0]) << 24) |
                    (static_cast<uint32_t>(size_buf[1]) << 16) |
                    (static_cast<uint32_t>(size_buf[2]) << 8) |
                    static_cast<uint32_t>(size_buf[3]);
    
    // Sanity check (prevent huge allocations)
    if (size > 1024 * 1024 * 1024) {  // 1GB max
        std::cerr << "[SocketServer] Message size too large: " << size << std::endl;
        return std::nullopt;
    }
    
    // Receive message data
    std::vector<uint8_t> message(size);
    if (!receive_exact(message.data(), size, timeout_ms)) {
        return std::nullopt;
    }
    
    return message;
}

// ============================================================================
// SocketClient Implementation
// ============================================================================

SocketClient::SocketClient(const std::string& host, int port)
    : socket_fd_(-1), host_(host), port_(port), shutdown_flag_(false) {
}

SocketClient::~SocketClient() {
    disconnect();
}

bool SocketClient::connect() {
    // Create socket
    socket_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (socket_fd_ < 0) {
        std::cerr << "[SocketClient] Failed to create socket: " << strerror(errno) << std::endl;
        return false;
    }
    
    // Disable Nagle's algorithm
    int opt = 1;
    if (setsockopt(socket_fd_, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt)) < 0) {
        std::cerr << "[SocketClient] Warning: Failed to set TCP_NODELAY" << std::endl;
    }
    
    // Resolve hostname using getaddrinfo (supports "localhost" and IP addresses)
    struct addrinfo hints, *result, *rp;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;        // IPv4
    hints.ai_socktype = SOCK_STREAM;  // TCP
    
    std::string port_str = std::to_string(port_);
    int s = getaddrinfo(host_.c_str(), port_str.c_str(), &hints, &result);
    if (s != 0) {
        std::cerr << "[SocketClient] Failed to resolve hostname '" << host_ << "': " 
                  << gai_strerror(s) << std::endl;
        close(socket_fd_);
        socket_fd_ = -1;
        return false;
    }
    
    std::cout << "[SocketClient] Connecting to " << host_ << ":" << port_ << "..." << std::endl;
    
    // Try each address until we successfully connect
    bool connected = false;
    for (rp = result; rp != NULL; rp = rp->ai_next) {
        if (::connect(socket_fd_, rp->ai_addr, rp->ai_addrlen) == 0) {
            connected = true;
            break;
        }
    }
    
    freeaddrinfo(result);
    
    if (!connected) {
        std::cerr << "[SocketClient] Failed to connect: " << strerror(errno) << std::endl;
        close(socket_fd_);
        socket_fd_ = -1;
        return false;
    }
    
    std::cout << "[SocketClient] Connected successfully" << std::endl;
    return true;
}

void SocketClient::disconnect() {
    shutdown_flag_ = true;
    
    if (socket_fd_ >= 0) {
        close(socket_fd_);
        socket_fd_ = -1;
    }
}

bool SocketClient::send_exact(const uint8_t* data, size_t size) {
    size_t sent = 0;
    while (sent < size) {
        ssize_t n = send(socket_fd_, data + sent, size - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            std::cerr << "[SocketClient] Send failed: " << strerror(errno) << std::endl;
            return false;
        }
        if (n == 0) {
            std::cerr << "[SocketClient] Connection closed by peer" << std::endl;
            return false;
        }
        sent += n;
    }
    return true;
}

bool SocketClient::receive_exact(uint8_t* data, size_t size, int timeout_ms) {
    size_t received = 0;
    
    while (received < size) {
        if (shutdown_flag_) return false;
        
        // Use poll for timeout
        if (timeout_ms >= 0) {
            struct pollfd pfd;
            pfd.fd = socket_fd_;
            pfd.events = POLLIN;
            
            int ret = poll(&pfd, 1, timeout_ms);
            if (ret < 0) {
                if (errno == EINTR) continue;
                std::cerr << "[SocketClient] Poll failed: " << strerror(errno) << std::endl;
                return false;
            }
            if (ret == 0) {
                // Timeout
                return false;
            }
        }
        
        ssize_t n = recv(socket_fd_, data + received, size - received, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            std::cerr << "[SocketClient] Receive failed: " << strerror(errno) << std::endl;
            return false;
        }
        if (n == 0) {
            std::cerr << "[SocketClient] Connection closed by peer" << std::endl;
            return false;
        }
        received += n;
    }
    
    return true;
}

bool SocketClient::send_message(const std::vector<uint8_t>& message) {
    if (socket_fd_ < 0) {
        std::cerr << "[SocketClient] Not connected" << std::endl;
        return false;
    }
    
    // Send message size first (4 bytes, network byte order)
    uint32_t size = message.size();
    uint8_t size_buf[4];
    size_buf[0] = (size >> 24) & 0xFF;
    size_buf[1] = (size >> 16) & 0xFF;
    size_buf[2] = (size >> 8) & 0xFF;
    size_buf[3] = size & 0xFF;
    
    if (!send_exact(size_buf, 4)) {
        return false;
    }
    
    // Send message data
    return send_exact(message.data(), message.size());
}

std::optional<std::vector<uint8_t>> SocketClient::receive_message(int timeout_ms) {
    if (socket_fd_ < 0) {
        std::cerr << "[SocketClient] Not connected" << std::endl;
        return std::nullopt;
    }
    
    // Receive message size (4 bytes)
    uint8_t size_buf[4];
    if (!receive_exact(size_buf, 4, timeout_ms)) {
        return std::nullopt;
    }
    
    uint32_t size = (static_cast<uint32_t>(size_buf[0]) << 24) |
                    (static_cast<uint32_t>(size_buf[1]) << 16) |
                    (static_cast<uint32_t>(size_buf[2]) << 8) |
                    static_cast<uint32_t>(size_buf[3]);
    
    // Sanity check (prevent huge allocations)
    if (size > 1024 * 1024 * 1024) {  // 1GB max
        std::cerr << "[SocketClient] Message size too large: " << size << std::endl;
        return std::nullopt;
    }
    
    // Receive message data
    std::vector<uint8_t> message(size);
    if (!receive_exact(message.data(), size, timeout_ms)) {
        return std::nullopt;
    }
    
    return message;
}
