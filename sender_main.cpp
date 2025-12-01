#include "senderAgent.h"
#include "socket_communication.h"
#include <iostream>
#include <string>
#include <csignal>
#include <thread>
#include <chrono>

static volatile bool g_shutdown = false;
static SocketServer* g_socket_server = nullptr;

void signal_handler(int signal) {
    if (signal == SIGINT || signal == SIGTERM) {
        std::cout << "\n[Sender] Received shutdown signal" << std::endl;
        g_shutdown = true;
        // Stop the socket server to unblock the start() call
        if (g_socket_server) {
            g_socket_server->stop();
        }
    }
}

int main(int argc, char** argv) {
    // Parse command line arguments
    int port = 8080;
    std::string base_dir = "../datasets/hafs_query/3contexts/0007";
    
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--port" && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if (arg == "--base-dir" && i + 1 < argc) {
            base_dir = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0] << " [options]\n"
                      << "Options:\n"
                      << "  --port PORT         Server port (default: 8080)\n"
                      << "  --base-dir DIR      Base directory for datasets (default: ../datasets)\n"
                      << "  --help, -h          Show this help message\n";
            return 0;
        }
    }
    
    std::cout << "========================================" << std::endl;
    std::cout << "Sender Main - Socket Communication" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Port: " << port << std::endl;
    std::cout << "Base directory: " << base_dir << std::endl;
    std::cout << "========================================\n" << std::endl;
    
    // Register signal handlers
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);
    
    // Create socket server
    std::cout << "[Sender] Creating SocketServer on port " << port << "..." << std::endl;
    SocketServer socket_server(port);
    g_socket_server = &socket_server;
    
    std::cout << "[Sender] Starting SocketServer (waiting for client connection)..." << std::endl;
    if (!socket_server.start()) {
        if (g_shutdown) {
            std::cout << "[Sender] Server start cancelled by user" << std::endl;
            return 0;
        }
        std::cerr << "[Sender] Failed to start socket server" << std::endl;
        return 1;
    }
    
    std::cout << "[Sender] Socket server started, client connected" << std::endl;
    
    // Create sender agent
    std::cout << "[Sender] Creating SenderAgent..." << std::endl;
    SenderAgent sender(base_dir);
    sender.set_socket_server(&socket_server);
    
    // Start sender agent
    std::cout << "[Sender] Starting SenderAgent..." << std::endl;
    sender.start();
    
    std::cout << "[Sender] SenderAgent running. Press Ctrl+C to stop." << std::endl;
    
    // Wait for shutdown signal or connection close
    while (!g_shutdown && socket_server.is_connected()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    
    std::cout << "\n[Sender] Shutting down..." << std::endl;
    
    // Stop socket server first to unblock any waiting threads
    socket_server.stop();
    
    // Shutdown sender agent
    sender.shutdown();
    
    g_socket_server = nullptr;
    
    std::cout << "[Sender] Shutdown complete" << std::endl;
    
    return 0;
}
