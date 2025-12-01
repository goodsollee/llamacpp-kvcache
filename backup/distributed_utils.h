#ifndef DISTRIBUTED_UTILS_H
#define DISTRIBUTED_UTILS_H

#include <string>
#include <nlohmann/json.hpp>
#include "LLMEngine.h"
#include "context_queue_manager.h"

// Distributed sequence processing functions
void file_sender_thread(
    const std::string& metadata_dir,
    const nlohmann::json& metadata,
    ContextQueueManager& queue_manager,
    const std::string& mode = "raw"
);

void context_processor_thread(
    LLMEngine& engine,
    ContextQueueManager& queue_manager,
    const std::string& mode = "raw"
);

void run_distributed_sequence(LLMEngine& engine, const std::string& metadata_dir, const std::string& mode = "raw");

#endif // DISTRIBUTED_UTILS_H
