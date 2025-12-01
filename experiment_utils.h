#ifndef EXPERIMENT_UTILS_H
#define EXPERIMENT_UTILS_H

#include <string>
#include <vector>
#include "LLMEngine.h"

// Read text file content
std::string read_text(const std::string& path);

// Load KV cache from file into buffer
std::vector<uint8_t> load_kvcache(const std::string& kvcache_path);

// Read metadata directories from sequence file
std::vector<std::string> read_metadata_dirs(const std::string& sequence_root, const std::string& sequence_path);

// Print metadata information
void print_metadata(const std::string& metadata_dir);

// Run sequence experiment with metadata
void run_sequence(LLMEngine& engine, const std::string& metadata_dir);

#endif // EXPERIMENT_UTILS_H
