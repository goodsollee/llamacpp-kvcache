#include "experiment_utils.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <cstdio>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

std::string read_text(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) {
        std::cerr << "Failed to open file: " << path << std::endl;
        return "";
    }
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    f.close();
    return content;
}

std::vector<uint8_t> load_kvcache(const std::string& kvcache_path) {
    std::fprintf(stderr, "Reading KV cache into buffer from %s...\n", kvcache_path.c_str());
    std::vector<uint8_t> kvcache_buffer;
    
    FILE *fp_read = std::fopen(kvcache_path.c_str(), "rb");
    if (!fp_read) {
        std::fprintf(stderr, "Failed to open %s for reading\n", kvcache_path.c_str());
        return kvcache_buffer;  // Return empty buffer on error
    }
    std::fseek(fp_read, 0, SEEK_END);
    kvcache_buffer.resize(std::ftell(fp_read));
    std::fseek(fp_read, 0, SEEK_SET);
    size_t bytes_read = std::fread(kvcache_buffer.data(), 1, kvcache_buffer.size(), fp_read);
    std::fclose(fp_read);
    std::fprintf(stderr, "Read %zu bytes into buffer\n", bytes_read);
    
    return kvcache_buffer;
}

std::vector<std::string> read_metadata_dirs(const std::string& sequence_root, const std::string& sequence_path) {
    std::vector<std::string> metadata_dirs;
    std::ifstream sequence_file(sequence_path);
    if (!sequence_file.is_open()) {
        std::cerr << "Failed to open sequence file: " << sequence_path << std::endl;
        return metadata_dirs;
    }
    
    std::string line;
    while (std::getline(sequence_file, line)) {
        if (!line.empty()) {
            metadata_dirs.push_back(sequence_root + "/" + line);
        }
    }
    sequence_file.close();
    
    return metadata_dirs;
}

void print_metadata(const std::string& metadata_dir) {
    std::string metadata_path = metadata_dir + "/metadata.json";
    // Read JSON file
    std::ifstream f(metadata_path);
    if (!f.is_open()) {
        std::cerr << "Failed to open metadata file: " << metadata_path << std::endl;
        return;
    }
    
    json metadata = json::parse(f);
    f.close();
    
    // Print summary information
    std::cout << "=== Metadata Summary ===" << std::endl;
    std::cout << "Number of contexts: " << metadata["n_contexts"] << std::endl;
    std::cout << "Aggregate query: " << metadata["aggregate_query"].get<std::string>() << std::endl;
    std::cout << "Aggregate decoding length: " << metadata["aggregate_decoding_length"] << std::endl;
    std::cout << std::endl;
    
    // Print each context
    std::cout << "=== Contexts ===" << std::endl;
    int idx = 0;
    for (const auto& ctx : metadata["contexts"]) {
        std::cout << "\n[Context " << idx++ << "]" << std::endl;
        std::cout << "  Query file: " << ctx["query_file"].get<std::string>() << std::endl;
        std::cout << "  Context file: " << ctx["context_file"].get<std::string>() << std::endl;
        std::cout << "  KV cache: " << ctx["kvcache_file"].get<std::string>() << std::endl;
        std::cout << "  Data info: " << ctx["data_info"].get<std::string>() << std::endl;
        std::cout << "  Context length (words): " << ctx["context_length_words"] << std::endl;
        std::cout << "  Decoding length: " << ctx["decoding_length"] << std::endl;

        // read context file. the context file path is: metadata_dir/contexts/{ctx["context_file"]:02d}.txt
        std::string context_file_path = metadata_dir + "/" + ctx["context_file"].get<std::string>();
        std::string context_content = read_text(context_file_path);
        //std::cout << "  Context: " << context_content << std::endl;

        // read query file. the query file path is: metadata_dir/queries/{ctx["query_file"]:02d}.txt
        std::string query_file_path = metadata_dir + "/" + ctx["query_file"].get<std::string>();
        std::string query_content = read_text(query_file_path);
        //std::cout << "  Query: " << query_content << std::endl;
    }
}

void run_sequence(LLMEngine& engine, const std::string& metadata_dir) {
    std::string metadata_path = metadata_dir + "/metadata.json";
    
    // Read JSON file
    std::ifstream f(metadata_path);
    if (!f.is_open()) {
        std::cerr << "Failed to open metadata file: " << metadata_path << std::endl;
        return;
    }
    
    json metadata = json::parse(f);
    f.close();
    
    int n_contexts = metadata["n_contexts"];
    std::string aggregate_query = metadata["aggregate_query"].get<std::string>();
    int aggregate_decoding_length = metadata["aggregate_decoding_length"];
    
    std::cout << "\n=== Running Sequence ===" << std::endl;
    std::cout << "Number of contexts: " << n_contexts << std::endl;
    std::cout << "Metadata directory: " << metadata_dir << std::endl << std::endl;
    
    std::vector<std::string> individual_responses;
    
    // Process each context individually
    int idx = 0;
    for (const auto& ctx : metadata["contexts"]) {
        std::cout << "\n[Processing Context " << idx << "]" << std::endl;
        
        std::string context_file = metadata_dir + "/" + ctx["context_file"].get<std::string>();
        std::string query_file = metadata_dir + "/" + ctx["query_file"].get<std::string>();
        int decoding_length = ctx["decoding_length"];
        
        // Read context and query
        std::string context_content = read_text(context_file);
        std::string query_content = read_text(query_file);
        
        if (context_content.empty() || query_content.empty()) {
            std::cerr << "  ⚠️  Skipping due to empty context or query" << std::endl;
            individual_responses.push_back("");
            idx++;
            continue;
        }
        
        std::cout << "  Context: " << context_file << " (" << context_content.length() << " chars)" << std::endl;
        std::cout << "  Query: " << query_content << std::endl;
        std::cout << "  Decoding length: " << decoding_length << std::endl;
        
        // Clear state for independent processing
        engine.clear_state();
        
        // Create prompt: context + query
        std::string prompt = context_content + "\n\nQuestion: " + query_content + "\nAnswer:";
        
        // Generate response
        std::string response = engine.decode(prompt, decoding_length);
        individual_responses.push_back(response);
        
        std::cout << "  Response: " << response << std::endl;
        idx++;
    }
    
    // Aggregate responses and run aggregate query
    std::cout << "\n\n=== Aggregation Phase ===" << std::endl;
    std::cout << "Aggregate query: " << aggregate_query << std::endl;
    std::cout << "Aggregate decoding length: " << aggregate_decoding_length << std::endl;
    
    // Build aggregated context from individual responses
    std::ostringstream aggregated_context;
    for (size_t i = 0; i < individual_responses.size(); i++) {
        if (!individual_responses[i].empty()) {
            aggregated_context << "Context " << i << " response: " << individual_responses[i] << "\n\n";
        }
    }
    
    // Clear state before aggregation
    engine.clear_state();
    
    // Create aggregate prompt
    std::string aggregate_prompt = aggregated_context.str() + 
                                   "\n\nBased on the above responses, " + aggregate_query + "\nAnswer:";
    
    std::cout << "\nAggregate prompt:\n" << aggregate_prompt << std::endl;
    
    // Generate aggregate response
    std::string aggregate_response = engine.decode(aggregate_prompt, aggregate_decoding_length);
    
    std::cout << "\n=== Final Aggregate Response ===" << std::endl;
    std::cout << aggregate_response << std::endl;
}