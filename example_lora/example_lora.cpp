#include "llama.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

static void print_usage(int, char ** argv) {
    printf("\nexample usage:\n");
    printf("\n    %s -m model.gguf -l lora.gguf [-n n_predict] [-ngl n_gpu_layers] [prompt]\n", argv[0]);
    printf("\n    -m model.gguf        : path to the base model\n");
    printf("    -l lora.gguf         : path to the LoRA adapter\n");
    printf("    -n n_predict         : number of tokens to predict (default: 32)\n");
    printf("    -ngl n_gpu_layers    : number of layers to offload to GPU (default: 99)\n");
    printf("    [prompt]             : text prompt (default: 'Hello my name is')\n");
    printf("\n");
}

int main(int argc, char ** argv) {
    // path to the model gguf file
    std::string model_path;
    // path to the LoRA adapter file
    std::string lora_path;
    // prompt to generate text from
    std::string prompt = "Hello my name is";
    // number of layers to offload to the GPU
    int ngl = 99;
    // number of tokens to predict
    int n_predict = 32;

    // parse command line arguments

    {
        int i = 1;
        for (; i < argc; i++) {
            if (strcmp(argv[i], "-m") == 0) {
                if (i + 1 < argc) {
                    model_path = argv[++i];
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-l") == 0) {
                if (i + 1 < argc) {
                    lora_path = argv[++i];
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-n") == 0) {
                if (i + 1 < argc) {
                    try {
                        n_predict = std::stoi(argv[++i]);
                    } catch (...) {
                        print_usage(argc, argv);
                        return 1;
                    }
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-ngl") == 0) {
                if (i + 1 < argc) {
                    try {
                        ngl = std::stoi(argv[++i]);
                    } catch (...) {
                        print_usage(argc, argv);
                        return 1;
                    }
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else {
                // prompt starts here
                break;
            }
        }
        if (model_path.empty()) {
            fprintf(stderr, "Error: model path is required\n");
            print_usage(argc, argv);
            return 1;
        }
        if (lora_path.empty()) {
            fprintf(stderr, "Error: LoRA adapter path is required\n");
            print_usage(argc, argv);
            return 1;
        }
        if (i < argc) {
            prompt = argv[i++];
            for (; i < argc; i++) {
                prompt += " ";
                prompt += argv[i];
            }
        }
    }

    // load dynamic backends

    ggml_backend_load_all();

    // initialize the model

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = ngl;

    printf("Loading model from: %s\n", model_path.c_str());
    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);

    if (model == NULL) {
        fprintf(stderr , "%s: error: unable to load model\n" , __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // initialize the context

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 2048;
    ctx_params.n_batch = 512;
    ctx_params.no_perf = false;

    llama_context * ctx = llama_init_from_model(model, ctx_params);

    if (ctx == NULL) {
        fprintf(stderr , "%s: error: failed to create the llama_context\n" , __func__);
        llama_model_free(model);
        return 1;
    }

    // ========================================
    // PART 1: Inference WITHOUT LoRA
    // ========================================
    printf("\n========================================\n");
    printf("PART 1: Inference WITHOUT LoRA adapter\n");
    printf("========================================\n");

    // tokenize the prompt
    const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, true, true);
    std::vector<llama_token> prompt_tokens(n_prompt);
    if (llama_tokenize(vocab, prompt.c_str(), prompt.size(), prompt_tokens.data(), prompt_tokens.size(), true, true) < 0) {
        fprintf(stderr, "%s: error: failed to tokenize the prompt\n", __func__);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    // initialize the sampler
    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = false;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    // print the prompt
    printf("\nPrompt: ");
    for (auto id : prompt_tokens) {
        char buf[128];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (n < 0) {
            fprintf(stderr, "%s: error: failed to convert token to piece\n", __func__);
            llama_sampler_free(smpl);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
        std::string s(buf, n);
        printf("%s", s.c_str());
    }
    fflush(stdout);

    // prepare a batch for the prompt
    llama_batch batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());

    // run inference WITHOUT LoRA
    int n_decode = 0;
    llama_token new_token_id;
    std::vector<double> decode_times_without_lora;

    for (int n_pos = 0; n_pos + batch.n_tokens < n_prompt + n_predict; ) {
        auto start_time = std::chrono::high_resolution_clock::now();
        if (llama_decode(ctx, batch)) {
            fprintf(stderr, "%s : failed to decode\n", __func__);
            llama_sampler_free(smpl);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }

        n_pos += batch.n_tokens;

        new_token_id = llama_sampler_sample(smpl, ctx, -1);

        auto end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> decode_time = end_time - start_time;
        decode_times_without_lora.push_back(decode_time.count());

        if (llama_vocab_is_eog(vocab, new_token_id)) {
            break;
        }

        char buf[128];
        int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);
        if (n < 0) {
            fprintf(stderr, "%s: error: failed to convert token to piece\n", __func__);
            llama_sampler_free(smpl);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
        std::string s(buf, n);
        printf("%s", s.c_str());
        fflush(stdout);

        batch = llama_batch_get_one(&new_token_id, 1);
        n_decode += 1;
    }

    printf("\n");

    // Print statistics for WITHOUT LoRA
    if (!decode_times_without_lora.empty()) {
        double total_time = 0.0;
        double min_time = decode_times_without_lora[0];
        double max_time = decode_times_without_lora[0];
        for (double t : decode_times_without_lora) {
            total_time += t;
            if (t < min_time) min_time = t;
            if (t > max_time) max_time = t;
        }
        double avg_time = total_time / decode_times_without_lora.size();
        printf("\n[WITHOUT LoRA] Decoding Statistics:\n");
        printf("  Total tokens decoded: %zu\n", decode_times_without_lora.size());
        printf("  Average latency: %.2f ms/token\n", avg_time);
        printf("  Min latency: %.2f ms\n", min_time);
        printf("  Max latency: %.2f ms\n", max_time);
        printf("  Total time: %.2f ms\n", total_time);
        printf("  Throughput: %.2f tokens/sec\n", 1000.0 / avg_time);
    }

    // ========================================
    // PART 2: LOAD LoRA adapter
    // ========================================
    printf("\n========================================\n");
    printf("PART 2: Loading LoRA adapter\n");
    printf("========================================\n");

    printf("Loading LoRA adapter from: %s\n", lora_path.c_str());
    llama_adapter_lora * lora = llama_adapter_lora_init(model, lora_path.c_str());

    if (lora == NULL) {
        fprintf(stderr, "%s: error: failed to load LoRA adapter\n", __func__);
        llama_sampler_free(smpl);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    printf("LoRA adapter loaded successfully!\n");

    // Print LoRA metadata
    char metadata_buf[256];
    int32_t meta_count = llama_adapter_meta_count(lora);
    printf("LoRA metadata (%d entries):\n", meta_count);
    for (int32_t i = 0; i < meta_count && i < 10; i++) {
        char key_buf[128];
        if (llama_adapter_meta_key_by_index(lora, i, key_buf, sizeof(key_buf)) > 0) {
            if (llama_adapter_meta_val_str_by_index(lora, i, metadata_buf, sizeof(metadata_buf)) > 0) {
                printf("  %s: %s\n", key_buf, metadata_buf);
            }
        }
    }

    // Apply LoRA adapter with scale 1.0
    float lora_scale = 1.0f;
    printf("\nApplying LoRA adapter with scale: %.2f\n", lora_scale);
    int32_t result = llama_set_adapter_lora(ctx, lora, lora_scale);
    if (result < 0) {
        fprintf(stderr, "%s: error: failed to apply LoRA adapter\n", __func__);
        llama_adapter_lora_free(lora);
        llama_sampler_free(smpl);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    printf("LoRA adapter applied successfully!\n");

    // ========================================
    // PART 3: Inference WITH LoRA
    // ========================================
    printf("\n========================================\n");
    printf("PART 3: Inference WITH LoRA adapter\n");
    printf("========================================\n");

    // Reset context for new inference
    llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
    llama_sampler_reset(smpl);

    // Tokenize and print prompt again
    printf("\nPrompt: ");
    for (auto id : prompt_tokens) {
        char buf[128];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (n >= 0) {
            std::string s(buf, n);
            printf("%s", s.c_str());
        }
    }
    fflush(stdout);

    // Run inference WITH LoRA
    batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());
    n_decode = 0;
    std::vector<double> decode_times_with_lora;

    for (int n_pos = 0; n_pos + batch.n_tokens < n_prompt + n_predict; ) {
        auto start_time = std::chrono::high_resolution_clock::now();
        if (llama_decode(ctx, batch)) {
            fprintf(stderr, "%s : failed to decode\n", __func__);
            llama_adapter_lora_free(lora);
            llama_sampler_free(smpl);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }

        n_pos += batch.n_tokens;

        new_token_id = llama_sampler_sample(smpl, ctx, -1);

        auto end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> decode_time = end_time - start_time;
        decode_times_with_lora.push_back(decode_time.count());

        if (llama_vocab_is_eog(vocab, new_token_id)) {
            break;
        }

        char buf[128];
        int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);
        if (n >= 0) {
            std::string s(buf, n);
            printf("%s", s.c_str());
            fflush(stdout);
        }

        batch = llama_batch_get_one(&new_token_id, 1);
        n_decode += 1;
    }

    printf("\n");

    // Print statistics for WITH LoRA
    if (!decode_times_with_lora.empty()) {
        double total_time = 0.0;
        double min_time = decode_times_with_lora[0];
        double max_time = decode_times_with_lora[0];
        for (double t : decode_times_with_lora) {
            total_time += t;
            if (t < min_time) min_time = t;
            if (t > max_time) max_time = t;
        }
        double avg_time = total_time / decode_times_with_lora.size();
        printf("\n[WITH LoRA] Decoding Statistics:\n");
        printf("  Total tokens decoded: %zu\n", decode_times_with_lora.size());
        printf("  Average latency: %.2f ms/token\n", avg_time);
        printf("  Min latency: %.2f ms\n", min_time);
        printf("  Max latency: %.2f ms\n", max_time);
        printf("  Total time: %.2f ms\n", total_time);
        printf("  Throughput: %.2f tokens/sec\n", 1000.0 / avg_time);
    }

    // Compare the two
    if (!decode_times_without_lora.empty() && !decode_times_with_lora.empty()) {
        double avg_without = 0.0;
        for (double t : decode_times_without_lora) avg_without += t;
        avg_without /= decode_times_without_lora.size();

        double avg_with = 0.0;
        for (double t : decode_times_with_lora) avg_with += t;
        avg_with /= decode_times_with_lora.size();

        double overhead = ((avg_with - avg_without) / avg_without) * 100.0;
        printf("\n[COMPARISON]\n");
        printf("  Average latency WITHOUT LoRA: %.2f ms/token\n", avg_without);
        printf("  Average latency WITH LoRA: %.2f ms/token\n", avg_with);
        printf("  LoRA overhead: %.2f%% (%.2f ms slower)\n", overhead, avg_with - avg_without);
    }

    // ========================================
    // PART 4: UNLOAD LoRA adapter
    // ========================================
    printf("\n========================================\n");
    printf("PART 4: Unloading LoRA adapter\n");
    printf("========================================\n");

    printf("Removing LoRA adapter from context...\n");
    llama_clear_adapter_lora(ctx);
    printf("LoRA adapter removed from context!\n");

    // ========================================
    // PART 5: Inference again WITHOUT LoRA
    // ========================================
    printf("\n========================================\n");
    printf("PART 5: Inference again WITHOUT LoRA\n");
    printf("========================================\n");

    // Reset context for final inference
    llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
    llama_sampler_reset(smpl);

    // Tokenize and print prompt
    printf("\nPrompt: ");
    for (auto id : prompt_tokens) {
        char buf[128];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (n >= 0) {
            std::string s(buf, n);
            printf("%s", s.c_str());
        }
    }
    fflush(stdout);

    // Run final inference WITHOUT LoRA
    batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());
    n_decode = 0;
    std::vector<double> decode_times_final;

    for (int n_pos = 0; n_pos + batch.n_tokens < n_prompt + n_predict; ) {
        auto start_time = std::chrono::high_resolution_clock::now();
        if (llama_decode(ctx, batch)) {
            fprintf(stderr, "%s : failed to decode\n", __func__);
            llama_adapter_lora_free(lora);
            llama_sampler_free(smpl);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }

        n_pos += batch.n_tokens;

        new_token_id = llama_sampler_sample(smpl, ctx, -1);

        auto end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> decode_time = end_time - start_time;
        decode_times_final.push_back(decode_time.count());

        if (llama_vocab_is_eog(vocab, new_token_id)) {
            break;
        }

        char buf[128];
        int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);
        if (n >= 0) {
            std::string s(buf, n);
            printf("%s", s.c_str());
            fflush(stdout);
        }

        batch = llama_batch_get_one(&new_token_id, 1);
        n_decode += 1;
    }

    printf("\n");

    // Print statistics for final WITHOUT LoRA
    if (!decode_times_final.empty()) {
        double total_time = 0.0;
        double min_time = decode_times_final[0];
        double max_time = decode_times_final[0];
        for (double t : decode_times_final) {
            total_time += t;
            if (t < min_time) min_time = t;
            if (t > max_time) max_time = t;
        }
        double avg_time = total_time / decode_times_final.size();
        printf("\n[FINAL WITHOUT LoRA] Decoding Statistics:\n");
        printf("  Total tokens decoded: %zu\n", decode_times_final.size());
        printf("  Average latency: %.2f ms/token\n", avg_time);
        printf("  Min latency: %.2f ms\n", min_time);
        printf("  Max latency: %.2f ms\n", max_time);
        printf("  Total time: %.2f ms\n", total_time);
        printf("  Throughput: %.2f tokens/sec\n", 1000.0 / avg_time);
    }

    // ========================================
    // Cleanup
    // ========================================
    printf("\n========================================\n");
    printf("Cleaning up...\n");
    printf("========================================\n");

    printf("Freeing LoRA adapter...\n");
    llama_adapter_lora_free(lora);

    printf("Freeing sampler...\n");
    llama_sampler_free(smpl);

    printf("Freeing context...\n");
    llama_free(ctx);

    printf("Freeing model...\n");
    llama_model_free(model);

    printf("\nDone!\n");

    return 0;
}
