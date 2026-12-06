#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::cerr << "usage: llama-logits model.gguf tokens.txt logits.f32\n";
        return 1;
    }

    std::ifstream input(argv[2]);
    std::ofstream output(argv[3], std::ios::binary);
    if (!input || !output) {
        std::cerr << "could not open token input or logits output\n";
        return 1;
    }
    // Each line is a separate prompt. The Python runner supplies raw token IDs.
    std::vector<std::vector<llama_token>> prompts;
    size_t capacity = 0;
    for (std::string line; std::getline(input, line); ) {
        std::istringstream row(line);
        std::vector<llama_token> tokens;
        for (llama_token token; row >> token; ) {
            tokens.push_back(token);
        }
        if (!row.eof() || tokens.empty()) {
            std::cerr << "invalid token input\n";
            return 1;
        }
        capacity = std::max(capacity, tokens.size());
        prompts.push_back(std::move(tokens));
    }
    if (capacity == 0 || input.bad()) {
        std::cerr << "could not read prompts\n";
        return 1;
    }

    llama_log_set([](ggml_log_level level, const char * message, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG) {
            std::fputs(message, stderr);
        }
    }, nullptr);
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = -1;
    auto * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) {
        return 1;
    }
    auto params = llama_context_default_params();
    params.n_ctx = capacity;
    params.n_batch = params.n_ubatch = 1;
    params.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    params.type_k = params.type_v = GGML_TYPE_F16;
    auto * ctx = llama_init_from_model(model, params);
    if (!ctx) {
        llama_model_free(model);
        return 1;
    }

    const auto * vocabulary = llama_model_get_vocab(model);
    const int vocab = llama_vocab_n_tokens(vocabulary);
    std::cerr << "llama-logits: vocabulary " << vocab
              << ", add_bos " << llama_vocab_get_add_bos(vocabulary) << '\n';
    auto * batch = llama_batch_ext_init(ctx);
    bool ok = true;
    for (const auto & tokens : prompts) {
        llama_memory_clear(llama_get_memory(ctx), true);
        for (size_t i = 0; i < tokens.size() && ok; ++i) {
            if (tokens[i] < 0 || tokens[i] >= vocab) {
                ok = false;
                break;
            }
            const llama_pos pos = i;
            llama_batch_ext_clear(batch);
            const int index = llama_batch_ext_add_token(batch, 0, tokens[i]);
            llama_batch_ext_set_pos(batch, index, &pos);
            llama_batch_ext_set_output_logits(batch, index, true);
            const float * logits = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0
                ? llama_get_logits_ith(ctx, 0) : nullptr;
            ok = logits && static_cast<bool>(
                output.write(reinterpret_cast<const char *>(logits), vocab * sizeof(float)));
        }
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    if (!ok || !output.flush()) {
        std::cerr << "failed to compute or write reference logits\n";
        return 1;
    }
    return 0;
}
