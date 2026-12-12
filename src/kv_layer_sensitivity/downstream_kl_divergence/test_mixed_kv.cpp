/*
 * Validate single-layer mixed-precision KV-cache quantization.
 *
 * The modified llama.cpp implementation allows one key or value
 * cache tensor in one transformer layer to use Q4_0 or Q8_0
 * precision while all other cache tensors remain in F16.
 *
 * Configure the override through three environment variables:
 *
 *     LLAMA_KV_OVERRIDE_LAYER
 *     LLAMA_KV_OVERRIDE_TENSOR
 *     LLAMA_KV_OVERRIDE_TYPE
 *
 * Usage:
 *     Run test_mixed_kv from the repository root after building
 *     against the single-layer KV-cache precision patch.
 *
 *     Without override variables, test the F16/F16 baseline.
 *     With override variables, test the selected mixed-precision
 *     configuration.
 *
 * This diagnostic verifies:
 *     1. Actual KV tensor types match the requested configuration.
 *     2. Non-targeted cache tensors remain in F16.
 *     3. Prompt processing succeeds with the modified cache.
 *     4. All logits at the final output position are finite.
 *
 * It also reports per-layer and total KV tensor storage sizes.
 *
 * This program validates configurations before downstream KL
 * divergence experiments. It does not calculate reconstruction
 * errors, KL divergence, benchmark accuracy, or throughput.
 */

#include "llama.h"
#include "llama-kv-cache.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <cmath>

int main() {

    // ========================================================
    // 1. MODEL AND PROMPT CONFIGURATION
    // ========================================================

    // Hold model weight precision fixed across KV-cache experiments.
    const char * model_path =
        "models/Llama-3.2-1B-Instruct-Q2_K.gguf";

    // Reuse the fixed prompt from the local reconstruction pilot.
    const char * prompt =
        "Explain how transformer attention works.";

    llama_backend_init();


    // ========================================================
    // 2. LOAD MODEL WITH METAL OFFLOADING
    // ========================================================

    // Request full supported GPU layer offloading.
    // On the experimental Apple Silicon system, this uses Metal.
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 99;

    llama_model * model =
        llama_model_load_from_file(model_path, model_params);

    if (!model) {
        std::fprintf(stderr, "Failed to load model\n");
        llama_backend_free();
        return 1;
    }


    // ========================================================
    // 3. INITIALIZE THE KV-CACHE CONTEXT
    // ========================================================

    llama_context_params ctx_params = llama_context_default_params();

    ctx_params.n_ctx = 4096;
    ctx_params.n_batch = 512;

    // All cache tensors default to F16. The custom llama.cpp patch
    // overrides only the selected tensor during cache construction.
    ctx_params.type_k = GGML_TYPE_F16;
    ctx_params.type_v = GGML_TYPE_F16;

    // Enable Flash Attention for the tested quantized cache formats.
    ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    // The custom patch reads the override environment variables
    // when the context and its KV cache are initialized.
    llama_context * ctx = llama_init_from_model(model, ctx_params);

    if (!ctx) {
        std::fprintf(stderr, "Failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // Reuse the same resource cleanup procedure on success or failure.
    auto cleanup = [&]() {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    };


    // ========================================================
    // 4. ACCESS THE INTERNAL KV CACHE
    // ========================================================

    // Cast the general memory interface to llama_kv_cache to
    // access the underlying layer-specific K and V storage tensors.
    llama_memory_t memory = llama_get_memory(ctx);
    auto * kv = dynamic_cast<llama_kv_cache *>(memory);

    if (!kv) {
        std::fprintf(stderr, "KV cache cast failed\n");
        cleanup();
        return 1;
    }

    // Retrieve the layer count from the model rather than hardcoding it.
    const int n_layers = llama_model_n_layer(model);


    // ========================================================
    // 5. READ AND VALIDATE THE EXPECTED OVERRIDE
    // ========================================================

    // Read the same variables used by the llama.cpp patch.
    // This diagnostic verifies the resulting tensor types;
    // it does not perform the precision override itself.
    const char * override_layer =
        std::getenv("LLAMA_KV_OVERRIDE_LAYER");

    const char * override_tensor =
        std::getenv("LLAMA_KV_OVERRIDE_TENSOR");

    const char * override_type =
        std::getenv("LLAMA_KV_OVERRIDE_TYPE");

    // A target layer of -1 represents the F16/F16 baseline.
    int target_layer = -1;
    char target_tensor = '\0';
    ggml_type target_type = GGML_TYPE_F16;

    // Require a complete configuration if any override is supplied.
    if (override_layer || override_tensor || override_type) {

        if (!override_layer || !override_tensor || !override_type) {
            std::fprintf(stderr,
                         "Incomplete KV override configuration\n");
            cleanup();
            return 1;
        }

        char * end = nullptr;
        const long parsed_layer =
            std::strtol(override_layer, &end, 10);

        // Require a valid integer within the model's layer range.
        // The end pointer detects trailing nonnumeric characters.
        if (end == override_layer ||
            *end != '\0' ||
            parsed_layer < 0 ||
            parsed_layer >= n_layers) {

            std::fprintf(stderr, "Invalid override layer\n");
            cleanup();
            return 1;
        }

        target_layer = static_cast<int>(parsed_layer);

        // Only one cache tensor type can be targeted at a time.
        if (std::strcmp(override_tensor, "k") == 0) {
            target_tensor = 'k';
        } else if (std::strcmp(override_tensor, "v") == 0) {
            target_tensor = 'v';
        } else {
            std::fprintf(stderr, "Invalid override tensor\n");
            cleanup();
            return 1;
        }

        // Map the requested precision to its GGML storage type.
        if (std::strcmp(override_type, "q4_0") == 0) {
            target_type = GGML_TYPE_Q4_0;
        } else if (std::strcmp(override_type, "q8_0") == 0) {
            target_type = GGML_TYPE_Q8_0;
        } else {
            std::fprintf(stderr, "Invalid override precision\n");
            cleanup();
            return 1;
        }

        std::printf("\nExpected override: Layer %d, %c, %s\n",
                    target_layer,
                    target_tensor,
                    ggml_type_name(target_type));

    } else {

        std::printf("\nExpected configuration: F16/F16 baseline\n");
    }

    std::printf("\nTransformer layers: %d\n", n_layers);


    // ========================================================
    // 6. VERIFY KV TENSOR TYPES AND REPORT STORAGE SIZES
    // ========================================================

    size_t total_k_bytes = 0;
    size_t total_v_bytes = 0;

    bool types_correct = true;

    std::printf("\n%-8s %-10s %-10s %-12s %-12s\n",
                "Layer", "K type", "V type", "K MiB", "V MiB");

    for (int layer = 0; layer < n_layers; ++layer) {

        // get_k_storage() is an existing llama.cpp accessor.
        // get_v_storage() was added by the custom KV accessor patch.
        ggml_tensor * k = kv->get_k_storage(layer);
        ggml_tensor * v = kv->get_v_storage(layer);

        if (!k || !v) {
            std::fprintf(stderr,
                         "Tensor retrieval failed at layer %d\n",
                         layer);
            cleanup();
            return 1;
        }

        // ggml_nbytes() accounts for tensor dimensions and storage
        // format, including quantization block metadata.
        // These sizes describe allocated tensors, not just the
        // portion populated by the diagnostic prompt.
        const size_t k_bytes = ggml_nbytes(k);
        const size_t v_bytes = ggml_nbytes(v);

        total_k_bytes += k_bytes;
        total_v_bytes += v_bytes;

        // Inspect actual tensor metadata because global cache logs
        // may still report F16 despite a single-layer override.
        std::printf("%-8d %-10s %-10s %-12.2f %-12.2f\n",
                    layer,
                    ggml_type_name(k->type),
                    ggml_type_name(v->type),
                    k_bytes / (1024.0 * 1024.0),
                    v_bytes / (1024.0 * 1024.0));

        // Only the targeted layer and tensor should use the
        // requested precision. All other tensors must remain F16.
        const ggml_type expected_k =
            (layer == target_layer && target_tensor == 'k')
                ? target_type
                : GGML_TYPE_F16;

        const ggml_type expected_v =
            (layer == target_layer && target_tensor == 'v')
                ? target_type
                : GGML_TYPE_F16;

        if (k->type != expected_k ||
            v->type != expected_v) {

            std::fprintf(stderr,
                         "Unexpected precision at layer %d\n",
                         layer);

            // Record the failure but continue inspecting other layers.
            types_correct = false;
        }
    }

    std::printf("\nTotal K storage: %.2f MiB\n",
                total_k_bytes / (1024.0 * 1024.0));

    std::printf("Total V storage: %.2f MiB\n",
                total_v_bytes / (1024.0 * 1024.0));

    // Report KV tensor storage only, excluding model weights,
    // computation buffers, allocator overhead, and process memory.
    std::printf("Total KV storage: %.2f MiB\n",
                (total_k_bytes + total_v_bytes) /
                (1024.0 * 1024.0));

    if (!types_correct) {
        std::fprintf(stderr, "Unexpected KV tensor types\n");
        cleanup();
        return 1;
    }

    std::printf("\nKV precision verification PASSED\n");


    // ========================================================
    // 7. TOKENIZE THE DIAGNOSTIC PROMPT
    // ========================================================

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // Query the required token buffer size before allocating it.
    // llama_tokenize() returns a negative required size when
    // the supplied buffer is too small.
    int32_t n_tokens = llama_tokenize(
        vocab, prompt, std::strlen(prompt),
        nullptr, 0, true, false
    );

    if (n_tokens < 0) {
        n_tokens = -n_tokens;
    }

    if (n_tokens <= 0) {
        std::fprintf(stderr, "Tokenization failed\n");
        cleanup();
        return 1;
    }

    std::vector<llama_token> tokens(n_tokens);

    int32_t actual_tokens = llama_tokenize(
        vocab, prompt, std::strlen(prompt),
        tokens.data(), tokens.size(), true, false
    );

    if (actual_tokens <= 0) {
        std::fprintf(stderr, "Tokenization failed\n");
        cleanup();
        return 1;
    }


    // ========================================================
    // 8. VERIFY MIXED-PRECISION PROMPT PROCESSING
    // ========================================================

    // Process the prompt using the configured KV cache.
    // Successful decoding verifies that the tested mixed-precision
    // configuration can execute the model's forward pass.
    llama_batch batch =
        llama_batch_get_one(tokens.data(), actual_tokens);

    int result = llama_decode(ctx, batch);

    if (result != 0) {
        std::fprintf(stderr, "llama_decode failed: %d\n", result);
        cleanup();
        return 1;
    }

    // Ensure backend computation finishes before inspecting logits.
    llama_synchronize(ctx);


    // ========================================================
    // 9. VERIFY OUTPUT LOGIT VALIDITY
    // ========================================================

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    // Retrieve logits at the final output position.
    // This checks numerical validity, not prediction accuracy
    // or agreement with the F16 baseline distribution.
    const float * logits = llama_get_logits_ith(ctx, -1);

    if (!logits) {
        std::fprintf(stderr, "Failed to retrieve output logits\n");
        cleanup();
        return 1;
    }

    int invalid_logits = 0;

    // Check every vocabulary logit for NaN or infinity.
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(logits[i])) {
            ++invalid_logits;
        }
    }

    std::printf("\nVocabulary size: %d\n", n_vocab);
    std::printf("Invalid logits: %d\n", invalid_logits);

    if (invalid_logits > 0) {
        std::fprintf(stderr, "Logit validity verification FAILED\n");
        cleanup();
        return 1;
    }

    std::printf("Logit validity verification PASSED\n");

    std::printf("\nPrompt tokens: %d\n", actual_tokens);
    std::printf("Mixed-precision prompt processing PASSED\n");


    // ========================================================
    // 10. CLEANUP
    // ========================================================

    cleanup();

    return 0;
}