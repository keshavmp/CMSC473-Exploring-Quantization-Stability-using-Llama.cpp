/*
 * Task 31: Layer-wise KV-cache sensitivity — Phase 4
 *
 * Validate single-layer mixed-precision KV-cache quantization
 * using the modified llama.cpp implementation.
 *
 * The default configuration stores all key and value cache
 * tensors in F16 precision.
 *
 * The llama.cpp patch allows one cache tensor in one transformer
 * layer to use Q4_0 or Q8_0 precision through three environment
 * variables:
 *
 *     LLAMA_KV_OVERRIDE_LAYER
 *     LLAMA_KV_OVERRIDE_TENSOR
 *     LLAMA_KV_OVERRIDE_TYPE
 *
 * Run test_mixed_kv from the repository root after building against
 * the single-layer precision patch. Set the variables above to test an override.
 *
 * This diagnostic program verifies:
 *
 *     1. Actual KV tensor types match the requested configuration.
 *     2. KV tensor storage sizes reflect the selected precision.
 *     3. All non-targeted cache tensors remain in F16.
 *     4. Prompt processing succeeds with the modified cache.
 *     5. All output logits are finite.
 *
 * The program establishes functional correctness for the tested
 * configurations before conducting downstream KL divergence
 * experiments in Phase 5.
 *
 * It does not calculate reconstruction errors, KL divergence,
 * benchmark accuracy, or inference throughput.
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

    // Use the same Q2_K weight-quantized Llama-3.2-1B model
    // used throughout the KV-cache sensitivity experiments.
    //
    // Model weight precision remains fixed while the precision
    // of selected KV-cache tensors is varied independently.
    const char * model_path =
        "models/Llama-3.2-1B-Instruct-Q2_K.gguf";

    // Use a short, fixed diagnostic prompt to test whether
    // the model can process input successfully with the
    // modified KV-cache configuration.
    //
    // This is also the prompt used in the Phase 3 pilot.
    const char * prompt =
        "Explain how transformer attention works.";

    // Initialize llama.cpp backend resources before loading
    // the model or creating an inference context.
    llama_backend_init();


    // ========================================================
    // 2. LOAD MODEL WITH METAL OFFLOADING
    // ========================================================

    // Initialize model-loading parameters using llama.cpp defaults.
    //
    // Request 99 GPU layers, which exceeds the number of layers
    // in this model and therefore requests full supported
    // layer offloading to the GPU.
    //
    // On the experimental Apple Silicon system, the GPU backend
    // is Metal.
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 99;

    // Load the GGUF model using the specified model parameters.
    llama_model * model =
        llama_model_load_from_file(model_path, model_params);

    // Abort if the model cannot be loaded.
    // Release initialized backend resources before exiting.
    if (!model) {
        std::fprintf(stderr, "Failed to load model\n");
        llama_backend_free();
        return 1;
    }


    // ========================================================
    // 3. INITIALIZE THE KV-CACHE CONTEXT
    // ========================================================

    // Initialize inference context parameters using llama.cpp defaults.
    llama_context_params ctx_params = llama_context_default_params();

    // Allocate a context with capacity for 4096 tokens and
    // configure a maximum logical batch size of 512 tokens.
    ctx_params.n_ctx = 4096;
    ctx_params.n_batch = 512;

    // Set the default precision of both key and value cache
    // tensors to F16.
    //
    // The Phase 4 llama.cpp patch can override the precision
    // of one selected cache tensor during cache construction.
    //
    // All other cache tensors should retain these F16 defaults.
    ctx_params.type_k = GGML_TYPE_F16;
    ctx_params.type_v = GGML_TYPE_F16;

    // Enable Flash Attention, which supports the quantized
    // KV-cache configurations used in these experiments.
    ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    // Create the inference context and allocate its KV cache.
    //
    // The modified llama.cpp implementation reads the override
    // environment variables during cache construction and
    // applies the requested single-layer precision override.
    llama_context * ctx = llama_init_from_model(model, ctx_params);

    // Abort if context initialization fails.
    // Release the model and backend resources before exiting.
    if (!ctx) {
        std::fprintf(stderr, "Failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // Define a reusable cleanup function for releasing all
    // initialized resources.
    //
    // Capture the context and model pointers by reference so
    // that the same cleanup procedure can be used throughout
    // the diagnostic program.
    auto cleanup = [&]() {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    };


    // ========================================================
    // 4. ACCESS THE INTERNAL KV CACHE
    // ========================================================

    // Retrieve the inference context's internal memory object.
    //
    // llama_get_memory() returns a general memory interface.
    // Cast it to llama_kv_cache to access the underlying
    // layer-specific key and value storage tensors.
    llama_memory_t memory = llama_get_memory(ctx);
    auto * kv = dynamic_cast<llama_kv_cache *>(memory);

    // Verify that the memory object is compatible with the
    // expected KV-cache implementation.
    if (!kv) {
        std::fprintf(stderr, "KV cache cast failed\n");
        cleanup();
        return 1;
    }

    // Retrieve the number of transformer layers directly
    // from the loaded model.
    //
    // Llama-3.2-1B contains 16 transformer layers.
    const int n_layers = llama_model_n_layer(model);


    // ========================================================
    // 5. READ AND VALIDATE THE EXPECTED OVERRIDE
    // ========================================================

    // Read the same environment variables used by the modified
    // llama.cpp KV-cache implementation.
    //
    // These variables specify the expected cache configuration
    // against which the actual allocated tensors will be checked.
    //
    // The diagnostic itself does not modify the tensor types.
    // The llama.cpp patch performs the actual precision override.
    const char * override_layer =
        std::getenv("LLAMA_KV_OVERRIDE_LAYER");

    const char * override_tensor =
        std::getenv("LLAMA_KV_OVERRIDE_TENSOR");

    const char * override_type =
        std::getenv("LLAMA_KV_OVERRIDE_TYPE");

    // Initialize the expected configuration to the F16 baseline.
    //
    // A target layer of -1 indicates that no transformer layer
    // should receive a precision override.
    int target_layer = -1;
    char target_tensor = '\0';
    ggml_type target_type = GGML_TYPE_F16;

    // If any override variable is supplied, require a complete
    // and valid single-layer override configuration.
    if (override_layer || override_tensor || override_type) {

        // All three variables are required to uniquely identify
        // the layer, tensor type, and quantization format.
        if (!override_layer || !override_tensor || !override_type) {
            std::fprintf(stderr,
                         "Incomplete KV override configuration\n");
            cleanup();
            return 1;
        }

        // Convert the layer identifier from a string into
        // an integer using base-10 parsing.
        //
        // The end pointer is used to verify that the entire
        // supplied string represents a valid integer.
        char * end = nullptr;
        const long parsed_layer =
            std::strtol(override_layer, &end, 10);

        // Reject invalid layer identifiers:
        //
        //   - No integer could be parsed.
        //   - Unexpected characters remain after the integer.
        //   - The layer index is negative.
        //   - The layer index exceeds the model's layer range.
        if (end == override_layer ||
            *end != '\0' ||
            parsed_layer < 0 ||
            parsed_layer >= n_layers) {

            std::fprintf(stderr, "Invalid override layer\n");
            cleanup();
            return 1;
        }

        // Store the validated transformer layer index.
        target_layer = static_cast<int>(parsed_layer);

        // Determine whether the override targets the key
        // cache or the value cache within the selected layer.
        //
        // Only one tensor type can be targeted at a time.
        if (std::strcmp(override_tensor, "k") == 0) {
            target_tensor = 'k';
        } else if (std::strcmp(override_tensor, "v") == 0) {
            target_tensor = 'v';
        } else {
            std::fprintf(stderr, "Invalid override tensor\n");
            cleanup();
            return 1;
        }

        // Convert the requested quantization format into
        // its corresponding GGML tensor type.
        //
        // The Phase 4 experiments support Q4_0 and Q8_0
        // as alternatives to the default F16 precision.
        if (std::strcmp(override_type, "q4_0") == 0) {
            target_type = GGML_TYPE_Q4_0;
        } else if (std::strcmp(override_type, "q8_0") == 0) {
            target_type = GGML_TYPE_Q8_0;
        } else {
            std::fprintf(stderr, "Invalid override precision\n");
            cleanup();
            return 1;
        }

        // Display the expected single-layer mixed-precision
        // configuration before inspecting the actual tensors.
        std::printf("\nExpected override: Layer %d, %c, %s\n",
                    target_layer,
                    target_tensor,
                    ggml_type_name(target_type));

    } else {

        // When no override variables are supplied, every
        // key and value cache tensor should remain in F16.
        std::printf("\nExpected configuration: F16/F16 baseline\n");
    }

    std::printf("\nTransformer layers: %d\n", n_layers);


    // ========================================================
    // 6. VERIFY ACTUAL KV TENSOR TYPES AND STORAGE SIZES
    // ========================================================

    // Accumulate the storage sizes of all key and value
    // cache tensors independently.
    size_t total_k_bytes = 0;
    size_t total_v_bytes = 0;

    // Track whether every cache tensor matches its expected
    // precision throughout the layer inspection process.
    bool types_correct = true;

    // Print a formatted table header for the per-layer
    // tensor precision and storage measurements.
    std::printf("\n%-8s %-10s %-10s %-12s %-12s\n",
                "Layer", "K type", "V type", "K MiB", "V MiB");

    // Inspect the actual key and value storage tensors
    // belonging to every transformer layer.
    for (int layer = 0; layer < n_layers; ++layer) {

        // Retrieve the underlying GGML storage tensors.
        //
        // get_k_storage() is an existing llama.cpp accessor.
        // get_v_storage() was introduced by the Phase 3
        // accessor patch and retained in the Phase 4 patch.
        ggml_tensor * k = kv->get_k_storage(layer);
        ggml_tensor * v = kv->get_v_storage(layer);

        // Ensure that both storage tensors were retrieved
        // successfully before accessing their metadata.
        if (!k || !v) {
            std::fprintf(stderr,
                         "Tensor retrieval failed at layer %d\n",
                         layer);
            cleanup();
            return 1;
        }

        // Retrieve the storage size of each GGML tensor in bytes.
        //
        // ggml_nbytes() accounts for the tensor dimensions
        // and its actual storage format, including quantization
        // block metadata.
        //
        // These measurements describe the allocated tensor
        // storage, not just the portion populated by the prompt.
        const size_t k_bytes = ggml_nbytes(k);
        const size_t v_bytes = ggml_nbytes(v);

        // Accumulate the storage requirements across layers.
        total_k_bytes += k_bytes;
        total_v_bytes += v_bytes;

        // Display the actual tensor types and storage sizes.
        //
        // Convert bytes to mebibytes (MiB) using 1024^2.
        //
        // Inspecting actual GGML tensor metadata is important
        // because global cache configuration logs may still
        // describe the default F16 precision even when one
        // individual layer uses a different storage type.
        std::printf("%-8d %-10s %-10s %-12.2f %-12.2f\n",
                    layer,
                    ggml_type_name(k->type),
                    ggml_type_name(v->type),
                    k_bytes / (1024.0 * 1024.0),
                    v_bytes / (1024.0 * 1024.0));

        // Determine the expected precision of the key cache
        // tensor in the current transformer layer.
        //
        // Only use the requested quantization format if both
        // the layer index and tensor type match the override.
        //
        // Otherwise, the key tensor must remain in F16.
        const ggml_type expected_k =
            (layer == target_layer && target_tensor == 'k')
                ? target_type
                : GGML_TYPE_F16;

        // Apply the same expectation logic to the value
        // cache tensor in the current transformer layer.
        const ggml_type expected_v =
            (layer == target_layer && target_tensor == 'v')
                ? target_type
                : GGML_TYPE_F16;

        // Compare actual tensor types against their expected
        // precision configurations.
        //
        // This verifies both that the targeted tensor was
        // quantized and that all non-targeted tensors retained
        // their original F16 precision.
        if (k->type != expected_k ||
            v->type != expected_v) {

            std::fprintf(stderr,
                         "Unexpected precision at layer %d\n",
                         layer);

            // Record the failure while continuing to inspect
            // the remaining transformer layers.
            types_correct = false;
        }
    }

    // Report total key cache storage across all layers.
    std::printf("\nTotal K storage: %.2f MiB\n",
                total_k_bytes / (1024.0 * 1024.0));

    // Report total value cache storage across all layers.
    std::printf("Total V storage: %.2f MiB\n",
                total_v_bytes / (1024.0 * 1024.0));

    // Report the combined storage size of all K and V tensors.
    //
    // This measures KV tensor storage only. It does not include
    // model weights, computation buffers, allocator overhead,
    // or total process memory consumption.
    std::printf("Total KV storage: %.2f MiB\n",
                (total_k_bytes + total_v_bytes) /
                (1024.0 * 1024.0));

    // Abort if any actual tensor precision differs from
    // the expected configuration.
    if (!types_correct) {
        std::fprintf(stderr, "Unexpected KV tensor types\n");
        cleanup();
        return 1;
    }

    // All layer-specific tensor types match expectations.
    std::printf("\nKV precision verification PASSED\n");


    // ========================================================
    // 7. TOKENIZE THE DIAGNOSTIC PROMPT
    // ========================================================

    // Retrieve the vocabulary and tokenizer associated
    // with the loaded Llama model.
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // Perform the first tokenization pass to determine
    // the number of tokens required to represent the prompt.
    //
    // No output buffer is supplied during this pass.
    //
    // add_special = true:
    //     Allow the tokenizer to insert required special tokens.
    //
    // parse_special = false:
    //     Do not interpret special-token strings in the prompt
    //     as special tokens.
    int32_t n_tokens = llama_tokenize(
        vocab, prompt, std::strlen(prompt),
        nullptr, 0, true, false
    );

    // llama_tokenize() returns a negative required token count
    // when the supplied output buffer is insufficient.
    //
    // Convert this value into the required positive capacity.
    if (n_tokens < 0) {
        n_tokens = -n_tokens;
    }

    // Reject an invalid or empty tokenization result.
    if (n_tokens <= 0) {
        std::fprintf(stderr, "Tokenization failed\n");
        cleanup();
        return 1;
    }

    // Allocate a token buffer with the required capacity.
    std::vector<llama_token> tokens(n_tokens);

    // Perform the second tokenization pass, this time storing
    // the generated token IDs in the allocated vector.
    int32_t actual_tokens = llama_tokenize(
        vocab, prompt, std::strlen(prompt),
        tokens.data(), tokens.size(), true, false
    );

    // Verify that the prompt was successfully tokenized.
    if (actual_tokens <= 0) {
        std::fprintf(stderr, "Tokenization failed\n");
        cleanup();
        return 1;
    }


    // ========================================================
    // 8. PROCESS THE PROMPT WITH THE MODIFIED KV CACHE
    // ========================================================

    // Construct a batch containing all diagnostic prompt tokens.
    //
    // The fixed diagnostic prompt is short enough to be
    // processed within a single batch.
    llama_batch batch =
        llama_batch_get_one(tokens.data(), actual_tokens);

    // Execute the model's forward pass over the prompt.
    //
    // During this operation, attention layers populate and
    // use their respective KV-cache tensors.
    //
    // In a mixed-precision configuration, the targeted layer
    // must successfully operate with its quantized cache
    // tensor while all other cache tensors remain in F16.
    //
    // Unlike the Phase 3 offline reconstruction experiment,
    // this tests the modified cache within actual inference.
    int result = llama_decode(ctx, batch);

    // Check whether prompt processing completed successfully.
    //
    // A nonzero return value indicates that llama_decode()
    // did not complete with its normal success status.
    if (result != 0) {
        std::fprintf(stderr, "llama_decode failed: %d\n", result);
        cleanup();
        return 1;
    }

    // Wait for pending backend computation to finish before
    // accessing the model's output logits.
    //
    // This is particularly important when computations are
    // submitted asynchronously to the Metal GPU backend.
    llama_synchronize(ctx);


    // ========================================================
    // 9. VALIDATE OUTPUT LOGITS
    // ========================================================

    // Retrieve the vocabulary size, which determines the
    // number of output logits produced for a token position.
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    // Retrieve the output logits associated with the final
    // output position of the processed prompt.
    //
    // These logits represent the model's unnormalized scores
    // for predicting the next token across its vocabulary.
    //
    // No next token is sampled or generated by this diagnostic.
    const float * logits = llama_get_logits_ith(ctx, -1);

    // Verify that the model produced an accessible logit vector.
    if (!logits) {
        std::fprintf(stderr, "Failed to retrieve output logits\n");
        cleanup();
        return 1;
    }

    // Count non-finite values in the output logit vector.
    int invalid_logits = 0;

    // Inspect the logit associated with every vocabulary token.
    //
    // std::isfinite() rejects NaN, positive infinity,
    // and negative infinity.
    //
    // Non-finite values could indicate numerical instability
    // or incorrect computation involving the modified cache.
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(logits[i])) {
            ++invalid_logits;
        }
    }

    // Report the number of inspected logits and the number
    // of invalid numerical values encountered.
    std::printf("\nVocabulary size: %d\n", n_vocab);
    std::printf("Invalid logits: %d\n", invalid_logits);

    // Reject the tested configuration if any output logits
    // contain non-finite numerical values.
    if (invalid_logits > 0) {
        std::fprintf(stderr, "Logit validity verification FAILED\n");
        cleanup();
        return 1;
    }

    // All inspected logits contain finite numerical values.
    //
    // This establishes basic numerical validity, but does
    // not establish that the mixed-precision output distribution
    // closely matches the F16 baseline.
    //
    // That comparison is performed using KL divergence
    // during Phase 5.
    std::printf("Logit validity verification PASSED\n");


    // ========================================================
    // 10. REPORT SUCCESS AND RELEASE RESOURCES
    // ========================================================

    // Report the number of prompt tokens processed and
    // successful completion of the mixed-precision diagnostic.
    std::printf("\nPrompt tokens: %d\n", actual_tokens);
    std::printf("Mixed-precision prompt processing PASSED\n");

    // Release the inference context, model, and backend resources.
    cleanup();

    // Return a successful process exit status.
    return 0;
}