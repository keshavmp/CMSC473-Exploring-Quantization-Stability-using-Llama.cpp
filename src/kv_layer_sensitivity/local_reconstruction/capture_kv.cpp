/*
 * Task 31: Layer-wise KV-cache sensitivity — Local reconstruction
 *
 * This program captures the original F16 key (K) and value (V)
 * cache tensors from every transformer layer after processing
 * an input prompt.
 *
 * The captured tensors serve as reference data for the offline
 * Q4_0 and Q8_0 quantization and reconstruction experiments
 * performed by quantize_kv.cpp.
 *
 * This program does not quantize the KV cache or measure
 * downstream model quality. Its purpose is to extract the
 * original cache values for subsequent reconstruction analysis.
 *
 * Run from the repository root: capture_kv "prompt" existing_output_dir
 *
 * Requires the llama.cpp KV accessor patch, which exposes
 * the internal V-cache storage through get_v_storage().
 */

// llama.cpp public API for model loading, tokenization,
// context initialization, and inference.
#include "llama.h"

// Internal llama.cpp KV-cache implementation.
// Provides access to individual layers' K and V storage.
#include "llama-kv-cache.h"

// GGML tensor definitions, data types, and tensor size utilities.
#include "ggml.h"

// Backend-independent tensor access, including GPU-backed tensors.
#include "ggml-backend.h"

#include <algorithm>

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

int main(int argc, char ** argv) {

    // ============================================================
    // 1. EXPERIMENT CONFIGURATION
    // ============================================================

    // Keep model weight quantization fixed at Q2_K throughout
    // the experiment to isolate the effects of KV-cache quantization.
    const char * model_path =
        "models/Llama-3.2-1B-Instruct-Q2_K.gguf";

    // Accept a workload prompt as the first command-line argument.
    // Use a default diagnostic prompt when no argument is supplied.
    const char * prompt =
        argc > 1 ? argv[1] : "Explain how transformer attention works.";

    // Accept a sample-specific output directory as the second argument.
    // Default to the pilot experiment directory for standalone testing.
    // The output directory must already exist.
    const std::string output_dir =
        argc > 2 ? argv[2] : "results/kv_layer_sensitivity/task31_kv_layer_sensitivity/pilot";

    // ============================================================
    // 2. INITIALIZE BACKEND AND LOAD MODEL
    // ============================================================

    // Initialize llama.cpp's available computation backends.
    llama_backend_init();

    // Start with the default model parameters and request GPU
    // offloading for all model layers. A value of 99 exceeds the
    // number of layers in Llama-3.2-1B, allowing full layer offloading
    // when supported by the available backend.
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 99;

    // Load the fixed Q2_K GGUF model into memory.
    llama_model * model =
        llama_model_load_from_file(model_path, model_params);

    // Terminate if model loading fails and release backend resources.
    if (!model) {
        std::fprintf(stderr, "Failed to load model\n");
        llama_backend_free();
        return 1;
    }

    // ============================================================
    // 3. CONFIGURE INFERENCE CONTEXT AND BASELINE KV CACHE
    // ============================================================

    // Initialize the context using llama.cpp's default parameters.
    llama_context_params ctx_params = llama_context_default_params();

    // Allocate a maximum context capacity of 4096 tokens and
    // process prompts in logical batches of up to 512 tokens.
    ctx_params.n_ctx = 4096;
    ctx_params.n_batch = 512;

    // Store both K and V cache tensors in F16.
    // These tensors provide the reference values against which
    // the reconstructed Q4_0 and Q8_0 tensors will be compared.
    ctx_params.type_k = GGML_TYPE_F16;
    ctx_params.type_v = GGML_TYPE_F16;

    // Enable Flash Attention, which also supports the expected
    // non-transposed V-cache storage layout for this experiment.
    ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    // Create the inference context and allocate associated resources,
    // including the KV cache.
    llama_context * ctx = llama_init_from_model(model, ctx_params);

    // Release previously allocated resources if context creation fails.
    if (!ctx) {
        std::fprintf(stderr, "Failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // ============================================================
    // 4. TOKENIZE INPUT PROMPT
    // ============================================================

    // Retrieve the vocabulary associated with the loaded model.
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // First tokenization pass: determine the required token buffer size.
    // Passing nullptr and a capacity of zero allows llama.cpp to
    // report the number of tokens needed without storing them.
    int32_t n_tokens = llama_tokenize(
        vocab,
        prompt,
        (int32_t) std::strlen(prompt),
        nullptr,
        0,
        true,   // Add model-defined special tokens when appropriate.
        false   // Do not parse special-token strings in the prompt.
    );

    // llama_tokenize returns a negative required token count when
    // the supplied token buffer is too small.
    if (n_tokens < 0) {
        n_tokens = -n_tokens;
    }

    // Ensure that the prompt produces a valid, nonempty token sequence.
    if (n_tokens <= 0) {
        std::fprintf(stderr, "Tokenization failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // Allocate enough space to store the complete tokenized prompt.
    std::vector<llama_token> tokens(n_tokens);

    // Second tokenization pass: populate the allocated token buffer
    // with the actual token IDs used during model inference.
    int32_t actual_tokens = llama_tokenize(
        vocab,
        prompt,
        (int32_t) std::strlen(prompt),
        tokens.data(),
        (int32_t) tokens.size(),
        true,
        false
    );

    // Verify that the second tokenization pass succeeded.
    if (actual_tokens <= 0) {
        std::fprintf(stderr, "Tokenization failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::printf("Prompt tokens: %d\n", actual_tokens);

    // Ensure the complete prompt fits within the allocated context.
    // This experiment requires all prompt tokens to remain in the
    // cache without context shifting or token eviction.
    if (actual_tokens > static_cast<int32_t>(llama_n_ctx(ctx))) {
        std::fprintf(stderr, "Prompt exceeds context capacity\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // ============================================================
    // 5. PROCESS PROMPT AND POPULATE KV CACHE
    // ============================================================

    // Retrieve the configured logical batch capacity.
    // Processing the prompt in batches allows prompts longer than
    // a single batch to be evaluated within the same context.
    const int32_t batch_size =
        static_cast<int32_t>(llama_n_batch(ctx));

    // Process consecutive chunks of the tokenized prompt.
    // The same context is reused so that previously computed K/V
    // values remain available as additional tokens are processed.
    for (int32_t offset = 0;
        offset < actual_tokens;
        offset += batch_size) {

        // Limit the final batch to the number of remaining tokens.
        const int32_t chunk_size =
            std::min(batch_size, actual_tokens - offset);

        // Construct a llama.cpp batch referencing the current
        // segment of the token buffer.
        llama_batch batch = llama_batch_get_one(
            tokens.data() + offset,
            chunk_size
        );

        // Execute the model's forward pass for the current batch.
        // During attention computation, each transformer layer
        // generates and stores its K and V representations.
        //
        // No new tokens are sampled or generated in this experiment;
        // only the input prompt is processed.
        const int32_t decode_result = llama_decode(ctx, batch);

        // Stop if inference fails, since an incomplete prompt would
        // produce an incomplete or invalid reference KV cache.
        if (decode_result != 0) {
            std::fprintf(
                stderr,
                "llama_decode failed at offset %d: %d\n",
                offset,
                decode_result
            );

            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }

        // Report progress through the input prompt.
        std::printf(
            "Processed tokens: %d/%d\n",
            offset + chunk_size,
            actual_tokens
        );
    }

    std::printf("Prompt decoded successfully.\n");

    // Synchronize the inference context to ensure that asynchronous
    // backend operations, including Metal GPU operations, have
    // completed before reading the populated KV-cache tensors.
    llama_synchronize(ctx);

    // ============================================================
    // 6. ACCESS INTERNAL KV-CACHE STORAGE
    // ============================================================

    // Retrieve the generic memory interface associated with the
    // inference context.
    llama_memory_t memory = llama_get_memory(ctx);

    // Cast the generic memory interface to llama_kv_cache so that
    // individual transformer layers' internal K/V tensors can be
    // accessed through the cache storage methods.
    auto * kv = dynamic_cast<llama_kv_cache *>(memory);

    // Verify that the model uses the expected KV-cache implementation.
    // Other memory implementations may not expose the same interface.
    if (!kv) {
        std::fprintf(stderr, "KV cache cast failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // ============================================================
    // 7. VALIDATE OCCUPIED KV-CACHE CELLS
    // ============================================================

    // Retrieve cache-cell metadata for sequence ID 0.
    // This experiment processes one prompt in a fresh context,
    // so only a single sequence is required.
    const auto & cells = kv->get_cells(0);

    // Count the cache cells actually populated during prompt processing.
    // The allocated context capacity may be much larger than the
    // number of tokens present in the input prompt.
    const size_t occupied_tokens = cells.get_used();

    // Report cache occupancy and the occupied index range.
    std::printf("Occupied KV cells: %zu\n", occupied_tokens);
    std::printf("First occupied cell: %u\n", cells.used_min());
    std::printf("Last occupied cell + 1: %u\n", cells.used_max_p1());

    // Validate the cache layout before extracting raw tensor bytes.
    //
    // The extraction method assumes:
    //   1. Every input token occupies one cache cell.
    //   2. The first occupied cell begins at index zero.
    //   3. All occupied cells form a contiguous range.
    //
    // These conditions allow the populated tensor data to be read
    // directly from byte offset zero without including unused cells.
    if (occupied_tokens != static_cast<size_t>(actual_tokens) ||
        cells.used_min() != 0 ||
        cells.used_max_p1() != occupied_tokens)  {
        std::fprintf(stderr, "Unexpected occupied KV-cell layout\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // ============================================================
    // 8. BINARY FILE WRITING HELPER
    // ============================================================

    // Define a reusable helper that writes raw tensor bytes to disk.
    // Binary storage preserves the original F16 representation
    // without converting values to text or introducing rounding.
    auto save_binary = [](
        const std::string & path,
        const std::vector<uint8_t> & data
    ) {

        // Open the destination file in binary write mode.
        FILE * file = std::fopen(path.c_str(), "wb");

        if (!file) {
            std::fprintf(stderr, "Failed to open %s\n", path.c_str());
            return false;
        }

        // Write the complete byte buffer to the output file.
        // Each element has a size of one byte.
        const size_t written = std::fwrite(
            data.data(), 1, data.size(), file
        );

        // Close the file and check whether the operation succeeded.
        const int close_result = std::fclose(file);

        // Ensure that the complete tensor was written successfully.
        // Partial files would invalidate subsequent reconstruction
        // error calculations.
        if (written != data.size() || close_result != 0) {
            std::fprintf(stderr, "Failed to write %s\n", path.c_str());
            return false;
        }

        return true;
    };

    // ============================================================
    // 9. EXTRACT K AND V TENSORS FROM EVERY TRANSFORMER LAYER
    // ============================================================

    // Retrieve the number of transformer layers from model metadata
    // rather than hardcoding the layer count in the capture program.
    // Llama-3.2-1B contains 16 transformer layers.
    const int n_layers = llama_model_n_layer(model);

    std::printf("Transformer layers: %d\n", n_layers);

    // Capture the K and V tensors independently for every layer.
    // This enables subsequent comparisons of quantization sensitivity
    // across layers and between the two cache tensor types.
    for (int layer = 0; layer < n_layers; ++layer) {

        // Retrieve pointers to the layer's underlying GGML tensors.
        // get_k_storage() is provided by the original llama.cpp code.
        // get_v_storage() is exposed through the Phase 3 accessor patch.
        ggml_tensor * k = kv->get_k_storage(layer);
        ggml_tensor * v = kv->get_v_storage(layer);

        // Ensure both tensor pointers were retrieved successfully.
        if (!k || !v) {
            std::fprintf(
                stderr,
                "K/V tensor retrieval failed at layer %d\n",
                layer
            );
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }

        // Check that both tensors use the expected F16 data type
        // and have matching first dimensions.
        //
        // These checks support the assumed non-transposed cache layout
        // used by the extraction method. The layout assumption is
        // specific to the model and Flash Attention configuration.
        if (k->type != GGML_TYPE_F16 ||
            v->type != GGML_TYPE_F16 ||
            k->ne[0] != v->ne[0]) {
            std::fprintf(
                stderr,
                "Unexpected KV tensor layout at layer %d\n",
                layer
            );
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }

        // The first tensor dimension represents the number of
        // cached scalar values per token across all KV heads.
        //
        // For Llama-3.2-1B:
        //   8 KV heads * 64 values per head = 512 values per token.
        const size_t values_per_token =
            static_cast<size_t>(k->ne[0]);

        // Calculate the number of bytes containing actual prompt data.
        //
        // Populated bytes =
        //     occupied tokens * values per token * 2 bytes per F16 value.
        //
        // Excluding unused cache capacity prevents empty cells from
        // influencing the reconstruction error measurements.
        const size_t populated_bytes =
            occupied_tokens *
            values_per_token *
            sizeof(uint16_t);

        // Ensure that the requested byte range does not exceed
        // either tensor's allocated storage.
        if (populated_bytes > ggml_nbytes(k) ||
            populated_bytes > ggml_nbytes(v)) {
            std::fprintf(
                stderr,
                "Populated data exceeds tensor size at layer %d\n",
                layer
            );
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }

        // ========================================================
        // 10. READ POPULATED TENSOR DATA
        // ========================================================

        // Define a helper that copies only the populated portion
        // of a GGML tensor into a host-side byte buffer.
        auto read_populated = [&](ggml_tensor * tensor) {
            std::vector<uint8_t> data(populated_bytes);

            // Use GGML's backend-independent tensor access API.
            // This allows tensor data to be retrieved even when
            // its storage is managed by the Metal GPU backend.
            //
            // Reading begins at byte offset zero because the
            // contiguous cache-cell layout was validated earlier.
            ggml_backend_tensor_get(
                tensor,
                data.data(),
                0,
                populated_bytes
            );

            return data;
        };

        // Retrieve the original F16 values for both cache tensors.
        // The tensors are copied without quantization or modification.
        auto k_data = read_populated(k);
        auto v_data = read_populated(v);

        // ========================================================
        // 11. SAVE LAYER-SPECIFIC REFERENCE TENSORS
        // ========================================================

        // Construct a filename prefix containing the transformer
        // layer index so that each tensor can be identified during
        // subsequent quantization and reconstruction analysis.
        const std::string prefix =
            output_dir + "/layer" + std::to_string(layer);

        // Save the original F16 key-cache tensor.
        const bool saved_k = save_binary(
            prefix + "_k_f16.bin",
            k_data
        );

        // Save the original F16 value-cache tensor.
        const bool saved_v = save_binary(
            prefix + "_v_f16.bin",
            v_data
        );

        // Both reference tensors must be saved successfully before
        // proceeding to the next transformer layer.
        if (!saved_k || !saved_v) {
            std::fprintf(
                stderr,
                "Failed to save tensors at layer %d\n",
                layer
            );
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }

        // Report successful extraction and the size of each tensor.
        std::printf(
            "Saved layer %d K/V (%zu bytes each)\n",
            layer,
            populated_bytes
        );
    }

    // ============================================================
    // 12. RELEASE RESOURCES
    // ============================================================

    // Release resources in reverse order of initialization:
    // inference context, model, and backend.
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    // Successful completion indicates that both F16 cache tensors
    // were captured and saved for every transformer layer.
    return 0;
}
