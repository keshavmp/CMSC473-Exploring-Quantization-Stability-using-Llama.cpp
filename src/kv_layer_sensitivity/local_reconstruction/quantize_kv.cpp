/*
 * Quantize and reconstruct per-layer KV-cache tensors offline.
 *
 * Load the original F16 tensors extracted by capture_kv.cpp,
 * convert them to F32, and independently quantize and reconstruct
 * them using GGML's Q8_0 and Q4_0 reference routines.
 *
 * Usage:
 *     quantize_kv existing_output_dir
 *
 * Output:
 *     layer<N>_<k|v>_<q8_0|q4_0>_reconstructed_f32.bin
 *
 * Produces 64 reconstructed tensors per prompt for Llama-3.2-1B.
 * Reconstruction errors are calculated separately by
 * analyze_kv_layer_sensitivity.py.
 *
 * This program does not modify the live KV cache or perform
 * additional model inference.
 */

#include "ggml.h"
#include "ggml-quants.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// Quantize and reconstruct one layer's K or V tensor.
// Return false if validation, quantization, or file operations fail.
static bool process(
    int layer,
    const std::string & name,
    const std::string & type,
    const std::string & dir
) {

    // ============================================================
    // 1. CONSTRUCT INPUT AND OUTPUT FILE PATHS
    // ============================================================

    const std::string prefix =
        dir + "/layer" + std::to_string(layer) + "_";

    // Both quantization formats use the same original F16 reference.
    const std::string input =
        prefix + name + "_f16.bin";

    const std::string output =
        prefix + name + "_" + type + "_reconstructed_f32.bin";

    // ============================================================
    // 2. OPEN AND VALIDATE ORIGINAL F16 TENSOR
    // ============================================================

    FILE * file = std::fopen(input.c_str(), "rb");

    if (!file) {
        std::fprintf(stderr, "Cannot open %s\n", input.c_str());
        return false;
    }

    // Raw tensor files contain no headers or metadata.
    // Infer the number of scalar values from the file size.
    if (std::fseek(file, 0, SEEK_END) != 0) {
        std::fclose(file);
        return false;
    }

    const long file_size = std::ftell(file);

    // Require a nonempty file containing complete F16 values.
    if (file_size <= 0 ||
        file_size % sizeof(ggml_fp16_t) != 0) {
        std::fprintf(stderr, "Invalid input size: %s\n", input.c_str());
        std::fclose(file);
        return false;
    }

    std::rewind(file);

    // For Llama-3.2-1B, count equals populated tokens x 512 values.
    const size_t count =
        static_cast<size_t>(file_size) / sizeof(ggml_fp16_t);

    // ============================================================
    // 3. VALIDATE QUANTIZATION BLOCK SIZE
    // ============================================================

    // Both Q8_0 and Q4_0 operate on blocks of 32 scalar values.
    // Require complete blocks so no padding is necessary.
    if (count % QK8_0 != 0 || count % QK4_0 != 0) {
        std::fprintf(stderr, "Invalid quantization block size\n");
        std::fclose(file);
        return false;
    }

    // ============================================================
    // 4. LOAD ORIGINAL F16 VALUES
    // ============================================================

    std::vector<ggml_fp16_t> fp16(count);

    const size_t read_count = std::fread(
        fp16.data(),
        sizeof(ggml_fp16_t),
        count,
        file
    );

    std::fclose(file);

    if (read_count != count) {
        std::fprintf(stderr, "Unexpected input size\n");
        return false;
    }

    // ============================================================
    // 5. CONVERT ORIGINAL VALUES FROM F16 TO F32
    // ============================================================

    std::vector<float> original(count);
    std::vector<float> reconstructed(count);

    // GGML's reference quantization routines require F32 inputs.
    // Conversion preserves finite F16 values exactly but does not
    // recover precision previously lost during F16 storage.
    for (size_t i = 0; i < count; ++i) {
        original[i] = ggml_fp16_to_fp32(fp16[i]);

        // Reject NaN and infinity before calculating quantization scales.
        if (!std::isfinite(original[i])) {
            std::fprintf(stderr, "Non-finite input value\n");
            return false;
        }
    }

    // ============================================================
    // 6. QUANTIZE AND RECONSTRUCT USING GGML ROUTINES
    // ============================================================

    // Use GGML's actual reference implementations rather than
    // approximating the quantization formats independently.
    if (type == "q8_0") {

        // Each Q8_0 block stores 32 signed 8-bit values
        // and a shared F16 scaling factor.
        std::vector<block_q8_0> blocks(count / QK8_0);

        quantize_row_q8_0_ref(
            original.data(),
            blocks.data(),
            count
        );

        dequantize_row_q8_0(
            blocks.data(),
            reconstructed.data(),
            count
        );

    } else if (type == "q4_0") {

        // Each Q4_0 block stores 32 four-bit values packed
        // into 16 bytes, with a shared F16 scaling factor.
        std::vector<block_q4_0> blocks(count / QK4_0);

        quantize_row_q4_0_ref(
            original.data(),
            blocks.data(),
            count
        );

        dequantize_row_q4_0(
            blocks.data(),
            reconstructed.data(),
            count
        );

    } else {

        std::fprintf(stderr, "Unsupported quantization type\n");
        return false;
    }

    // ============================================================
    // 7. SAVE RECONSTRUCTED F32 VALUES
    // ============================================================

    // Save dequantized numerical values rather than compressed
    // blocks for element-wise comparison against the F16 reference.
    file = std::fopen(output.c_str(), "wb");

    if (!file) {
        std::fprintf(stderr, "Cannot open %s\n", output.c_str());
        return false;
    }

    // Preserve the original scalar count and ordering.
    const size_t written = std::fwrite(
        reconstructed.data(),
        sizeof(float),
        count,
        file
    );

    const int close_result = std::fclose(file);

    // Reject incomplete reconstructed tensor files.
    if (written != count || close_result != 0) {
        std::fprintf(stderr, "Failed to write %s\n", output.c_str());
        return false;
    }

    std::printf(
        "Saved %s (%zu values)\n",
        output.c_str(),
        count
    );

    return true;
}

// ============================================================
// 8. RUN QUANTIZATION ACROSS ALL TRANSFORMER LAYERS
// ============================================================

int main(int argc, char ** argv) {

    // Use the supplied sample directory or default to pilot results.
    const std::string output_dir =
        argc > 1
            ? argv[1]
            : "results/kv_layer_sensitivity/task31_kv_layer_sensitivity/pilot";

    // Llama-3.2-1B contains 16 transformer layers.
    const int n_layers = 16;

    // Evaluate 16 layers x 2 tensor types x 2 quantization formats.
    // Each operation starts from the original F16 reference;
    // Q4_0 is not applied to previously quantized Q8_0 values.
    for (int layer = 0; layer < n_layers; ++layer) {
        for (const std::string & name : {"k", "v"}) {
            for (const std::string & type : {"q8_0", "q4_0"}) {

                // Stop immediately if any configuration fails.
                if (!process(layer, name, type, output_dir)) {
                    return 1;
                }
            }
        }
    }

    return 0;
}