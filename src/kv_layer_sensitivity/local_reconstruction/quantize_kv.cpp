
/*
 * Task 31: Layer-wise KV-cache sensitivity — Local reconstruction
 *
 * This program loads the original F16 key (K) and value (V)
 * cache tensors extracted by capture_kv.cpp and performs offline
 * quantization and reconstruction using Q8_0 and Q4_0.
 *
 * For each transformer layer and cache tensor:
 *   1. Load the original F16 values.
 *   2. Convert the values to F32 for quantization.
 *   3. Quantize using GGML's reference quantization routines.
 *   4. Dequantize the compressed values back to F32.
 *   5. Save the reconstructed values for error analysis.
 *
 * The reconstructed tensors are subsequently compared against
 * the original F16 tensors in analyze_kv_layer_sensitivity.py.
 *
 * This program measures local quantization distortion without
 * performing additional model inference or modifying the live
 * KV cache. Downstream effects on model output distributions
 * are investigated separately in the KL divergence experiment.
 *
 * Run after capture: quantize_kv existing_output_dir
 *
 * Used by both the pilot and full workload experiments.
 */

// GGML data types and floating-point conversion utilities.
#include "ggml.h"

// GGML quantization block definitions and reference
// quantization/dequantization routines.
#include "ggml-quants.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// ============================================================
// 1. PROCESS AN INDIVIDUAL CACHE TENSOR
// ============================================================

/*
 * Quantize and reconstruct one cache tensor for a specific
 * transformer layer and quantization format.
 *
 * Parameters:
 *   layer: Transformer layer index (0–15).
 *   name:  Cache tensor type ("k" or "v").
 *   type:  Quantization format ("q8_0" or "q4_0").
 *   dir:   Directory containing the original F16 tensor files
 *          and where reconstructed tensors will be saved.
 *
 * Returns:
 *   true if quantization, reconstruction, and file writing
 *   complete successfully; false otherwise.
 */
static bool process(
    int layer,
    const std::string & name,
    const std::string & type,
    const std::string & dir
) {

    // ============================================================
    // 2. CONSTRUCT INPUT AND OUTPUT FILE PATHS
    // ============================================================

    // Identify the tensor files associated with the current layer.
    const std::string prefix =
        dir + "/layer" + std::to_string(layer) + "_";

    // Locate the original F16 tensor produced by capture_kv.cpp.
    // The same original tensor is used for both quantization formats
    // to ensure a consistent reference for comparison.
    const std::string input =
        prefix + name + "_f16.bin";

    // Construct a separate output filename for each quantization
    // format so that Q8_0 and Q4_0 reconstructions do not overwrite
    // each other or the original F16 tensor.
    const std::string output =
        prefix + name + "_" + type + "_reconstructed_f32.bin";

    // ============================================================
    // 3. OPEN AND VALIDATE ORIGINAL F16 TENSOR
    // ============================================================

    // Open the original tensor in binary read mode to preserve
    // its exact stored F16 representation.
    FILE * file = std::fopen(input.c_str(), "rb");

    // Stop if the required reference tensor cannot be accessed.
    if (!file) {
        std::fprintf(stderr, "Cannot open %s\n", input.c_str());
        return false;
    }

    // Move to the end of the file to determine its total size.
    // The raw binary files contain no tensor metadata or headers,
    // so the number of stored values is inferred from file size.
    if (std::fseek(file, 0, SEEK_END) != 0) {
        std::fclose(file);
        return false;
    }

    // Retrieve the total number of bytes in the input file.
    const long file_size = std::ftell(file);

    // Ensure that the file is nonempty and contains a whole
    // number of F16 values. Each F16 value occupies two bytes.
    if (file_size <= 0 ||
        file_size % sizeof(ggml_fp16_t) != 0) {
        std::fprintf(stderr, "Invalid input size: %s\n", input.c_str());
        std::fclose(file);
        return false;
    }

    // Return to the beginning of the file before reading its contents.
    std::rewind(file);

    // Calculate the total number of scalar values in the tensor.
    //
    // For the captured Llama-3.2-1B cache layout:
    //   count = number of populated tokens * 512 values per token.
    //
    // This allows tensors from prompts of different lengths
    // to be processed without hardcoding the token count.
    const size_t count =
        static_cast<size_t>(file_size) / sizeof(ggml_fp16_t);

    // ============================================================
    // 4. VALIDATE QUANTIZATION BLOCK SIZE
    // ============================================================

    // Q8_0 and Q4_0 are block-based quantization formats.
    // Both operate on groups of 32 consecutive scalar values.
    //
    // QK8_0 and QK4_0 are GGML constants defining the number
    // of values represented by each quantization block.
    //
    // Require the tensor size to be divisible by both block sizes
    // so that every value can be quantized without padding or
    // incomplete blocks.
    if (count % QK8_0 != 0 || count % QK4_0 != 0) {
        std::fprintf(stderr, "Invalid quantization block size\n");
        std::fclose(file);
        return false;
    }

    // ============================================================
    // 5. LOAD ORIGINAL F16 VALUES
    // ============================================================

    // Allocate a buffer for all original half-precision values.
    std::vector<ggml_fp16_t> fp16(count);

    // Read the raw F16 values from the binary file into memory.
    const size_t read_count = std::fread(
        fp16.data(),
        sizeof(ggml_fp16_t),
        count,
        file
    );

    // The input file is no longer needed after loading its contents.
    std::fclose(file);

    // Ensure that the entire tensor was read successfully.
    // Missing values would invalidate the reconstruction comparison.
    if (read_count != count) {
        std::fprintf(stderr, "Unexpected input size\n");
        return false;
    }

    // ============================================================
    // 6. CONVERT ORIGINAL VALUES FROM F16 TO F32
    // ============================================================

    // Allocate two single-precision buffers:
    //   original: F32 representation of the original F16 values.
    //   reconstructed: F32 values recovered after quantization
    //                  and dequantization.
    std::vector<float> original(count);
    std::vector<float> reconstructed(count);

    // Convert each original F16 value to F32 because GGML's
    // reference quantization routines accept floating-point
    // input values in single precision.
    //
    // Converting finite F16 values to F32 preserves their numerical
    // values exactly. It does not recover precision lost when
    // the original KV cache was stored in F16.
    for (size_t i = 0; i < count; ++i) {
        original[i] = ggml_fp16_to_fp32(fp16[i]);

        // Reject NaN and infinity values before quantization.
        // Non-finite inputs could produce invalid quantization
        // scales and unreliable reconstruction error measurements.
        if (!std::isfinite(original[i])) {
            std::fprintf(stderr, "Non-finite input value\n");
            return false;
        }
    }

    // ============================================================
    // 7. QUANTIZE AND RECONSTRUCT USING GGML ROUTINES
    // ============================================================

    // Use GGML's reference quantization implementations rather
    // than a custom approximation of Q8_0 or Q4_0.
    //
    // This ensures that the experiment uses the actual GGML
    // quantization formats, including their block-level scales
    // and quantized integer representations.
    //
    // Quantization compresses the original values into a
    // lower-precision representation. Dequantization reconstructs
    // approximate floating-point values from that representation.
    if (type == "q8_0") {

        // --------------------------------------------------------
        // 7A. Q8_0 QUANTIZATION AND RECONSTRUCTION
        // --------------------------------------------------------

        // Allocate one Q8_0 block for every 32 original values.
        // Each block stores 32 signed 8-bit quantized values
        // together with a shared F16 scaling factor.
        std::vector<block_q8_0> blocks(count / QK8_0);

        // Quantize the original F32 values into Q8_0 blocks
        // using GGML's reference implementation.
        //
        // The quantization process approximates the original
        // floating-point values using lower-precision integers
        // and a shared scale for each block.
        quantize_row_q8_0_ref(
            original.data(),
            blocks.data(),
            count
        );

        // Dequantize the Q8_0 blocks back into F32 values.
        // These reconstructed values approximate the original
        // F16 reference values after Q8_0 quantization.
        dequantize_row_q8_0(
            blocks.data(),
            reconstructed.data(),
            count
        );

    } else if (type == "q4_0") {

        // --------------------------------------------------------
        // 7B. Q4_0 QUANTIZATION AND RECONSTRUCTION
        // --------------------------------------------------------

        // Allocate one Q4_0 block for every 32 original values.
        // Each block stores 32 four-bit quantized values packed
        // into 16 bytes, together with a shared F16 scaling factor.
        std::vector<block_q4_0> blocks(count / QK4_0);

        // Quantize the same original F32 values into Q4_0 blocks.
        //
        // Q4_0 provides fewer representable quantized levels than
        // Q8_0, resulting in greater compression but generally
        // larger reconstruction errors.
        quantize_row_q4_0_ref(
            original.data(),
            blocks.data(),
            count
        );

        // Dequantize the Q4_0 blocks back into F32 values.
        // Using the same output precision for both formats
        // allows their reconstruction errors to be compared
        // consistently against the original reference tensor.
        dequantize_row_q4_0(
            blocks.data(),
            reconstructed.data(),
            count
        );

    } else {

        // Reject unsupported quantization formats.
        // This experiment is restricted to Q8_0 and Q4_0.
        std::fprintf(stderr, "Unsupported quantization type\n");
        return false;
    }

    // ============================================================
    // 8. SAVE RECONSTRUCTED F32 VALUES
    // ============================================================

    // Open the destination file in binary write mode.
    //
    // Save the dequantized F32 values rather than the compressed
    // quantization blocks because the subsequent Python analysis
    // compares reconstructed numerical values against the original
    // F16 reference values.
    file = std::fopen(output.c_str(), "wb");

    if (!file) {
        std::fprintf(stderr, "Cannot open %s\n", output.c_str());
        return false;
    }

    // Write all reconstructed values to disk as F32 scalars.
    //
    // The reconstructed tensor contains the same number of
    // values, in the same order, as the original F16 tensor.
    // Each reconstructed value occupies four bytes.
    const size_t written = std::fwrite(
        reconstructed.data(),
        sizeof(float),
        count,
        file
    );

    // Close the output file and record whether closing succeeded.
    const int close_result = std::fclose(file);

    // Ensure that all reconstructed values were saved successfully.
    // Partial output files would prevent element-wise comparison
    // against the original reference tensor.
    if (written != count || close_result != 0) {
        std::fprintf(stderr, "Failed to write %s\n", output.c_str());
        return false;
    }

    // Report the output filename and number of reconstructed values.
    std::printf(
        "Saved %s (%zu values)\n",
        output.c_str(),
        count
    );

    // Indicate successful processing of this layer, tensor,
    // and quantization format.
    return true;
}

// ============================================================
// 9. RUN QUANTIZATION ACROSS ALL TRANSFORMER LAYERS
// ============================================================

int main(int argc, char ** argv) {

    // Accept the directory containing the captured F16 tensors
    // as the first command-line argument.
    //
    // During workload experiments, run_kv_layer_sensitivity.py
    // supplies the corresponding sample directory.
    // When executed without arguments, use the pilot directory.
    const std::string output_dir =
        argc > 1
            ? argv[1]
            : "results/kv_layer_sensitivity/task31_kv_layer_sensitivity/pilot";

    // Llama-3.2-1B contains 16 transformer layers.
    // The original capture program produces one K tensor and
    // one V tensor for each of these layers.
    const int n_layers = 16;

    // Evaluate every combination of:
    //   16 transformer layers
    //   2 cache tensor types (K and V)
    //   2 quantization formats (Q8_0 and Q4_0)
    //
    // This produces 64 reconstructed F32 tensor files per prompt.
    //
    // Each quantization operation is independent and starts from
    // the original F16 reference tensor. Q4_0 quantization is not
    // performed on values previously quantized to Q8_0.
    for (int layer = 0; layer < n_layers; ++layer) {
        for (const std::string & name : {"k", "v"}) {
            for (const std::string & type : {"q8_0", "q4_0"}) {

                // Quantize, reconstruct, and save the current
                // layer/tensor/precision combination.
                //
                // Terminate immediately if any combination fails
                // to avoid treating an incomplete experiment
                // as a successful run.
                if (!process(layer, name, type, output_dir)) {
                    return 1;
                }
            }
        }
    }

    // All 64 reconstruction configurations completed successfully.
    // The output files are ready for reconstruction error analysis.
    return 0;
}