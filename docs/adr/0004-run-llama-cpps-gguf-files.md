# Run llama.cpp's own GGUF files, not our own quantization

The engine loads the same GGUF files llama.cpp benchmarks: BF16, Q8_0 and Q4_0 for the MVP, then Q4_K_M, the format most people run. The weights are then bit-identical to the baseline, so a speed comparison can't be dismissed as "fewer bits per weight" or "worse quality". Quantizing the official safetensors ourselves would have been simpler and would keep the reference's tensor names. But every result would then need a separate quality argument, measured as KL divergence against BF16.

## Consequences

The loader must undo llama.cpp's conversion: `A_log` is stored as `-exp(A_log)`, RMSNorm weights as `w + 1`, linear-attention V heads are reordered from grouped to tiled order, and the conv1d weight is reshaped. Tensor names are mapped back to the reference's, so tiny-config parity still runs against transformers.
