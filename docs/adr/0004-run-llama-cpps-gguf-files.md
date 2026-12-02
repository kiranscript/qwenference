# Run llama.cpp's own GGUF files, not our own quantization

The engine loads the same GGUF files llama.cpp benchmarks: BF16, Q8_0 and Q4_0 for the MVP, then Q4_K_M, the format most people run. The weights are then bit-identical to the baseline, so a speed comparison can't be dismissed as "fewer bits per weight" or "worse quality". Quantizing the official safetensors ourselves would have been simpler and would keep the reference's tensor names. But every result would then need a separate quality argument, measured as KL divergence against BF16.

## Pinned files

Files on a Hugging Face `main` branch change. ggml-org re-uploaded the dev checkpoint's BF16 and Q8_0 files three times between April and November 2026, and the later uploads changed the tensor layout and added the MTP head. So every file in the grid is a pinned file: repo, revision and sha256.

Dev checkpoint, from `ggml-org/Qwen3.5-0.8B-GGUF` at revision `1c0b5292de5ccd62235595d1557c0d70d46c3d9d`:

| Format | sha256 |
|---|---|
| BF16 | `1ca0d083937afb71f6d8b21b509e99ffa03d16a9d94ac949dbdd75240357d4de` |
| Q8_0 | `49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30` |
| Q4_0 | made by us, see below; its sha256 is recorded in the grid |

ggml-org's Q4_0 at that revision is still the April 2026 conversion. It uses the older split tensor layout and has no MTP head, unlike the BF16 and Q8_0 next to it. We make our Q4_0 from the pinned BF16 with `llama-quantize` at the pinned llama.cpp commit:

```
llama-quantize --token-embedding-type q8_0 --output-tensor-type q8_0 \
  Qwen3.5-0.8B-BF16.gguf Qwen3.5-0.8B-Q4_0.gguf Q4_0
```

At llama.cpp `111f429` (December 2026) the command is deterministic: two runs give the same file, sha256 `bfbb3f676bd1f00f0005a20b5d08760c9b16f230b6b7bfa56b64d303de910870`, containing only F32, Q8_0 and Q4_0 tensors, the fused layout and the MTP head. The hash can change with the llama.cpp commit, so the grid records the hash made at the pinned commit. The Colab runner remakes the file on every VM and refuses to run if its hash differs (ADR 0006), so the file never has to be hosted. Current llama.cpp still loads ggml-org's older Q4_0 too, but it isn't used.

It is still llama.cpp's file, made by llama.cpp's tool from llama.cpp's published BF16, so both engines load identical bytes. The command and the hash are published. The explicit embedding type keeps the tied embedding at Q8_0, as in ggml-org's file. llama-quantize's default would make it Q6_K, which Release 1 doesn't support. The resulting file has one layout shared with BF16 and Q8_0, and it keeps the MTP head.

Do not substitute files from other publishers. unsloth's "Q4_0" for this checkpoint, for example, mixes Q4_0, Q4_1, Q5_K, Q6_K and Q8_0 tensors.

## Consequences

The loader must undo llama.cpp's conversion: `A_log` is stored as `-exp(A_log)`, RMSNorm weights as `w + 1`, linear-attention V heads are reordered from grouped to tiled order, and the conv1d weight is reshaped. The pinned files also fuse tensors the reference keeps separate: `attn_qkv_gate` holds the linear-attention QKV and output-gate projections, and `ssm_beta_alpha` holds the beta and alpha projections. The forward pass keeps them fused, using one matmul and splitting its output, and the loader also concatenates the full-attention Q, K and V projections and the MLP's gate and up projections at load time, so decode runs fewer, larger matrix-vector multiplies. Only the parity tests split tensors back and map names to the reference's, so tiny-config parity still runs against transformers.

Files are read with `gguf-py`'s memory-mapped `GGUFReader`, and dequantization is checked against `gguf.quants`. We write no GGUF parser of our own.

The tied embedding is 258 MB of the Q4_0 file's 552 MB of weights. That makes the Q8_0 matrix-vector multiply for the output head about half of a Q4_0 cell's bytes read per token.
