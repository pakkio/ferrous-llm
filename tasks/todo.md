# Gemma 4 support (target: E2B-it, Q4_K_M)

Reference: llama.cpp b13876. Build on GTX 1080: FERROUS_CUDA_ARCH=sm_61.

- [x] Tokenizer `gemma4` (merge-based BPE, newline split, <0xXX>, forced BOS); parity with llama-tokenize
- [x] Chat template (<|turn>/<turn|>), EOG tokens
- [x] Config: per-layer head_dim (512 global / 256 SWA), per-layer FFN width, sliding_window_pattern, two rope bases/dims
- [x] Attention: 512-wide head in kernel, V rms norm, no pre-scale, softcap
- [x] Shared KV (last 20 layers read layers 13/14)
- [x] Per-layer embeddings (PLE) incl. decode graph replay
- [x] layer_output_scale, post norms
- [x] Verify: next-token logits close to llama.cpp (2 of 4 long greedy continuations diverge partway); prompt > 512 tokens; existing tests pass
- [x] Docs (PROJECT_STATE.md, README)

Out of scope: vision/audio, 26B MoE, 31B (untested).


## Review
- Gemma 4 E2B runs; tokenizer and logits checked against llama.cpp b13876 (CPU). `cargo test --release` 20/20.
- One test changed: the gqa head_dim guard probe moved from 320 to 544 (limit is now 512).
- Not covered: E4B, 26B/31B, CPU/NVMe tiers, vision/audio. No unit test for the gemma4 tokenizer or kernels yet.

- [x] 12B layout (optional per-layer embeddings, missing attn_v); 30-token chat output identical to llama.cpp
