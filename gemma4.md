# Gemma 4 E2B support

Tested with `gemma-4-E2B-it-Q4_K_M.gguf` on a GTX 1080 (`FERROUS_CUDA_ARCH=sm_61`): about 80 tokens/s decode, about 1.5 GB of VRAM.

## What was added

- **Tokenizer and chat:** the `gemma4` tokenizer, the `<|turn>` chat format and its stop tokens.
- **Model:** per-layer attention settings, 20 layers that reuse earlier layers' attention cache, and per-layer embeddings.
- **Kernels:** attention heads up to 512 wide.

## Checks against llama.cpp b13876

- **Tokenizer:** 9 of 10 test strings give identical token ids. In the other, llama.cpp adds a second `<bos>` when the text already starts with one; ferrous-llm does not.
- **Next-token scores:** the top two tokens come in the same order at 6, 83 and 987 tokens. The score gap between them is close but not identical (for example 2.97 in llama.cpp, 1.90 here).
- **Greedy text:** 2 of 4 continuations of up to 80 tokens are identical. The other two start the same and then drift. This is probably rounding, but it has not been compared layer by layer.
- **Chat:** a two-turn conversation remembered the name from the first turn.
- **Tests:** all 20 existing tests pass. The head-width guard test now probes 544, because 320 is now allowed.

## Limits

- Only the E2B layout is supported. The 12B layout is rejected with an error, E4B is untested, 26B and 31B are not supported.
- The whole model has to fit in VRAM. No CPU or NVMe offload, no vision or audio.
- No unit tests yet for the new tokenizer or kernels.

## Adaptations for Gemma 4

The changes identified before implementation, with their current status.

| Adaptation | Status |
|---|---|
| `gemma4` BPE tokenizer (merge-based, newline splitting, byte fallback, forced BOS) | Done |
| New chat template (`<\|turn>` / `<turn\|>`) and stop tokens | Done |
| Per-layer sliding-window layout from `attention.sliding_window_pattern` | Done |
| Separate head widths for global (512) and sliding-window (256) layers | Done |
| Attention kernels widened to 512 | Done |
| `rope_freqs` applied to full-attention layers only | Done |
| Attention scale 1.0 and a weightless RMS norm on V | Done |
| `layer_output_scale` | Done |
| Shared KV cache for the last 20 layers (E2B / E4B) | Done |
| Per-layer input embeddings, including decode graph replay (E2B / E4B) | Done |
| Per-layer FFN widths | Done |
| CPU / NVMe dense offload path | Pending (full-VRAM only for now) |
| E4B verification | Pending |
| 12B / 31B layouts (no shared KV or per-layer embeddings) | Pending |
| 26B-A4B MoE: parallel MLP and MoE, router changes, GELU experts, fused gate/up, shadow prefetch off | Pending |
| Vision and audio | Out of scope |
