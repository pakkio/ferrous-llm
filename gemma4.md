# Gemma 4 support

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

## 12B

Tested with `gemma-4-12B-it-QAT-Q4_0.gguf` on the same GTX 1080.

- **Layout:** no shared KV, no per-layer embeddings, and full-attention layers have no `attn_v` (the K projection is used as V).
- **Against llama.cpp:** a 30-token greedy chat answer is identical. The raw prompt `The capital of France is` gives `0111111111` in both.
- **Memory:** all 48 layers must be in VRAM, about 6.7 GiB at `--ctx 256`. At `--ctx 1024` it needed `--vram-mb 7100` (about 7.0 GiB).
- **Speed:** load takes 1.5 to 2 minutes; decode is about 4 tokens/s at `--ctx 256` and 2 tokens/s at `--ctx 1024`.
- **Not tested:** prompts longer than the 1024-token sliding window, multi-turn chat.
- **Chat template:** the official template adds an empty thought block to the prompt; ferrous-llm does not, and the model wrote it into its answer.

## E4B

`gemma-4-E4B-it-Q4_K_M.gguf`: on four prompts (one of about 700 tokens) the top next token matches llama.cpp and its log-probability is within about 0.3. No code changes were needed.

## 26B-A4B and 31B: not certified

- **26B-A4B:** `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` loads and answers "The capital of France is" with "Paris", at about 2 tokens/s with `--ctx 1024`. Compared with llama.cpp on four prompts: the top next token matches on three, but on one the top two are swapped, and lower-ranked tokens and scores differ more than on E4B. The cause has not been investigated.
- **26B-A4B re-run on an RTX 4060 Laptop (8 GB, 11 GB RAM):** with `--chat --ctx 2048` it answers "What is the capital of France?" with "Paris" (after an empty thought block). On a 310-token, four-part prompt it decoded 937 tokens at 11.2 tokens/s (prompt 16.7 tokens/s), with 72% of expert reads from VRAM, 28% from RAM and 0.2% from NVMe. The Rust code it wrote compiled and its two tests passed. Not compared with llama.cpp again, so still not certified. On the same machine, loads failed at random with `CUDA error 2` (cuMemAlloc) or `CUDA error 700` on several Gemma models, including E2B and E4B, and the untouched `HEAD` failed too. The errors went away on their own without a code change and I did not find the cause. The E2B and E4B files here are q4_0, not the Q4_K_M files tested earlier, and were not re-checked after the errors cleared.
- **31B:** runs with CPU / NVMe offload; see below. Only short outputs have been compared.

## CPU / NVMe offload (2027-01-01, GTX 1080)

- **Fixed:** CPU and NVMe dense layers skipped `layer_output_scale`, which gave garbage with about 10 or more offloaded layers. Loading also required `attn_v`, which some layers lack.
- **31B Q4_K_M:** with `--vram-mb 6500 --ctx 256` (18 GPU, 13 RAM, 29 NVMe layers) the greedy output matches llama.cpp b13876 on four short prompts (about 6 tokens each). Decode 0.07-0.14 tokens/s. This is a sanity check, not full certification.
- **Speculative n-gram, 12B:** same text with it on and off, 18 of 18 guesses accepted. All on GPU: 5.20 to 5.06 tokens/s. With 15 layers in RAM: 4.39 to 5.09. Rejected guesses (KV rewind) were not exercised. Not tested on 31B.
- These runs used a build from before the qwen35moe commits.

## Limits

- **Certified:** E2B, E4B and 12B. **Not certified:** 26B-A4B and 31B.
- E2B, E4B and 12B were certified fully in VRAM. No vision or audio.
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
| CPU / NVMe dense offload path | Done (short-output check only) |
| E4B verification | Done |
| 12B layout (no shared KV or per-layer embeddings, no `attn_v` on full-attention layers) | Done |
| 31B certification (needs CPU / NVMe offload) | Partial: matches llama.cpp on four short prompts |
| 26B-A4B MoE: parallel MLP and MoE, router changes, GELU experts, fused gate/up, shadow prefetch off | Implemented, not certified |
| Vision and audio | Out of scope |

## Suggested next adaptations

Not implemented yet.

| Adaptation | Why |
|---|---|
| Add the empty `<\|channel>thought` / `<channel\|>` block to the 12B generation prompt when thinking is off | Matches the official template, so answers do not start with those tags |
| Test 12B prompts longer than the 1024-token sliding window, and multi-turn chat | Not covered so far |
| Reduce 12B VRAM use, or allow some layers in RAM | It barely fits in 8 GB and slows down at `--ctx 1024` |
| Compare E2B layer by layer with llama.cpp | Two of four greedy continuations drift; rounding is assumed, not proven |
| Unit tests for the `gemma4` tokenizer and kernels | None yet |
| Certify 31B on longer outputs | Only about 6 tokens compared |
| Certify 26B-A4B against llama.cpp | Top token matches on 3 of 4 prompts; differences not explained |
