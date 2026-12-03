# mini-inference-sm120: 3-Week AI Inference Engineering Roadmap
**Target Hardware:** NVIDIA RTX 5060 Ti 16GB (`SM120`, Blackwell) | CUDA 13.4  
**Target Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`BF16`)  
**Goal:** Build a self-contained LLM inference engine from scratch with rung-by-rung benchmarks, `nsys` profiling artifacts, and a Rust frontend for AI Systems / Inference Engineering interviews.

---

## Week 1: Core Engine in Pure Python + PyTorch
* **[W1-D1] Bare-Metal Weight Loader & Model Architecture (`Qwen2.5-1.5B`)**
  * Load `.safetensors` weights directly into GPU VRAM (`bf16`) without `AutoModelForCausalLM`.
  * Implement `RMSNorm`, `RoPE` (with `rope_theta`), `Grouped-Query Attention (GQA)`, and `SwiGLU` MLP.
  * **Gate:** 32-token greedy generation matches Hugging Face `transformers` token-for-token.
* **[W1-D2] Static KV Cache & Roofline Measurement**
  * Pre-allocate contiguous `[layers, batch, kv_heads, max_len, head_dim]` tensors; split `prefill` vs. `decode` paths.
  * **Gate:** Measure single-stream decode `tok/s` against the SM120 memory-bandwidth roofline (`448 GB/s ÷ 3.0 GB ≈ 149 tok/s`).
* **[W1-D3] Paged KV Cache & Block Allocator**
  * Implement physical page pool (`page_size=16`), `free_blocks` queue, and per-sequence `block_table` mapping.
* **[W1-D4] FlashInfer Paged Attention Integration**
  * Construct ragged CSR `indptr`, `paged_kv_indptr`, `paged_kv_indices`, and `last_page_lens` metadata.
  * Wire in `BatchPrefillWithPagedKVCacheWrapper` and `BatchDecodeWithPagedKVCacheWrapper`.
* **[W1-D5] Continuous Batching Scheduler**
  * Implement `waiting` deque $\rightarrow$ `running` list, `add_request()`, and `step()` token event loop.
  * **Gate:** Run 100 concurrent requests (`1024 in / 256 out`) in-process without OOM.
* **[W1-D6] Chunked Prefill (`token_budget = 1024`)**
  * Prioritize all active decode tokens first; slice waiting prefills into `token_budget` chunks.
  * **Gate:** Verify `P99 ITL` latency spikes drop under concurrent arrivals.
* **[W1-D7] Block-Hash Prefix Caching**
  * Implement chained block hashing (`OrderedDict` + reference counting) for full 16-token blocks.
  * **Gate:** Reproduce `0%` vs. `~94%` cache hit rate `TTFT` and throughput split.

---

## Week 2: GPU Profiling (`nsys`), CUDA Graphs & Blackwell Kernels
* **[W2-D8] NVTX Instrumentation & Eager `nsys` Baseline**
  * Wrap `scheduler`, `norm`, `qkv_proj`, `flashinfer`, and `mlp` in `torch.cuda.nvtx` ranges.
  * Capture an `nsys` trace of 10 eager decode steps; identify CPU-to-GPU kernel launch gaps ("bubbles").
* **[W2-D9] Decode CUDA Graph Capture & Padding**
  * Allocate static GPU input/metadata buffers and dummy padding page `0`.
  * Capture `torch.cuda.CUDAGraph` for batch buckets `[1, 2, 4, 8, 16, 32, 64, 128]`.
* **[W2-D10] CUDA Graph `nsys` Verification**
  * Re-capture `nsys` trace on graphed decode; verify launch bubbles disappear and document before/after `TPOT`.
* **[W2-D11] Blackwell (`SM120`) Kernel Shape Lab (`TLX.ops` / Triton vs. `cuBLAS`)**
  * Benchmark `Qwen2.5-1.5B` shapes (`M = 1, 8, 64, 128`, `N = 1536, 8960`) using `triton-utlx` (`tlx_mm`) / custom Triton Split-K GEMM & fused `RMSNorm` vs. `cuBLAS`.
* **[W2-D12] Kernel Integration & Regressions Check**
  * Plug winning shape-specific kernels into the forward pass and verify token parity + `TPOT` delta.

---

## Week 3: Thin Rust Control Plane & Interview Portfolio
* **[W3-D13] Rust (`Axum` + `tokenizers`) OpenAI HTTP Server**
  * Build `/v1/completions` SSE streaming endpoint in Rust using `axum` and Hugging Face `tokenizers`.
* **[W3-D14] Rust-to-Python Engine Bridge**
  * Connect Rust frontend to your Python GPU runner (via `PyO3` or Unix domain socket) and run `vllm bench serve --seed $RANDOM`.
* **[W3-D15] Final Benchmark Matrix & `README.md` Synthesis**
  * Publish rung-by-rung progression table, `nsys` timeline visuals, and head-to-head comparison against `vllm-rs` (`2,092 tok/s`) and `SGLang` (`1,992 tok/s`).
