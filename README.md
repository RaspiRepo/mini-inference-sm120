# mini-inference-sm120

From-scratch LLM inference engine for **Qwen2.5-1.5B-Instruct**, built step-by-step in pure PyTorch, with the goal of progressing to high-performance custom CUDA kernels targeting **NVIDIA Blackwell (SM120)**.

**Target Hardware:** NVIDIA RTX 5060 Ti 16GB (Blackwell, `sm_120`)  
**Reference Hardware:** NVIDIA RTX 2060 SUPER 8GB (Turing, `sm_75`)  
**Model:** [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (BF16)

---

## Project Goal

Build a complete, educational, and performant inference engine from the ground up:

- Clear step-by-step PyTorch reference implementation
- Detailed worklogs and mathematical notes
- Progressive optimization (CUDA Graphs → custom kernels)
- Final target: competitive decode performance on Blackwell with a thin Rust control plane

---

## Current Status

### ✅ v1 — Complete
**Scope:** Model loading → Tokenization → Embedding Lookup → Layer 0 Input RMSNorm

| Component              | Status      | Notes                                      |
|------------------------|-------------|--------------------------------------------|
| Safetensors loader     | Done        | Single-pass direct to VRAM (~3088 MB)      |
| HuggingFace Tokenizer  | Done        | Rust-backed BPE                            |
| Embedding Lookup       | Done        | Residual stream preserved                  |
| RMSNorm (manual)       | Done        | FP32 accumulation, 0.0 max error vs `F.rms_norm` |
| Benchmarking harness   | Done        | Cold / Steady + optional Launch Overhead Sweep |

#### Performance Snapshot (`seq_len=24`, BF16)

| GPU                        | Environment     | GPU Forward (Steady) | Notes                     |
|---------------------------|------------------|----------------------|---------------------------|
| RTX 2060 SUPER            | Bare-metal Ubuntu| **~104–106 µs**     | Clean reference           |
| RTX 5060 Ti               | WSL2             | **~127 µs**         | Higher launch overhead    |

> Detailed analysis of WSL2 overhead on Blackwell is available in [`docs/findings-wsl.md`](docs/findings-wsl.md).

---

## Roadmap Overview

**Week 1** — Core Engine (Pure Python + PyTorch)  
- [x] v1: Load + Embed + RMSNorm  
- [ ] v2: Layer 0 Self-Attention (QKV + RoPE + GQA + Output)  
- [ ] Full decoder layer + token parity with Hugging Face  
- [ ] Static KV Cache + basic generate loop  

**Week 2** — Performance & Profiling  
- CUDA Graphs for decode  
- `nsys` profiling  
- Custom kernels (RMSNorm, GEMM shapes) for SM120  

**Week 3** — Production-leaning features + Rust frontend  
- Paged KV Cache  
- Continuous batching  
- Thin Rust (Axum) OpenAI-compatible server  

Full detailed roadmap: [`docs/ROADMAP.md`](docs/ROADMAP.md)

---

## Repository Structure

```text
.
├── docs/
│   ├── ROADMAP.md
│   ├── step0-1.md
│   ├── flow.md
│   ├── v1-worklog.md
│   └── findings-wsl.md
├── src/
│   └── v1.py                  ← Current reference implementation
└── tests/

```

## Requirements
pip install torch safetensors tokenizers

# Run benchmark (default)
python src/v1.py

# Run with debug prints (set BENCHMARK = False inside the file)