# Worklog v1: `mini-inference-sm120` — Model Loading, Tokenization, Embedding Lookup & Layer 0 RMSNorm

* **Repository:** `mini-inference-sm120`
* **Target Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`bfloat16`, 28 layers, `hidden_size = 1536`, `vocab_size = 151936`, `rms_norm_eps = 1e-6`)
* **Implementation File:** `src/v1.py` / `src/v1-1.py`
* **Math Reference:** `docs/step0-1.md`
* **Validation Hardware:**
  * NVIDIA GeForce RTX 2060 SUPER 8GB (`sm_75`, Turing, bare-metal Ubuntu)
  * NVIDIA GeForce RTX 5060 Ti 16GB (`sm_120`, Blackwell, WSL2)

---

## 1. Objective & Design Architecture

Build a clean, zero-duplication baseline for the first stage of LLM inference (Steps 1–6), separating CPU preprocessing from pure GPU compute and supporting both numerical verification (`DEBUG = True`) and CUDA Event benchmarking (`BENCHMARK = True`).

### Execution Pipeline Mapping
1. **Load Model Artifacts** — Single-pass `safetensors` load directly into VRAM (~3088.5 MB).
2. **Tokenization & H2D** — Hugging Face Rust BPE → `torch.long` on `cuda:0`.
3. **Embedding Lookup (Step 0)** — Gather from `model.embed_tokens.weight` → residual stream `x`.
4. **Layer 0 Input RMSNorm (Step 1)** — Manual FP32-accumulation RMSNorm, verified **0.0 max abs error** vs `F.rms_norm`.

---

## 2. Benchmark Results — RTX 2060 SUPER (`sm_75`, bare metal)

Measured with CUDA Events, 50 warmup + 1000 steady-state iterations.

### Short Prompt (`seq_len = 6`)
| Pipeline Stage                          | Cold      | Steady (1000×) |
|-----------------------------------------|-----------|----------------|
| Load Weights → VRAM                     | 1229.79 ms| —              |
| CPU Tokenize + H2D                      | 376.6 µs  | 41.31 µs       |
| GPU Forward (Lookup + RMSNorm)          | 36005.7 µs| **106.63 µs**  |
| Total End-to-End                        | 36382.3 µs| 147.94 µs      |
| VRAM Allocated                          | 3088.38 MB| —              |

### Repeated Prompt (`seq_len = 24`)
| Pipeline Stage                          | Cold      | Steady (1000×) |
|-----------------------------------------|-----------|----------------|
| Load Weights → VRAM                     | 1296.60 ms| —              |
| CPU Tokenize + H2D                      | 454.8 µs  | 73.64 µs       |
| GPU Forward (Lookup + RMSNorm)          | 35780.4 µs| **105.10 µs**  |
| Total End-to-End                        | 36235.3 µs| 178.74 µs      |
| VRAM Allocated                          | 3088.49 MB| —              |

---

## 3. Key Engineering Takeaways from v1 (Turing)

1. At `seq_len ≤ 24` the workload is **heavily kernel-launch bound**. Quadrupling sequence length barely changes GPU time.
2. Unfused RMSNorm consists of ~6 separate PyTorch elementwise kernels → high dispatch overhead.
3. Cold-start penalty on Turing is ~35–36 ms.
4. Single-pass safetensors loading is mandatory on 8 GB cards to avoid OOM.

---

## 4. Cross-Architecture Validation — RTX 5060 Ti (`sm_120`, WSL2)

### Latest Clean Run (`seq_len = 24`, bfloat16)
| Pipeline Stage                          | Cold          | Steady (1000×) |
|-----------------------------------------|---------------|----------------|
| Load Weights → VRAM                     | 2032.91 ms    | —              |
| CPU Tokenize + H2D                      | 577.1 µs      | 59.01 µs       |
| GPU Forward (Lookup + RMSNorm)          | 133929.9 µs   | **126.61 µs**  |
| Total End-to-End                        | 134507.1 µs   | 185.62 µs      |
| VRAM Allocated                          | 3088.49 MB    | —              |

### Side-by-Side (Best Steady-State)

| Metric (seq_len=24)               | 2060 SUPER (bare) | 5060 Ti (WSL2)   | Delta      |
|-----------------------------------|-------------------|------------------|------------|
| GPU Forward                       | 105.10 µs         | 126.61 µs        | +20.5%     |
| Total End-to-End                  | 178.74 µs         | 185.62 µs        | +3.8%      |
| Cold GPU Forward                  | ~35.8 ms          | ~134 ms          | ~3.7×      |

Earlier runs on the 5060 Ti showed higher variance (202–310 µs), confirming sensitivity to WSL scheduling and power state.

---

## 5. Decision & Next Step

v1 (Embed + RMSNorm) is complete and numerically verified on both architectures.

**Next milestone (Roadmap W1-D1 continuation):**  
Implement Layer 0 Self-Attention (QKV projections + RoPE + GQA + output projection + residual) in `src/v2.py`.

Detailed WSL / Blackwell overhead analysis has been moved to `docs/findings-wsl.md`.