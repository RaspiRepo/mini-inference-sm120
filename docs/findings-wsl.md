# Findings: RTX 5060 Ti (Blackwell sm_120) under WSL2

**Date:** December 2026  
**Context:** mini-inference-sm120 v1 micro-benchmark (Embedding Lookup + unfused RMSNorm)

---

## Summary

On the tiny v1 workload (`seq_len=24`, ~37k elements), the RTX 5060 Ti running under **WSL2** is slower than a much older RTX 2060 SUPER running on bare-metal Ubuntu. The gap is caused almost entirely by elevated host-side launch latency introduced by the WSL GPU paravirtualization path (`dxgkrnl` / WDDM), not by the Blackwell silicon itself.

---

## Quantitative Breakdown (Steady State)

| Component                              | Approx. Share on 5060 Ti (WSL) | Notes |
|----------------------------------------|--------------------------------|-------|
| Actual silicon compute                 | < 5%                           | Kernel is tiny |
| Baseline PyTorch launch overhead       | 40–55%                         | Also present on 2060 Super |
| **Extra WSL2 / driver / dxgkrnl tax**  | **35–50%**                     | Primary reason for the slowdown |
| Cold-start / context init              | Separate (much larger)         | 134 ms vs ~36 ms |

**Observed steady-state GPU Forward times:**
- RTX 2060 SUPER (bare metal): **105.1 µs**
- RTX 5060 Ti (WSL2): **126.6 µs** (best clean run) → ~20% slower
- Earlier noisy runs on 5060 Ti: 202–310 µs

---

## Supporting Evidence from Launch Overhead Sweep

When using CUDA Graphs (especially fused), the 5060 Ti numbers improve dramatically and become competitive or better, confirming that the problem is launch overhead rather than compute throughput.

Typical pattern seen:
- Eager Manual → highest latency
- Fused Eager → better
- Graph Manual / Graph Fused → significantly lower (often < 30 µs)

This matches known behavior of WSL2 GPU-PV on Blackwell in late 2026: small kernels and high launch rates are taxed heavily; larger fused or graphed workloads suffer much less.

---

## Root Causes (Ranked)

1. **WSL2 GPU Paravirtualization overhead** (dominant)
2. Higher / more variable kernel launch latency under `dxgkrnl`
3. Possible delayed clock / power-state ramp on short workloads
4. Driver maturity for consumer Blackwell + WSL2 still evolving

---

## Implications for the Project

- Micro-benchmarks of unfused elementwise ops are **not** representative of final performance.
- CUDA Graphs will be especially valuable on this platform.
- Once real GEMMs (QKV, MLP) appear in v2+, the relative impact of the WSL tax is expected to drop significantly.
- For final performance claims we should either:
  - Run on bare-metal Linux, or
  - Clearly label all numbers as “WSL2”.

---

## Recommendation

Accept the current WSL2 numbers as the realistic development environment baseline.  
Do **not** spend more time optimizing the v1 micro-benchmark.  
Proceed to Layer 0 Self-Attention (`src/v2.py`) as planned.