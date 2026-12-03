import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

# =====================================================================
# Execution Flags
# =====================================================================
DEBUG = True            # Applies to normal execution flow (ignored during benchmark)
BENCHMARK = True        # True -> Benchmark flow | False -> Normal execution flow
BENCHMARK_SWEEP = True  # True -> Also run seq_len & CUDA Graph isolation table

MODEL_PATH = Path(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
).expanduser()


# =====================================================================
# Core Pipeline Functions (Steps 1–6)
# =====================================================================
def load_model_artifacts(model_dir: Path, device: str = "cuda:0") -> dict:
    """Single direct load from safetensors -> VRAM (no second copy)."""
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    weights = load_file(model_dir / "model.safetensors", device=device)
    torch.cuda.synchronize(device)

    dtype = weights["model.embed_tokens.weight"].dtype
    return {
        "config": config,
        "tokenizer": tokenizer,
        "weights": weights,
        "device": device,
        "dtype": dtype,
    }


def encode_prompt(tokenizer: Tokenizer, prompt: str, device: str = "cuda:0", debug: bool = False):
    """Pipeline Step 2: CPU BPE Tokenization + CPU->GPU ID Transfer."""
    encoded = tokenizer.encode(prompt)
    token_ids = torch.tensor(encoded.ids, dtype=torch.long, device=device)

    if debug:
        print("\n=== Pipeline Step 2: Tokenization ===")
        print(f"Tokens   : {encoded.tokens}")
        print(f"Token IDs: {encoded.ids} -> shape {list(token_ids.shape)} on {token_ids.device}")

    return encoded, token_ids


def embedding_lookup(token_ids: torch.Tensor, embed_w: torch.Tensor, debug: bool = False) -> torch.Tensor:
    """Pipeline Step 3 (Step 0): Gather token embedding rows -> [seq_len, hidden_size]."""
    x = embed_w[token_ids]

    if debug:
        print("\n=== Pipeline Step 3 (Step 0): Embedding Lookup ===")
        print(f"x shape : {list(x.shape)} | dtype: {x.dtype} | device: {x.device}")
        for i in range(min(4, x.shape[0])):
            print(f"  x[{i}][:5] (ID {token_ids[i].item()}): {x[i][:5].tolist()}")

    return x


def rms_norm(x: torch.Tensor, norm_w: torch.Tensor, eps: float, debug: bool = False) -> torch.Tensor:
    """Pipeline Steps 4–6 (Step 1): Manual RMSNorm with FP32 accumulation -> weight dtype."""
    out_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    mean_sq = (x_fp32 * x_fp32).mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(mean_sq + eps)
    x_normed = ((x_fp32 * inv_rms) * norm_w.to(torch.float32)).to(out_dtype)

    if debug:
        print("\n=== Pipeline Steps 4–6 (Step 1): RMSNorm ===")
        print(f"inv_rms : {[round(v, 4) for v in inv_rms.squeeze().tolist()]}")
        print(f"x_normed: shape {list(x_normed.shape)} | dtype: {x_normed.dtype}")
        print(f"x_normed[0][:5]: {[round(v, 4) for v in x_normed[0][:5].tolist()]}")

        ref_normed = F.rms_norm(x, normalized_shape=(x.shape[-1],), weight=norm_w, eps=eps)
        max_diff = (x_normed - ref_normed).abs().max().item()
        print(f"Max diff vs PyTorch F.rms_norm: {max_diff}")

    return x_normed


# =====================================================================
# GPU Forward Pass (Pure Device Compute: Steps 3 -> 6+)
# =====================================================================
def forward_gpu(artifacts: dict, token_ids: torch.Tensor, debug: bool = False):
    config = artifacts["config"]
    weights = artifacts["weights"]

    eps = config["rms_norm_eps"]
    embed_w = weights["model.embed_tokens.weight"]
    layer0_norm_w = weights["model.layers.0.input_layernorm.weight"]

    # Step 3 (Step 0): Embedding Lookup
    x = embedding_lookup(token_ids, embed_w, debug=debug)

    # Steps 4–6 (Step 1): Layer 0 Input RMSNorm
    x_normed = rms_norm(x, layer0_norm_w, eps, debug=debug)

    return x, x_normed


def forward_gpu_fused(artifacts: dict, token_ids: torch.Tensor):
    """Fused F.rms_norm variant (2 ops total instead of 7)."""
    eps = artifacts["config"]["rms_norm_eps"]
    embed_w = artifacts["weights"]["model.embed_tokens.weight"]
    layer0_norm_w = artifacts["weights"]["model.layers.0.input_layernorm.weight"]

    x = embed_w[token_ids]
    x_normed = F.rms_norm(x, normalized_shape=(x.shape[-1],), weight=layer0_norm_w, eps=eps)
    return x, x_normed


# =====================================================================
# Normal Execution Flow (BENCHMARK = False)
# =====================================================================
def run_normal(artifacts: dict, prompt: str, debug: bool = False):
    _, token_ids = encode_prompt(artifacts["tokenizer"], prompt, device=artifacts["device"], debug=debug)
    return forward_gpu(artifacts, token_ids, debug=debug)


# =====================================================================
# Benchmark Helpers
# =====================================================================
def _bench_cuda_events_us(fn, *args, device: str = "cuda:0", iters: int = 1000, warmup: int = 50) -> float:
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize(device)

    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    start_evt.record()
    for _ in range(iters):
        fn(*args)
    end_evt.record()
    torch.cuda.synchronize(device)
    return (start_evt.elapsed_time(end_evt) * 1e3) / iters


def _capture_forward_graph(artifacts: dict, token_ids: torch.Tensor, fused: bool = False) -> torch.cuda.CUDAGraph:
    device = artifacts["device"]
    fn = forward_gpu_fused if fused else forward_gpu

    graph = torch.cuda.CUDAGraph()
    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(capture_stream):
        for _ in range(3):
            _ = fn(artifacts, token_ids)
    torch.cuda.current_stream(device).wait_stream(capture_stream)

    with torch.cuda.graph(graph, stream=capture_stream):
        _ = fn(artifacts, token_ids)
    torch.cuda.synchronize(device)
    return graph


# =====================================================================
# Benchmark Flow (Measures CPU Tokenize/H2D vs Pure GPU Forward)
# =====================================================================
def run_benchmark(artifacts: dict, prompt: str, load_ms: float, iters: int = 1000):
    device = artifacts["device"]
    tokenizer = artifacts["tokenizer"]
    gpu_name = torch.cuda.get_device_name(device)
    dtype_str = str(artifacts["dtype"]).replace("torch.", "")

    # --- A. Measure Step 2: CPU Tokenization + H2D Transfer ---
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    _, token_ids = encode_prompt(tokenizer, prompt, device=device, debug=False)
    torch.cuda.synchronize(device)
    tok_cold_us = (time.perf_counter() - t0) * 1e6

    for _ in range(50):
        _, token_ids = encode_prompt(tokenizer, prompt, device=device, debug=False)
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        _, token_ids = encode_prompt(tokenizer, prompt, device=device, debug=False)
    torch.cuda.synchronize(device)
    tok_steady_us = ((time.perf_counter() - t0) * 1e6) / iters

    # --- B. Measure Steps 3–6: Pure GPU Forward Pass ---
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    out = forward_gpu(artifacts, token_ids, debug=False)
    torch.cuda.synchronize(device)
    gpu_cold_us = (time.perf_counter() - t0) * 1e6

    gpu_steady_us = _bench_cuda_events_us(
        forward_gpu, artifacts, token_ids, False, device=device, iters=iters
    )

    # --- C. Formatted Baseline Benchmark Report ---
    vram_mb = torch.cuda.memory_allocated(device) / 1e6
    seq_len = token_ids.shape[0]

    print("\n" + "=" * 72)
    print(f" BENCHMARK REPORT | {gpu_name} | dtype: {dtype_str} | seq_len: {seq_len}")
    print("=" * 72)
    print(f" {'Pipeline Stage':<36} {'Cold':>14} {'Steady (' + str(iters) + 'x)':>16}")
    print("-" * 72)
    print(f" {'Step 1: Load Weights -> VRAM':<36} {load_ms:>11.2f} ms {'—':>16}")
    print(f" {'Step 2: CPU Tokenize + H2D Transfer':<36} {tok_cold_us:>11.1f} µs {tok_steady_us:>13.2f} µs")
    print(f" {'Steps 3–6: GPU Forward (Lookup+Norm)':<36} {gpu_cold_us:>11.1f} µs {gpu_steady_us:>13.2f} µs")
    print("-" * 72)
    print(f" {'Total End-to-End (Step 2 + Steps 3–6)':<36} {tok_cold_us + gpu_cold_us:>11.1f} µs {tok_steady_us + gpu_steady_us:>13.2f} µs")
    print("=" * 72)
    print(f" VRAM Allocated: {vram_mb:.2f} MB\n")

    # --- D. Launch Overhead vs. Silicon Sweep (Eager vs. Fused vs. CUDA Graph) ---
    if BENCHMARK_SWEEP:
        base_prompt = "what is the capital of california"
        repeats = [1, 4, 16, 64, 256]

        print("=" * 84)
        print(f" LAUNCH OVERHEAD vs. SILICON SWEEP | {gpu_name} | PyTorch {torch.__version__}")
        print("=" * 84)
        print(
            f" {'Repeat':<8} {'SeqLen':<8} {'Eager Manual':>15} {'Fused Eager':>15} "
            f"{'Graph Manual':>15} {'Graph Fused':>15}"
        )
        print("-" * 84)

        for rep in repeats:
            rep_prompt = " ".join([base_prompt] * rep)
            _, rep_ids = encode_prompt(tokenizer, rep_prompt, device=device, debug=False)

            t_eager_manual = _bench_cuda_events_us(
                forward_gpu, artifacts, rep_ids, False, device=device, iters=iters
            )
            t_eager_fused = _bench_cuda_events_us(
                forward_gpu_fused, artifacts, rep_ids, device=device, iters=iters
            )
            g_manual = _capture_forward_graph(artifacts, rep_ids, fused=False)
            t_graph_manual = _bench_cuda_events_us(g_manual.replay, device=device, iters=iters)
            g_fused = _capture_forward_graph(artifacts, rep_ids, fused=True)
            t_graph_fused = _bench_cuda_events_us(g_fused.replay, device=device, iters=iters)

            print(
                f" {rep:<8} {rep_ids.shape[0]:<8} {t_eager_manual:>12.2f} µs {t_eager_fused:>12.2f} µs "
                f"{t_graph_manual:>12.2f} µs {t_graph_fused:>12.2f} µs"
            )
        print("=" * 84 + "\n")
    return out


# =====================================================================
# Entry Point
# =====================================================================
def main(prompt: str):
    device = "cuda:0"

    t0 = time.perf_counter()
    artifacts = load_model_artifacts(MODEL_PATH, device=device)
    load_ms = (time.perf_counter() - t0) * 1e3

    if BENCHMARK:
        return run_benchmark(artifacts, prompt, load_ms=load_ms, iters=1000)
    else:
        return run_normal(artifacts, prompt, debug=DEBUG)


if __name__ == "__main__":
    main(
        "what is the capital of california what is the capital of california "
        "what is the capital of california what is the capital of california"
    )