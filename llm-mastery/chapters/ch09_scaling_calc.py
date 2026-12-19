"""Chapter 9 - Scaling laws, compute and memory calculators.

What it teaches
  * Training compute:     C = 6 * N * D   FLOPs  (N = params, D = tokens)
  * Chinchilla optimum:   D ~= 20 * N   ->  C = 120 * N^2  ->  N = sqrt(C / 120)
  * GPU-hours and dollars from FLOPs, peak throughput and MFU
  * Training memory: ~16 bytes per parameter with mixed-precision Adam,
    and how ZeRO / FSDP stages divide it across GPUs
  * Tokens per parameter of real models (the "over-training" trend)

Run:  python3 -m chapters.ch09_scaling_calc
"""
from __future__ import annotations

import math

# ---------- 1. compute ----------------------------------------------------

def train_flops(n_params: float, n_tokens: float) -> float:
    """~6 FLOPs per parameter per token: 2 for the forward pass, 4 for backward."""
    return 6.0 * n_params * n_tokens


def chinchilla_optimal(compute_flops: float, tokens_per_param: float = 20.0) -> tuple[float, float]:
    """Compute-optimal (N, D) for a FLOP budget when D = k * N.
    C = 6 * N * (k * N)  ->  N = sqrt(C / (6k))"""
    n = math.sqrt(compute_flops / (6.0 * tokens_per_param))
    return n, tokens_per_param * n


def chinchilla_loss(n_params: float, n_tokens: float) -> float:
    """Hoffmann et al. (2022) parametric fit L(N, D) = E + A/N^a + B/D^b.
    Treat the absolute value as illustrative (a 2024 replication questioned the fit)."""
    E, A, B, a, b = 1.69, 406.4, 410.7, 0.34, 0.28
    return E + A / n_params ** a + B / n_tokens ** b


def gpu_hours(flops: float, peak_tflops: float = 989.0, mfu: float = 0.40) -> float:
    """peak_tflops: H100 SXM dense BF16 ~989 TFLOP/s. MFU = share of peak you really get (30-45%)."""
    return flops / (peak_tflops * 1e12 * mfu) / 3600.0


# ---------- 2. memory -----------------------------------------------------

def training_memory_gb(n_params: float, n_gpus: int = 1, zero_stage: int = 0) -> float:
    """Per-GPU memory for weights + grads + Adam states (activations NOT included).

    Mixed-precision Adam, per parameter:
        2 B  bf16 weights
        2 B  bf16 gradients
        12 B fp32 master weights + momentum + variance
       ---- 16 B
    ZeRO-1 shards the 12 B optimizer part, ZeRO-2 also the grads,
    ZeRO-3 / FSDP also the weights, across the data-parallel GPUs.
    """
    w, g, opt = 2.0, 2.0, 12.0
    if zero_stage >= 1:
        opt /= n_gpus
    if zero_stage >= 2:
        g /= n_gpus
    if zero_stage >= 3:
        w /= n_gpus
    return n_params * (w + g + opt) / 1e9


def inference_memory_gb(n_params: float, bits: int = 16) -> float:
    """Weights only. KV cache comes on top (chapter 5)."""
    return n_params * bits / 8 / 1e9


# ---------- 3. real models -----------------------------------------------

REAL = [  # name, total params, active params, training tokens (sources in the notes)
    ("Chinchilla 70B (2022)", 70e9, 70e9, 1.4e12),
    ("Llama 3 405B", 405e9, 405e9, 15.6e12),
    ("DeepSeek-V3 (MoE)", 671e9, 37e9, 14.8e12),
    ("Qwen3-235B-A22B (MoE)", 235e9, 22e9, 36e12),
    ("Llama 4 Scout (MoE)", 109e9, 17e9, 40e12),
]


def fmt(x: float) -> str:
    for unit, v in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
        if x >= v:
            return f"{x / v:.1f}{unit}"
    return f"{x:.0f}"


def main():
    print("== 1. Sanity check: C = 6ND against a published number ==")
    c = train_flops(405e9, 15.6e12)
    print(f"Llama 3 405B: 6 x 405e9 x 15.6e12 = {c:.2e} FLOPs (paper reports 3.8e25)")
    c_ds = train_flops(37e9, 14.8e12)
    print(f"DeepSeek-V3 uses ACTIVE params: 6 x 37e9 x 14.8e12 = {c_ds:.2e}  "
          f"(~{c / c_ds:.0f}x less than Llama 3 405B)")

    print("\n== 2. I have a FLOP budget. How big should the model be? ==")
    for budget in (1e21, 1e23, 3.8e25):
        n, d = chinchilla_optimal(budget)
        print(f"C={budget:.0e}: N~{fmt(n)} params, D~{fmt(d)} tokens, "
              f"predicted loss {chinchilla_loss(n, d):.2f}, H100-hours ~{gpu_hours(budget):,.0f}")

    print("\n== 3. Same budget, over-trained small model (cheaper to serve) ==")
    budget = 1e23
    for k in (20, 100, 1000):
        n, d = chinchilla_optimal(budget, tokens_per_param=k)
        print(f"{k:>5} tok/param -> N={fmt(n):>6}  D={fmt(d):>6}  loss {chinchilla_loss(n, d):.3f}")
    print("  Loss rises only a little, but the model is 2-7x smaller at inference time.")

    print("\n== 4. Tokens per parameter of real models ==")
    for name, tot, act, tok in REAL:
        print(f"{name:<24} {tok / tot:>7.0f} per total   {tok / act:>7.0f} per active")

    print("\n== 5. Training memory (weights+grads+Adam, no activations) ==")
    for n in (1e9, 8e9, 70e9):
        line = f"{fmt(n):>4} params: 1 GPU {training_memory_gb(n):7.0f} GB"
        for z in (1, 2, 3):
            line += f" | ZeRO-{z} on 8 GPUs {training_memory_gb(n, 8, z):6.0f} GB/GPU"
        print(line)
    print(f"Inference weights of an 8B model: bf16 {inference_memory_gb(8e9):.0f} GB, "
          f"int4 {inference_memory_gb(8e9, 4):.0f} GB")

    print("\n== 6. Cost of a small from-scratch run ==")
    n, d = 1.5e9, 30e9
    h = gpu_hours(train_flops(n, d))
    print(f"1.5B params on 30B tokens: {train_flops(n, d):.1e} FLOPs, ~{h:,.0f} H100-hours, "
          f"~${h * 2.5:,.0f} at $2.5/GPU-hour")


if __name__ == "__main__":
    main()
