"""
Quantization Simulator
======================
Compare quantization strategies on realistic weight distributions.
Demonstrates: symmetric vs asymmetric, per-tensor vs per-channel,
and calibration method impact on reconstruction error.

This is a diagnostic tool, not a deployment tool.
It builds intuition for why certain layers break under quantization.
"""

import torch
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass


@dataclass
class QuantResult:
    method: str
    mse: float
    max_error: float
    snr_db: float  # signal-to-noise ratio in dB


def symmetric_quantize(tensor: torch.Tensor, num_bits: int = 8) -> QuantResult:
    """Symmetric: maps [-abs_max, abs_max] to [-2^(b-1), 2^(b-1)-1]."""
    qmin, qmax = -(2**(num_bits-1)), 2**(num_bits-1) - 1
    abs_max = tensor.abs().max()
    scale = abs_max / qmax if abs_max > 0 else 1.0

    q = torch.clamp(torch.round(tensor / scale), qmin, qmax)
    dq = q * scale

    mse = ((tensor - dq) ** 2).mean().item()
    max_err = (tensor - dq).abs().max().item()
    signal_power = (tensor ** 2).mean().item()
    snr = 10 * np.log10(signal_power / mse) if mse > 0 else float('inf')

    return QuantResult(f"symmetric-int{num_bits}", mse, max_err, snr)


def asymmetric_quantize(tensor: torch.Tensor, num_bits: int = 8) -> QuantResult:
    """Asymmetric: maps [min, max] to [0, 2^b - 1]."""
    qmin, qmax = 0, 2**num_bits - 1
    t_min, t_max = tensor.min(), tensor.max()
    scale = (t_max - t_min) / (qmax - qmin) if t_max > t_min else 1.0
    zero_point = torch.round(-t_min / scale).clamp(qmin, qmax)

    q = torch.clamp(torch.round(tensor / scale) + zero_point, qmin, qmax)
    dq = (q - zero_point) * scale

    mse = ((tensor - dq) ** 2).mean().item()
    max_err = (tensor - dq).abs().max().item()
    signal_power = (tensor ** 2).mean().item()
    snr = 10 * np.log10(signal_power / mse) if mse > 0 else float('inf')

    return QuantResult(f"asymmetric-int{num_bits}", mse, max_err, snr)


def per_channel_symmetric(tensor: torch.Tensor, num_bits: int = 8, axis: int = 0) -> QuantResult:
    """Per-channel symmetric: independent scale per output channel."""
    qmin, qmax = -(2**(num_bits-1)), 2**(num_bits-1) - 1

    # Compute per-channel abs max
    abs_max = tensor.abs().amax(dim=1, keepdim=True)  # (out_channels, 1)
    scale = abs_max / qmax
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))

    q = torch.clamp(torch.round(tensor / scale), qmin, qmax)
    dq = q * scale

    mse = ((tensor - dq) ** 2).mean().item()
    max_err = (tensor - dq).abs().max().item()
    signal_power = (tensor ** 2).mean().item()
    snr = 10 * np.log10(signal_power / mse) if mse > 0 else float('inf')

    return QuantResult(f"per-channel-sym-int{num_bits}", mse, max_err, snr)


def generate_realistic_weights(out_features: int, in_features: int, pattern: str = "uniform") -> torch.Tensor:
    """
    Generate weight tensors that mimic real model weight distributions.

    Patterns:
    - "uniform": standard normal (most layers)
    - "outlier": a few channels have 10x larger weights (common in attention projections)
    - "skewed": all-positive after ReLU (activation tensors)
    - "bimodal": two clusters of weight magnitudes (sometimes seen in MLP layers)
    """
    torch.manual_seed(42)

    if pattern == "uniform":
        return torch.randn(out_features, in_features) * 0.02

    elif pattern == "outlier":
        w = torch.randn(out_features, in_features) * 0.02
        # 5% of channels have 10x outlier weights
        num_outlier = max(1, out_features // 20)
        w[:num_outlier] *= 10
        return w

    elif pattern == "skewed":
        return torch.relu(torch.randn(out_features, in_features) * 0.02)

    elif pattern == "bimodal":
        w = torch.randn(out_features, in_features) * 0.02
        w[out_features//2:] *= 0.01  # half the channels are near-zero
        return w


def run_comparison():
    """Compare all quantization strategies across weight patterns."""
    patterns = ["uniform", "outlier", "skewed", "bimodal"]
    methods = [
        ("Symmetric (per-tensor)", symmetric_quantize),
        ("Asymmetric (per-tensor)", asymmetric_quantize),
        ("Symmetric (per-channel)", per_channel_symmetric),
    ]

    print("="*80)
    print("  QUANTIZATION STRATEGY COMPARISON")
    print("  Which method works best for which weight distribution?")
    print("="*80)

    for pattern in patterns:
        w = generate_realistic_weights(256, 512, pattern)
        print(f"\n  Pattern: {pattern}")
        print(f"  Weight stats: mean={w.mean():.4f}, std={w.std():.4f}, "
              f"min={w.min():.4f}, max={w.max():.4f}")
        print(f"  {'Method':<30} {'MSE':>12} {'Max Error':>12} {'SNR (dB)':>10}")
        print(f"  {'─'*64}")

        results = []
        for name, fn in methods:
            r = fn(w)
            results.append((name, r))
            print(f"  {name:<30} {r.mse:>12.8f} {r.max_error:>12.6f} {r.snr_db:>10.1f}")

        # Find best method
        best = min(results, key=lambda x: x[1].mse)
        print(f"  → Best: {best[0]}")

    # Show INT8 vs INT4
    print(f"\n{'='*80}")
    print(f"  INT8 vs INT4: The Accuracy Cliff")
    print(f"{'='*80}")

    w = generate_realistic_weights(256, 512, "uniform")
    for bits in [8, 4]:
        r_sym = symmetric_quantize(w, bits)
        r_pc = per_channel_symmetric(w, bits)
        print(f"\n  INT{bits}:")
        print(f"    Per-tensor:  MSE={r_sym.mse:.8f}  SNR={r_sym.snr_db:.1f}dB")
        print(f"    Per-channel: MSE={r_pc.mse:.8f}  SNR={r_pc.snr_db:.1f}dB")

    print(f"\n  Key insight: INT4 per-tensor SNR drops dramatically.")
    print(f"  Per-channel partially recovers it, but the gap is real.")
    print(f"  This is why INT4 deployment requires careful per-layer analysis.")


if __name__ == "__main__":
    run_comparison()
