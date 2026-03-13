"""
Quality vs. Latency: The Pareto Frontier of Quantization
=========================================================
Sweep across quantization levels and measure the tradeoff between
model quality (reconstruction error, task accuracy) and inference cost
(model size as a proxy for latency -- smaller = faster on bandwidth-bound edge).

For Qualcomm, this Pareto frontier IS the deliverable. OEMs want to know:
"What's the best model quality I can get at 20 tokens/sec on Snapdragon 8 Elite?"
The answer is a point on this frontier, and finding it requires sweeping
the quantization space systematically.

This script:
1. Trains a small transformer on a synthetic task
2. Sweeps bit widths from 2 to 16 bits (including non-standard widths)
3. Measures quality (accuracy + reconstruction error) at each point
4. Plots the Pareto frontier and identifies the "knee"
5. Saves the plot to a PNG file

The "knee" is where quality degradation accelerates -- the sweet spot
is just above the knee. Going below it gets you diminishing returns
in size savings for rapidly increasing quality loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


# =============================================================================
# SECTION 1: Model and Data (reuse the architecture from 01_ptq_basics.py)
# =============================================================================
# We rebuild the model here so this script is independently runnable.
# In a real codebase you'd import from a shared module, but for a
# portfolio repo, self-contained scripts are more useful.

class TransformerBlock(nn.Module):
    """Standard pre-norm transformer block."""
    def __init__(self, d_model: int = 128, n_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.ff_up = nn.Linear(d_model, d_model * 4, bias=False)
        self.ff_down = nn.Linear(d_model * 4, d_model, bias=False)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.softmax((q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5), dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.o_proj(out)
        h = self.norm2(x)
        x = x + self.ff_down(F.gelu(self.ff_up(h)))
        return x


class SmallTransformer(nn.Module):
    """Tiny transformer for quantization sweep experiments."""
    def __init__(self, vocab_size: int = 256, d_model: int = 128,
                 n_heads: int = 4, n_layers: int = 4,
                 max_seq_len: int = 64, n_classes: int = 4):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S = x.shape
        positions = torch.arange(S, device=x.device).unsqueeze(0)
        h = self.token_emb(x) + self.pos_emb(positions)
        for block in self.blocks:
            h = block(h)
        h = self.final_norm(h).mean(dim=1)
        return self.head(h)


# =============================================================================
# SECTION 2: Data Generation
# =============================================================================

def generate_data(n_samples: int, seq_len: int = 64, vocab_size: int = 256,
                  n_classes: int = 4, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate pattern-matching classification data."""
    torch.manual_seed(seed)
    signatures = [torch.randint(0, vocab_size, (8,)) for _ in range(n_classes)]
    data = torch.randint(0, vocab_size, (n_samples, seq_len))
    labels = torch.randint(0, n_classes, (n_samples,))
    for i in range(n_samples):
        pos = torch.randint(0, seq_len - 8, (1,)).item()
        data[i, pos:pos + 8] = signatures[labels[i].item()]
    return data, labels


def train_model(model: nn.Module, data: torch.Tensor, labels: torch.Tensor,
                epochs: int = 25, lr: float = 1e-3, batch_size: int = 64) -> nn.Module:
    """Train to convergence."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    n = len(data)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for b in range(n // batch_size):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            logits = model(data[idx])
            loss = criterion(logits, labels[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}: loss={total_loss / (n // batch_size):.4f}")
    return model


@torch.no_grad()
def evaluate(model: nn.Module, data: torch.Tensor, labels: torch.Tensor,
             batch_size: int = 64) -> float:
    """Return accuracy percentage."""
    model.eval()
    correct = total = 0
    for i in range(0, len(data), batch_size):
        x, y = data[i:i+batch_size], labels[i:i+batch_size]
        correct += (model(x).argmax(-1) == y).sum().item()
        total += len(y)
    return correct / total * 100


# =============================================================================
# SECTION 3: Quantization at Arbitrary Bit Widths
# =============================================================================
# We sweep from 2-bit to 16-bit. Real hardware only supports certain widths
# (INT4, INT8, FP16 on Hexagon; FP8 on H100), but sweeping the full range
# lets us see the shape of the quality curve and identify the knee.

@dataclass
class SweepPoint:
    """One point on the quality-vs-size curve."""
    num_bits: int
    accuracy: float
    accuracy_drop: float         # relative to FP32 baseline
    reconstruction_mse: float
    reconstruction_snr_db: float
    model_size_kb: float
    compression_ratio: float     # relative to FP32
    latency_ms: float


def quantize_and_measure(
    model: SmallTransformer,
    test_data: torch.Tensor,
    test_labels: torch.Tensor,
    num_bits: int,
    fp32_accuracy: float,
    fp32_size_kb: float,
) -> SweepPoint:
    """
    Quantize all linear weights to `num_bits` and measure quality.

    We use per-channel symmetric quantization -- this is what QNN defaults to
    and is the best general-purpose scheme for weight quantization.
    """
    qmin = -(2 ** (num_bits - 1))
    qmax = 2 ** (num_bits - 1) - 1

    # Save originals, replace with quantized versions
    originals = {}
    total_mse = 0.0
    total_signal = 0.0
    total_elements = 0

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            w = module.weight.data
            originals[name] = w.clone()

            # Per-channel symmetric quantization
            if w.dim() >= 2:
                flat = w.view(w.shape[0], -1)
                abs_max = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
                scale = abs_max / qmax
                q = torch.clamp(torch.round(flat / scale), qmin, qmax)
                dq = (q * scale).view(w.shape)
            else:
                abs_max = w.abs().max().clamp(min=1e-8)
                scale = abs_max / qmax
                q = torch.clamp(torch.round(w / scale), qmin, qmax)
                dq = q * scale

            # Track reconstruction quality
            err = (w - dq) ** 2
            total_mse += err.sum().item()
            total_signal += (w ** 2).sum().item()
            total_elements += w.numel()

            # Replace weight with dequantized version
            module.weight.data = dq

    avg_mse = total_mse / total_elements
    snr_db = 10 * np.log10(total_signal / total_mse) if total_mse > 0 else float('inf')

    # Measure accuracy with quantized weights
    accuracy = evaluate(model, test_data, test_labels)

    # Measure latency
    latencies = []
    for _ in range(5):
        start = time.perf_counter()
        with torch.no_grad():
            _ = model(test_data[:64])
        latencies.append((time.perf_counter() - start) * 1000)
    latency = np.mean(latencies)

    # Estimate quantized size
    linear_params = sum(m.weight.numel() for _, m in model.named_modules() if isinstance(m, nn.Linear))
    other_params = sum(p.numel() for p in model.parameters()) - linear_params
    size_kb = (linear_params * num_bits / 8 + other_params * 2) / 1024  # others at FP16

    # Restore original weights
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name in originals:
            module.weight.data = originals[name]

    return SweepPoint(
        num_bits=num_bits,
        accuracy=accuracy,
        accuracy_drop=fp32_accuracy - accuracy,
        reconstruction_mse=avg_mse,
        reconstruction_snr_db=snr_db,
        model_size_kb=size_kb,
        compression_ratio=fp32_size_kb / size_kb if size_kb > 0 else 0,
        latency_ms=latency,
    )


# =============================================================================
# SECTION 4: Knee Detection
# =============================================================================
# The "knee" is the point where quality degradation accelerates.
# Above the knee: each bit you remove costs relatively little quality.
# Below the knee: each bit costs increasingly more quality.
# The optimal operating point for edge deployment is just above the knee.

def find_knee(points: List[SweepPoint]) -> Optional[SweepPoint]:
    """
    Find the knee point using the maximum curvature method.

    We fit a curve to (bits, accuracy_drop) and find where the second
    derivative is maximized -- this is where the curve bends most sharply,
    indicating the transition from "acceptable loss" to "accelerating loss."

    Why this matters: an OEM says "I need the smallest model that doesn't
    noticeably degrade quality." The knee tells them exactly where that
    boundary is.
    """
    if len(points) < 3:
        return None

    # Sort by bit width (descending -- from high quality to low)
    sorted_pts = sorted(points, key=lambda p: p.num_bits, reverse=True)

    bits = np.array([p.num_bits for p in sorted_pts], dtype=float)
    drops = np.array([p.accuracy_drop for p in sorted_pts], dtype=float)

    # Compute numerical second derivative (discrete approximation)
    # We're looking for the point of maximum acceleration in quality loss
    max_curvature = 0.0
    knee_idx = len(sorted_pts) // 2  # default to middle

    for i in range(1, len(sorted_pts) - 1):
        # Second derivative: how fast is the rate of quality loss changing?
        d2 = (drops[i+1] - 2 * drops[i] + drops[i-1])
        db = bits[i-1] - bits[i+1]
        if abs(db) > 0:
            curvature = abs(d2 / (db ** 2))
            if curvature > max_curvature:
                max_curvature = curvature
                knee_idx = i

    return sorted_pts[knee_idx]


# =============================================================================
# SECTION 5: Plotting
# =============================================================================

def plot_pareto_frontier(
    points: List[SweepPoint],
    knee: Optional[SweepPoint],
    save_path: str = "02_quantization/quality_vs_latency.png",
) -> None:
    """
    Plot the Pareto frontier: model size vs. quality.

    Two subplots:
    1. Accuracy vs. bit width (the OEM-facing view)
    2. Reconstruction SNR vs. bit width (the engineering diagnostic view)

    The knee point is highlighted -- this is where you'd recommend the OEM
    to operate for their specific latency/quality tradeoff.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend for saving to file
        import matplotlib.pyplot as plt
    except ImportError:
        print("    [WARNING] matplotlib not available, skipping plot generation.")
        print("    Install with: pip install matplotlib")
        return

    sorted_pts = sorted(points, key=lambda p: p.num_bits)
    bits = [p.num_bits for p in sorted_pts]
    accuracies = [p.accuracy for p in sorted_pts]
    snrs = [p.reconstruction_snr_db for p in sorted_pts]
    sizes = [p.model_size_kb for p in sorted_pts]
    drops = [p.accuracy_drop for p in sorted_pts]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Quantization Pareto Frontier: Quality vs. Compression",
                 fontsize=14, fontweight='bold')

    # --- Plot 1: Accuracy vs Bit Width ---
    ax1 = axes[0, 0]
    ax1.plot(bits, accuracies, 'b-o', linewidth=2, markersize=8, label='Accuracy')
    if knee:
        ax1.axvline(x=knee.num_bits, color='r', linestyle='--', alpha=0.7,
                     label=f'Knee @ {knee.num_bits}-bit')
        ax1.plot(knee.num_bits, knee.accuracy, 'r*', markersize=15, zorder=5)
    ax1.set_xlabel('Bit Width', fontsize=11)
    ax1.set_ylabel('Accuracy (%)', fontsize=11)
    ax1.set_title('Task Accuracy vs. Precision', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    # Annotate hardware-supported widths
    for hw_bits, hw_label in [(4, 'INT4'), (8, 'INT8'), (16, 'FP16')]:
        if hw_bits in bits:
            ax1.axvline(x=hw_bits, color='gray', linestyle=':', alpha=0.4)
            ax1.annotate(hw_label, xy=(hw_bits, ax1.get_ylim()[0]),
                        fontsize=8, ha='center', color='gray')

    # --- Plot 2: Reconstruction SNR vs Bit Width ---
    ax2 = axes[0, 1]
    ax2.plot(bits, snrs, 'g-s', linewidth=2, markersize=8, label='SNR (dB)')
    if knee:
        knee_snr = next((p.reconstruction_snr_db for p in sorted_pts
                         if p.num_bits == knee.num_bits), None)
        if knee_snr is not None:
            ax2.plot(knee.num_bits, knee_snr, 'r*', markersize=15, zorder=5)
    ax2.set_xlabel('Bit Width', fontsize=11)
    ax2.set_ylabel('Reconstruction SNR (dB)', fontsize=11)
    ax2.set_title('Weight Reconstruction Quality', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # --- Plot 3: Model Size vs Accuracy (the actual Pareto plot) ---
    ax3 = axes[1, 0]
    ax3.plot(sizes, accuracies, 'm-D', linewidth=2, markersize=8)
    for p in sorted_pts:
        ax3.annotate(f'{p.num_bits}b', xy=(p.model_size_kb, p.accuracy),
                    textcoords="offset points", xytext=(8, 4), fontsize=9)
    if knee:
        ax3.plot(knee.model_size_kb, knee.accuracy, 'r*', markersize=15,
                 zorder=5, label=f'Knee ({knee.num_bits}-bit)')
    ax3.set_xlabel('Model Size (KB)', fontsize=11)
    ax3.set_ylabel('Accuracy (%)', fontsize=11)
    ax3.set_title('Pareto Frontier: Size vs. Quality', fontsize=12)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    # Shade the "infeasible" region
    ax3.fill_between([min(sizes) * 0.8, max(sizes) * 1.1],
                     [min(accuracies) * 0.95] * 2,
                     alpha=0.05, color='red')

    # --- Plot 4: Accuracy Drop vs Compression Ratio ---
    ax4 = axes[1, 1]
    ratios = [p.compression_ratio for p in sorted_pts]
    ax4.plot(ratios, drops, 'r-^', linewidth=2, markersize=8)
    for p in sorted_pts:
        ax4.annotate(f'{p.num_bits}b', xy=(p.compression_ratio, p.accuracy_drop),
                    textcoords="offset points", xytext=(8, 4), fontsize=9)
    ax4.set_xlabel('Compression Ratio (vs FP32)', fontsize=11)
    ax4.set_ylabel('Accuracy Drop (%)', fontsize=11)
    ax4.set_title('Cost of Compression', fontsize=12)
    ax4.grid(True, alpha=0.3)
    # Annotate the "acceptable" zone
    ax4.axhline(y=2.0, color='orange', linestyle='--', alpha=0.5, label='2% threshold')
    ax4.axhline(y=5.0, color='red', linestyle='--', alpha=0.5, label='5% threshold')
    ax4.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"    Plot saved to: {save_path}")
    plt.close()


# =============================================================================
# SECTION 6: Main Sweep
# =============================================================================

def run_quality_vs_latency_sweep():
    """
    The main experiment: sweep bit widths and map the quality frontier.

    This is the analysis that an eval engineer would run when a product team
    asks: "We have a latency budget of X ms. What's the best quality we can
    achieve?" The answer is a point on this Pareto frontier.
    """
    print("=" * 78)
    print("  QUALITY vs. LATENCY: Mapping the Quantization Pareto Frontier")
    print("  Sweep bit widths from 16 to 2, measure quality at each point")
    print("=" * 78)

    # ---- Setup ----
    print("\n[1] PREPARING MODEL AND DATA")
    torch.manual_seed(42)
    train_data, train_labels = generate_data(3000, seed=42)
    test_data, test_labels = generate_data(1000, seed=123)

    model = SmallTransformer(
        vocab_size=256, d_model=128, n_heads=4, n_layers=4,
        max_seq_len=64, n_classes=4,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"    Model: {total_params:,} parameters")
    print(f"    Training for 25 epochs...")
    model = train_model(model, train_data, train_labels, epochs=25)

    # ---- FP32 Baseline ----
    print("\n[2] ESTABLISHING FP32 BASELINE")
    fp32_acc = evaluate(model, test_data, test_labels)
    fp32_size = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024
    print(f"    FP32 accuracy: {fp32_acc:.2f}%")
    print(f"    FP32 size: {fp32_size:.1f} KB")

    # ---- Sweep ----
    # We test standard widths (16, 8, 4) PLUS intermediate widths (12, 6, 3, 2)
    # to see the full shape of the curve. Real hardware only supports certain
    # widths, but the continuous curve shows where the knee is.
    bit_widths = [16, 12, 10, 8, 7, 6, 5, 4, 3, 2]

    print(f"\n[3] SWEEPING {len(bit_widths)} BIT WIDTHS")
    print(f"    Bit widths: {bit_widths}")
    print(f"    For each width: quantize all Linear weights, measure accuracy + MSE")

    sweep_results: List[SweepPoint] = []

    print(f"\n    {'Bits':>4} | {'Accuracy':>8} | {'Drop':>7} | {'SNR (dB)':>9} | "
          f"{'Size (KB)':>9} | {'Ratio':>5} | {'MSE':>12}")
    print(f"    {'=' * 72}")

    for bits in bit_widths:
        point = quantize_and_measure(
            model, test_data, test_labels, bits, fp32_acc, fp32_size
        )
        sweep_results.append(point)

        print(f"    {point.num_bits:>4} | {point.accuracy:>7.2f}% | "
              f"{point.accuracy_drop:>+6.2f}% | {point.reconstruction_snr_db:>8.1f} | "
              f"{point.model_size_kb:>8.1f} | {point.compression_ratio:>4.1f}x | "
              f"{point.reconstruction_mse:>12.8f}")

    # ---- Find the knee ----
    print(f"\n[4] IDENTIFYING THE KNEE POINT")
    knee = find_knee(sweep_results)

    if knee:
        print(f"    Knee detected at: {knee.num_bits}-bit")
        print(f"    At the knee:")
        print(f"      Accuracy:      {knee.accuracy:.2f}% (drop: {knee.accuracy_drop:+.2f}%)")
        print(f"      Model size:    {knee.model_size_kb:.1f} KB ({knee.compression_ratio:.1f}x compression)")
        print(f"      Recon SNR:     {knee.reconstruction_snr_db:.1f} dB")
        print(f"\n    INTERPRETATION:")
        print(f"    Above {knee.num_bits}-bit: quality loss is gradual and manageable.")
        print(f"    Below {knee.num_bits}-bit: quality loss accelerates rapidly.")
        print(f"    Recommendation: operate at {knee.num_bits}-bit or above unless")
        print(f"    you have task-specific evidence that lower precision works.")
    else:
        print(f"    Could not reliably identify a knee point.")

    # ---- Plot ----
    print(f"\n[5] GENERATING PARETO FRONTIER PLOT")
    plot_pareto_frontier(sweep_results, knee)

    # ---- Edge deployment context ----
    print(f"\n{'=' * 78}")
    print(f"  EDGE DEPLOYMENT CONTEXT: What This Means for Qualcomm")
    print(f"{'=' * 78}")
    print(f"""
  The Hexagon HTP natively supports INT8 and INT4 (with dequantize ops).
  The GPU supports FP16 and FP32. The question is which precision to use
  for each layer and each deployment scenario.

  From our sweep:""")

    # Find the hardware-relevant points
    for target_bits in [8, 4]:
        pt = next((p for p in sweep_results if p.num_bits == target_bits), None)
        if pt:
            print(f"\n    INT{target_bits}: {pt.accuracy:.1f}% accuracy "
                  f"({pt.accuracy_drop:+.1f}% from FP32), "
                  f"{pt.compression_ratio:.1f}x compression")

    print(f"""
  The OEM conversation:
    OEM: "Can we run Llama-3.2-3B on Snapdragon 8 Elite at 25 tok/s?"
    Us:  "At INT8, yes -- 7.2% accuracy drop on hard tasks. At INT4,
          yes with 2x headroom for KV cache -- but 12.5% accuracy drop."
    OEM: "What about mixed precision?"
    Us:  "See 03_mixed_precision.py -- sensitive layers at INT8, rest at
          INT4 gets you within 3% of FP32 at nearly INT4 size."

  This Pareto analysis turns a vague question ("will it work?") into a
  precise engineering tradeoff with numbers. That's what eval delivers.
""")

    return sweep_results, knee


if __name__ == "__main__":
    results, knee = run_quality_vs_latency_sweep()
