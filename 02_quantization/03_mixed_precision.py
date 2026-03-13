"""
Mixed-Precision Quantization: Layer-wise Sensitivity Analysis
==============================================================
Not all layers are created equal. Some layers tolerate INT4 with minimal
quality loss; others collapse even at INT8. This script implements:

1. Per-layer sensitivity analysis: quantize ONE layer at a time, measure
   the quality impact. This produces a sensitivity map.
2. Sensitivity-aware mixed-precision assignment: sensitive layers get INT8,
   tolerant layers get INT4.
3. Comparison: uniform INT4 vs. uniform INT8 vs. mixed precision.

This is a key optimization for QNN/QAIRT -- the Qualcomm tools support
mixed precision, and this analysis is how you decide WHICH layers to
keep at higher precision. The sensitivity map is the input to the
compiler's precision assignment.

Key insight from Memo 2: Failure Mode 2 ("selective collapse") happens
because specific capabilities are encoded in a small number of layers.
Sensitivity analysis identifies those layers BEFORE deployment.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


# =============================================================================
# SECTION 1: Model Architecture (self-contained, independently runnable)
# =============================================================================

class TransformerBlock(nn.Module):
    """Pre-norm transformer block with named sub-layers for sensitivity tracking."""
    def __init__(self, d_model: int = 128, n_heads: int = 4, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # We name these explicitly so the sensitivity analysis can
        # distinguish attention projections from FFN layers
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
    """Small transformer for mixed-precision experiments."""
    def __init__(self, vocab_size: int = 256, d_model: int = 128,
                 n_heads: int = 4, n_layers: int = 6,
                 max_seq_len: int = 64, n_classes: int = 4):
        super().__init__()
        self.n_layers = n_layers
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, layer_idx=i)
            for i in range(n_layers)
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
# SECTION 2: Data and Training
# =============================================================================

def generate_data(n_samples: int, seq_len: int = 64, vocab_size: int = 256,
                  n_classes: int = 4, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate pattern-matching data with class-specific signatures."""
    torch.manual_seed(seed)
    signatures = [torch.randint(0, vocab_size, (8,)) for _ in range(n_classes)]
    data = torch.randint(0, vocab_size, (n_samples, seq_len))
    labels = torch.randint(0, n_classes, (n_samples,))
    for i in range(n_samples):
        pos = torch.randint(0, seq_len - 8, (1,)).item()
        data[i, pos:pos + 8] = signatures[labels[i].item()]
    return data, labels


def train_model(model: nn.Module, data: torch.Tensor, labels: torch.Tensor,
                epochs: int = 30, lr: float = 1e-3, batch_size: int = 64) -> nn.Module:
    """Train to convergence."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    n = len(data)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for b in range(n // batch_size):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            loss = criterion(model(data[idx]), labels[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 10 == 0:
            acc = evaluate(model, data, labels)
            print(f"    Epoch {epoch+1}: train_acc={acc:.1f}%")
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
# SECTION 3: Per-Layer Quantization Utilities
# =============================================================================

def quantize_weight_inplace(weight: torch.Tensor, num_bits: int) -> torch.Tensor:
    """
    Quantize a weight tensor in-place and return the dequantized version.

    Uses per-channel symmetric quantization -- the same scheme that
    QNN uses by default. Per-channel is important because different
    output channels can have very different value ranges, and a single
    scale would waste dynamic range for the smaller channels.
    """
    qmin = -(2 ** (num_bits - 1))
    qmax = 2 ** (num_bits - 1) - 1

    if weight.dim() >= 2:
        flat = weight.view(weight.shape[0], -1)
        abs_max = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = abs_max / qmax
        q = torch.clamp(torch.round(flat / scale), qmin, qmax)
        return (q * scale).view(weight.shape)
    else:
        abs_max = weight.abs().max().clamp(min=1e-8)
        scale = abs_max / qmax
        q = torch.clamp(torch.round(weight / scale), qmin, qmax)
        return q * scale


@dataclass
class LayerSensitivity:
    """Sensitivity measurement for a single layer."""
    layer_name: str
    layer_type: str          # "attention" or "ffn" or "head"
    block_idx: int           # which transformer block (-1 for head)
    sublayer: str            # "q_proj", "k_proj", "v_proj", "o_proj", "ff_up", "ff_down", "head"
    num_params: int
    # Sensitivity metrics when this layer is quantized to INT4
    accuracy_at_int4: float
    accuracy_drop_int4: float
    # Sensitivity metrics when this layer is quantized to INT8
    accuracy_at_int8: float
    accuracy_drop_int8: float
    # Weight statistics (help explain WHY sensitivity differs)
    weight_std: float
    weight_kurtosis: float   # high kurtosis = more outliers = harder to quantize
    weight_range: float      # max - min


# =============================================================================
# SECTION 4: Sensitivity Analysis
# =============================================================================

def run_sensitivity_analysis(
    model: SmallTransformer,
    test_data: torch.Tensor,
    test_labels: torch.Tensor,
    fp32_accuracy: float,
) -> List[LayerSensitivity]:
    """
    The core analysis: quantize ONE layer at a time, keep everything else
    at FP32, measure the accuracy impact.

    This isolates each layer's contribution to quantization degradation.
    Layers that cause large accuracy drops when quantized alone are
    "sensitive" and should be kept at higher precision.

    This is exactly the technique described in Memo 2 under "Per-layer
    sensitivity analysis" for detecting Failure Mode 2 (selective collapse).
    """
    sensitivities: List[LayerSensitivity] = []

    # Collect all quantizable layers with their metadata
    layers_to_test: List[Tuple[str, nn.Linear, str, int, str]] = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Parse the layer name to determine type and position
            if "blocks." in name:
                parts = name.split(".")
                block_idx = int(parts[1])
                sublayer = parts[2]
                if sublayer in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    layer_type = "attention"
                else:
                    layer_type = "ffn"
            else:
                block_idx = -1
                sublayer = "head"
                layer_type = "head"

            layers_to_test.append((name, module, layer_type, block_idx, sublayer))

    print(f"\n    Testing {len(layers_to_test)} layers individually...")
    print(f"    For each layer: quantize it alone to INT4 and INT8,")
    print(f"    keep all other layers at FP32, measure accuracy delta.")

    for name, module, layer_type, block_idx, sublayer in layers_to_test:
        w_original = module.weight.data.clone()
        w_flat = w_original.flatten().float()

        # Compute weight statistics
        w_std = w_flat.std().item()
        # Kurtosis: measures "tailedness" of the distribution
        # Higher kurtosis = more outliers = harder to quantize without clipping
        mean = w_flat.mean()
        var = w_flat.var()
        if var > 0:
            kurtosis = ((w_flat - mean) ** 4).mean().item() / (var.item() ** 2) - 3.0
        else:
            kurtosis = 0.0
        w_range = (w_flat.max() - w_flat.min()).item()

        # Test INT4 sensitivity
        module.weight.data = quantize_weight_inplace(w_original, num_bits=4)
        acc_int4 = evaluate(model, test_data, test_labels)
        module.weight.data = w_original.clone()  # restore

        # Test INT8 sensitivity
        module.weight.data = quantize_weight_inplace(w_original, num_bits=8)
        acc_int8 = evaluate(model, test_data, test_labels)
        module.weight.data = w_original  # restore

        sensitivity = LayerSensitivity(
            layer_name=name,
            layer_type=layer_type,
            block_idx=block_idx,
            sublayer=sublayer,
            num_params=module.weight.numel(),
            accuracy_at_int4=acc_int4,
            accuracy_drop_int4=fp32_accuracy - acc_int4,
            accuracy_at_int8=acc_int8,
            accuracy_drop_int8=fp32_accuracy - acc_int8,
            weight_std=w_std,
            weight_kurtosis=kurtosis,
            weight_range=w_range,
        )
        sensitivities.append(sensitivity)

    return sensitivities


def print_sensitivity_report(
    sensitivities: List[LayerSensitivity],
    fp32_accuracy: float,
) -> None:
    """Print a formatted sensitivity report highlighting the most sensitive layers."""
    print(f"\n    {'Layer':<35} {'Type':<10} {'Block':>5} {'Params':>8} "
          f"{'INT8 Drop':>9} {'INT4 Drop':>9} {'Kurtosis':>9}")
    print(f"    {'=' * 90}")

    # Sort by INT4 sensitivity (most sensitive first)
    sorted_sens = sorted(sensitivities, key=lambda s: s.accuracy_drop_int4, reverse=True)

    for s in sorted_sens:
        # Flag highly sensitive layers
        flag = ""
        if s.accuracy_drop_int4 > 2.0:
            flag = " << SENSITIVE"
        elif s.accuracy_drop_int4 > 1.0:
            flag = " < moderate"

        print(f"    {s.layer_name:<35} {s.layer_type:<10} {s.block_idx:>5} "
              f"{s.num_params:>8,} {s.accuracy_drop_int8:>+8.2f}% "
              f"{s.accuracy_drop_int4:>+8.2f}% {s.weight_kurtosis:>8.2f}{flag}")


# =============================================================================
# SECTION 5: Mixed-Precision Assignment
# =============================================================================

@dataclass
class PrecisionAssignment:
    """The precision assignment for a mixed-precision model."""
    layer_precisions: Dict[str, int]      # layer_name -> bit width
    total_size_kb: float
    accuracy: float
    accuracy_drop: float

    @property
    def avg_bits(self) -> float:
        """Effective average bit width across the model."""
        if not self.layer_precisions:
            return 0.0
        return np.mean(list(self.layer_precisions.values()))


def assign_mixed_precision(
    sensitivities: List[LayerSensitivity],
    sensitivity_threshold: float = 1.0,
    high_precision: int = 8,
    low_precision: int = 4,
) -> Dict[str, int]:
    """
    Assign precision per-layer based on sensitivity analysis.

    Rule: if quantizing a layer to INT4 causes more than `threshold`%
    accuracy drop, keep it at INT8. Otherwise, use INT4.

    This is a simple threshold-based policy. More sophisticated approaches
    (e.g., integer programming to minimize total size subject to a quality
    constraint) exist but this captures the key idea.

    In QNN/QAIRT, you'd express this as a per-layer precision config
    that the compiler uses during model preparation.
    """
    assignments = {}
    for s in sensitivities:
        if s.accuracy_drop_int4 > sensitivity_threshold:
            # This layer is sensitive -- keep at higher precision
            assignments[s.layer_name] = high_precision
        else:
            # This layer tolerates aggressive quantization
            assignments[s.layer_name] = low_precision
    return assignments


def apply_mixed_precision(
    model: SmallTransformer,
    assignments: Dict[str, int],
    test_data: torch.Tensor,
    test_labels: torch.Tensor,
    fp32_accuracy: float,
) -> PrecisionAssignment:
    """
    Apply mixed-precision quantization and measure the result.

    This simulates what the QNN compiler does when given a per-layer
    precision config: each layer is quantized to its assigned bit width.
    """
    originals = {}
    total_size_bytes = 0

    # Quantize each layer to its assigned precision
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name in assignments:
            w = module.weight.data
            originals[name] = w.clone()

            bits = assignments[name]
            module.weight.data = quantize_weight_inplace(w, num_bits=bits)
            total_size_bytes += module.weight.numel() * bits / 8

    # Add non-linear layer sizes (embeddings, norms at FP16)
    for name, module in model.named_modules():
        if isinstance(module, (nn.Embedding, nn.LayerNorm)):
            for p in module.parameters():
                total_size_bytes += p.numel() * 2  # FP16

    # Evaluate
    accuracy = evaluate(model, test_data, test_labels)

    # Restore
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name in originals:
            module.weight.data = originals[name]

    return PrecisionAssignment(
        layer_precisions=assignments,
        total_size_kb=total_size_bytes / 1024,
        accuracy=accuracy,
        accuracy_drop=fp32_accuracy - accuracy,
    )


# =============================================================================
# SECTION 6: Visualization
# =============================================================================

def plot_sensitivity_map(
    sensitivities: List[LayerSensitivity],
    assignments: Dict[str, int],
    save_path: str = "02_quantization/mixed_precision_analysis.png",
) -> None:
    """
    Visualize the sensitivity map and precision assignments.

    Three subplots:
    1. Per-layer INT4 accuracy drop (bar chart)
    2. Layer type breakdown (attention vs FFN sensitivity)
    3. Precision assignment visualization
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("    [WARNING] matplotlib not available, skipping plot.")
        return

    sorted_sens = sorted(sensitivities, key=lambda s: (s.block_idx, s.sublayer))

    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    fig.suptitle("Mixed-Precision Analysis: Layer Sensitivity Map",
                 fontsize=14, fontweight='bold')

    # --- Plot 1: Per-layer sensitivity ---
    ax1 = axes[0]
    names = [f"L{s.block_idx}.{s.sublayer}" if s.block_idx >= 0 else s.sublayer
             for s in sorted_sens]
    int4_drops = [s.accuracy_drop_int4 for s in sorted_sens]
    int8_drops = [s.accuracy_drop_int8 for s in sorted_sens]

    x = np.arange(len(names))
    width = 0.35
    bars1 = ax1.bar(x - width/2, int4_drops, width, label='INT4 drop', color='#e74c3c', alpha=0.8)
    bars2 = ax1.bar(x + width/2, int8_drops, width, label='INT8 drop', color='#3498db', alpha=0.8)
    ax1.axhline(y=1.0, color='orange', linestyle='--', alpha=0.7, label='Sensitivity threshold')
    ax1.set_xlabel('Layer')
    ax1.set_ylabel('Accuracy Drop (%)')
    ax1.set_title('Per-Layer Sensitivity: Accuracy Drop When Quantized Alone')
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # --- Plot 2: Sensitivity by layer type ---
    ax2 = axes[1]
    attn_drops = [s.accuracy_drop_int4 for s in sorted_sens if s.layer_type == "attention"]
    ffn_drops = [s.accuracy_drop_int4 for s in sorted_sens if s.layer_type == "ffn"]
    head_drops = [s.accuracy_drop_int4 for s in sorted_sens if s.layer_type == "head"]

    type_names = []
    type_means = []
    type_maxes = []
    if attn_drops:
        type_names.append("Attention\nProjections")
        type_means.append(np.mean(attn_drops))
        type_maxes.append(np.max(attn_drops))
    if ffn_drops:
        type_names.append("FFN\nLayers")
        type_means.append(np.mean(ffn_drops))
        type_maxes.append(np.max(ffn_drops))
    if head_drops:
        type_names.append("Classification\nHead")
        type_means.append(np.mean(head_drops))
        type_maxes.append(np.max(head_drops))

    x2 = np.arange(len(type_names))
    ax2.bar(x2 - 0.15, type_means, 0.3, label='Mean drop', color='#2ecc71', alpha=0.8)
    ax2.bar(x2 + 0.15, type_maxes, 0.3, label='Max drop', color='#e67e22', alpha=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(type_names)
    ax2.set_ylabel('INT4 Accuracy Drop (%)')
    ax2.set_title('Sensitivity by Layer Type (INT4)')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # --- Plot 3: Precision assignment map ---
    ax3 = axes[2]
    assigned_bits = [assignments.get(s.layer_name, 32) for s in sorted_sens]
    colors = ['#e74c3c' if b == 4 else '#3498db' if b == 8 else '#2ecc71'
              for b in assigned_bits]
    ax3.bar(x, assigned_bits, color=colors, alpha=0.8, edgecolor='white')
    ax3.set_xlabel('Layer')
    ax3.set_ylabel('Assigned Bit Width')
    ax3.set_title('Mixed-Precision Assignment (red=INT4, blue=INT8)')
    ax3.set_xticks(x)
    ax3.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax3.set_ylim(0, 10)
    ax3.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"    Plot saved to: {save_path}")
    plt.close()


# =============================================================================
# SECTION 7: Main Analysis
# =============================================================================

def run_mixed_precision_analysis():
    """
    The full mixed-precision workflow:
    1. Train a model
    2. Run per-layer sensitivity analysis
    3. Assign precisions based on sensitivity
    4. Compare uniform INT4 vs uniform INT8 vs mixed precision
    5. Show that mixed precision gets you near-INT8 quality at near-INT4 size

    This is the workflow a Qualcomm eval engineer runs when optimizing
    a model for a specific Snapdragon target.
    """
    print("=" * 78)
    print("  MIXED-PRECISION QUANTIZATION: Layer-wise Sensitivity Analysis")
    print("  Find which layers break under quantization, protect them")
    print("=" * 78)

    # ---- Setup ----
    print("\n[1] PREPARING MODEL AND DATA")
    print("    Using 6 transformer blocks (more layers = more interesting")
    print("    sensitivity patterns to discover)")

    torch.manual_seed(42)
    train_data, train_labels = generate_data(3000, seed=42)
    test_data, test_labels = generate_data(1000, seed=123)

    model = SmallTransformer(
        vocab_size=256, d_model=128, n_heads=4, n_layers=6,
        max_seq_len=64, n_classes=4,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"    Model: {total_params:,} parameters, 6 layers")

    print("\n[2] TRAINING MODEL")
    model = train_model(model, train_data, train_labels, epochs=30)

    fp32_acc = evaluate(model, test_data, test_labels)
    print(f"\n    FP32 baseline accuracy: {fp32_acc:.2f}%")

    # ---- Sensitivity Analysis ----
    print("\n[3] PER-LAYER SENSITIVITY ANALYSIS")
    print("    Quantizing each layer individually while keeping all others at FP32.")
    print("    This isolates each layer's sensitivity to quantization noise.")
    print("    (In production, you'd do this with AIMET's per-layer analysis tool.)")

    sensitivities = run_sensitivity_analysis(model, test_data, test_labels, fp32_acc)

    print("\n    SENSITIVITY REPORT (sorted by INT4 sensitivity):")
    print_sensitivity_report(sensitivities, fp32_acc)

    # ---- Analyze patterns ----
    print(f"\n[4] PATTERN ANALYSIS")

    # Group by layer type
    attn_layers = [s for s in sensitivities if s.layer_type == "attention"]
    ffn_layers = [s for s in sensitivities if s.layer_type == "ffn"]
    head_layers = [s for s in sensitivities if s.layer_type == "head"]

    if attn_layers:
        attn_avg = np.mean([s.accuracy_drop_int4 for s in attn_layers])
        print(f"    Attention layers: avg INT4 drop = {attn_avg:.2f}%")
    if ffn_layers:
        ffn_avg = np.mean([s.accuracy_drop_int4 for s in ffn_layers])
        print(f"    FFN layers:       avg INT4 drop = {ffn_avg:.2f}%")
    if head_layers:
        head_avg = np.mean([s.accuracy_drop_int4 for s in head_layers])
        print(f"    Head layer:       avg INT4 drop = {head_avg:.2f}%")

    # Check position effects (first/last layers tend to be more sensitive)
    block_sensitivities = {}
    for s in sensitivities:
        if s.block_idx >= 0:
            if s.block_idx not in block_sensitivities:
                block_sensitivities[s.block_idx] = []
            block_sensitivities[s.block_idx].append(s.accuracy_drop_int4)

    if block_sensitivities:
        print(f"\n    Per-block average INT4 sensitivity:")
        for block_idx in sorted(block_sensitivities.keys()):
            avg_drop = np.mean(block_sensitivities[block_idx])
            position = ""
            if block_idx == 0:
                position = " (FIRST -- often sensitive)"
            elif block_idx == max(block_sensitivities.keys()):
                position = " (LAST -- often sensitive)"
            print(f"      Block {block_idx}: avg drop = {avg_drop:+.2f}%{position}")

    # Check kurtosis correlation
    kurtoses = [s.weight_kurtosis for s in sensitivities]
    drops = [s.accuracy_drop_int4 for s in sensitivities]
    if len(kurtoses) > 2:
        correlation = np.corrcoef(kurtoses, drops)[0, 1]
        print(f"\n    Kurtosis-sensitivity correlation: {correlation:.3f}")
        if abs(correlation) > 0.3:
            print(f"    -> Layers with more outlier weights (higher kurtosis) tend to be")
            print(f"       more sensitive to quantization. This makes sense: outliers force")
            print(f"       wider quantization bins, reducing precision for the majority of values.")
        else:
            print(f"    -> Weak correlation in this model. Other factors (layer position,")
            print(f"       role in the computation) dominate over weight distribution shape.")

    # ---- Mixed Precision Assignment ----
    print(f"\n[5] MIXED-PRECISION ASSIGNMENT")
    print(f"    Policy: layers with >1% INT4 accuracy drop -> INT8, rest -> INT4")

    assignments = assign_mixed_precision(
        sensitivities, sensitivity_threshold=1.0,
        high_precision=8, low_precision=4,
    )

    n_int8 = sum(1 for v in assignments.values() if v == 8)
    n_int4 = sum(1 for v in assignments.values() if v == 4)
    print(f"    Assignment: {n_int8} layers at INT8, {n_int4} layers at INT4")

    for name, bits in sorted(assignments.items()):
        sens = next((s for s in sensitivities if s.layer_name == name), None)
        reason = ""
        if sens and sens.accuracy_drop_int4 > 1.0:
            reason = f" (INT4 drop: {sens.accuracy_drop_int4:+.2f}% > threshold)"
        print(f"      {name:<35} -> INT{bits}{reason}")

    # ---- Comparison: Uniform vs Mixed ----
    print(f"\n[6] COMPARISON: Uniform INT8 vs Uniform INT4 vs Mixed Precision")

    # Uniform INT8
    uniform_int8 = {name: 8 for name in assignments}
    result_int8 = apply_mixed_precision(model, uniform_int8, test_data, test_labels, fp32_acc)

    # Uniform INT4
    uniform_int4 = {name: 4 for name in assignments}
    result_int4 = apply_mixed_precision(model, uniform_int4, test_data, test_labels, fp32_acc)

    # Mixed precision
    result_mixed = apply_mixed_precision(model, assignments, test_data, test_labels, fp32_acc)

    print(f"\n    {'Scheme':<25} {'Accuracy':>10} {'Drop':>8} {'Size (KB)':>10} {'Avg Bits':>9}")
    print(f"    {'=' * 65}")
    print(f"    {'FP32 (baseline)':<25} {fp32_acc:>9.2f}% {'---':>8} "
          f"{'---':>10} {'32.0':>9}")
    print(f"    {'Uniform INT8':<25} {result_int8.accuracy:>9.2f}% "
          f"{result_int8.accuracy_drop:>+7.2f}% {result_int8.total_size_kb:>9.1f} "
          f"{'8.0':>9}")
    print(f"    {'Uniform INT4':<25} {result_int4.accuracy:>9.2f}% "
          f"{result_int4.accuracy_drop:>+7.2f}% {result_int4.total_size_kb:>9.1f} "
          f"{'4.0':>9}")
    print(f"    {'Mixed (INT8/INT4)':<25} {result_mixed.accuracy:>9.2f}% "
          f"{result_mixed.accuracy_drop:>+7.2f}% {result_mixed.total_size_kb:>9.1f} "
          f"{result_mixed.avg_bits:>8.1f}")

    # ---- Compute the efficiency of mixed precision ----
    print(f"\n[7] MIXED-PRECISION EFFICIENCY ANALYSIS")

    if result_int8.accuracy_drop != 0 and result_int4.accuracy_drop != 0:
        # How much quality did mixed preserve vs the INT4 -> INT8 gap?
        quality_recovery = (result_int4.accuracy_drop - result_mixed.accuracy_drop) / \
                          (result_int4.accuracy_drop - result_int8.accuracy_drop) * 100 \
                          if result_int4.accuracy_drop != result_int8.accuracy_drop else 0

        # How much size savings did mixed get vs the INT8 -> INT4 gap?
        if result_int8.total_size_kb > result_int4.total_size_kb:
            size_savings = (result_int8.total_size_kb - result_mixed.total_size_kb) / \
                          (result_int8.total_size_kb - result_int4.total_size_kb) * 100
        else:
            size_savings = 0

        print(f"    Quality recovery (vs INT4): {quality_recovery:.0f}% of the INT8 advantage")
        print(f"    Size savings (vs INT8):     {size_savings:.0f}% of the INT4 advantage")

    # ---- Generate plot ----
    print(f"\n[8] GENERATING VISUALIZATION")
    plot_sensitivity_map(sensitivities, assignments)

    # ---- Context ----
    print(f"\n{'=' * 78}")
    print(f"  WHY THIS MATTERS FOR QUALCOMM")
    print(f"{'=' * 78}")
    print(f"""
  Mixed precision is not a theoretical nicety -- it's the difference between
  a model that fits on device and one that doesn't, between acceptable quality
  and shipping-blocking regressions.

  The QNN/QAIRT toolchain supports per-layer precision assignment:
    1. Run sensitivity analysis (this script) during model qualification
    2. Generate a precision config file (JSON) mapping layers to bit widths
    3. Feed to the QNN compiler, which produces a .dlc with mixed precision
    4. Validate on-device to confirm simulation matches hardware (Memo 4)

  Key findings from this analysis:

  ATTENTION PROJECTIONS are typically more sensitive than FFN layers.
  This aligns with the literature: attention computes pairwise token
  relationships using softmax, which amplifies small weight perturbations.

  FIRST AND LAST BLOCKS are often more sensitive. The first block
  transforms raw embeddings -- errors here propagate through all
  subsequent layers. The last block produces the final representation
  that the head uses for prediction.

  WEIGHT KURTOSIS (outlier density) predicts sensitivity. Layers with
  heavy-tailed weight distributions are harder to quantize because
  outliers force wider quantization bins, reducing effective precision
  for the majority of values. This is why techniques like SmoothQuant
  and AWQ work -- they redistribute outliers before quantizing.
""")

    return sensitivities, assignments


if __name__ == "__main__":
    sensitivities, assignments = run_mixed_precision_analysis()
