"""
03_heterogeneous_scheduling.py — Heterogeneous Compute Scheduling (CPU/GPU/NPU)

=== WHY HETEROGENEOUS SCHEDULING IS THE HARDEST PROBLEM ON MOBILE ===

The JD mentions "optimize performance on multiple hardware accelerators
(like CPU/GPU/NPU)." This simulation demonstrates WHY heterogeneous
scheduling is non-trivial.

A datacenter inference server is simple: everything runs on the GPU. One
massive compute unit, one memory pool, one programming model (CUDA). Done.

A mobile SoC has THREE distinct compute units:
  - CPU: General-purpose, flexible, but slow for matrix math
  - GPU: Good at parallel math, but less efficient than NPU for quantized ops
  - NPU (Hexagon DSP / AI Engine): Optimized for INT4/INT8 matmul, fast but
    limited operator support (can't run arbitrary ops)

The naive approach: Run everything on NPU (it's fastest for matmul).
The problem: NPU can't handle all operators. Some ops (dynamic shapes,
  exotic activations, custom attention patterns) must fall back to CPU/GPU.

The real problem: DATA TRANSFER. Moving data between CPU↔GPU↔NPU takes time.
If an operator runs 2x faster on NPU but requires 3x more time to transfer
data there and back, it's SLOWER to use the NPU.

This is the scheduling problem: for each operator in the model, choose
which compute unit to run it on, considering:
  1. Execution time on each unit
  2. Data transfer cost to/from each unit
  3. Whether the previous operator's output is already on that unit
  4. Fusion opportunities (running consecutive ops on same unit avoids transfer)

Sometimes running everything on NPU — even suboptimal ops — beats
CPU-fallback due to transfer cost. This is counter-intuitive and is
exactly what a good scheduler must discover.

Author: Mihir (Qualcomm interview portfolio)
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import math


# =============================================================================
# DATA MODELS — Operator profiles and hardware specs
# =============================================================================

@dataclass
class ComputeUnit:
    """Specification for one compute unit on the SoC.

    Why model each unit separately? Because they have fundamentally different
    characteristics. The NPU is 10-50x more efficient than CPU for INT4 matmul,
    but it literally cannot run some operations (like dynamic control flow).
    """
    name: str                        # "CPU", "GPU", "NPU"
    peak_tops: float                 # Peak INT8 TOPS (tera-operations per second)
    supported_dtypes: List[str]      # e.g., ["FP32", "FP16", "INT8", "INT4"]
    power_w: float                   # Typical power consumption when active
    description: str


@dataclass
class OperatorProfile:
    """Execution profile of one operator on different compute units.

    Why per-operator profiling? Because different operators have wildly different
    performance characteristics across units:
    - Linear (matmul): NPU >> GPU >> CPU (NPU is purpose-built for this)
    - Softmax: GPU > CPU > NPU (NPU's systolic array isn't efficient for reductions)
    - LayerNorm: CPU ≈ GPU > NPU (element-wise ops, NPU has overhead for small ops)
    - RoPE: CPU > GPU ≈ NPU (complex number math, CPU is most flexible)

    The execution_time_ms dict maps unit_name → time in milliseconds.
    A value of float('inf') means the operator CANNOT run on that unit.
    """
    name: str
    category: str                            # "matmul", "activation", "norm", "attention", "other"
    execution_time_ms: Dict[str, float]      # unit_name → time_ms
    output_size_bytes: int                    # Size of output tensor
    can_fuse_with_next: bool = False          # Can be fused with the next op?
    description: str = ""


@dataclass
class TransferCost:
    """Cost of moving data between two compute units.

    This is the KEY insight: data transfer is not free. On a mobile SoC,
    the units share LPDDR but have separate caches and local memories.

    Transfer costs include:
    - DMA setup overhead (fixed cost per transfer, ~0.05-0.1 ms)
    - Actual data movement (bandwidth-limited)
    - Cache invalidation/synchronization
    - Format conversion (NPU might need NHWC layout, GPU prefers NCHW)

    The DMA overhead is especially painful for small tensors. A 1 KB tensor
    takes almost as long to transfer as a 100 KB tensor because the setup
    cost dominates.
    """
    source: str                  # Source compute unit
    destination: str             # Destination compute unit
    setup_overhead_ms: float     # Fixed cost per transfer
    bandwidth_gb_s: float        # Sustained transfer bandwidth

    def compute_transfer_time_ms(self, data_bytes: int) -> float:
        """Compute total transfer time for a given data size.

        Time = setup_overhead + data_size / bandwidth

        For small tensors, setup_overhead dominates.
        For large tensors, bandwidth dominates.
        This crossover point is critical for scheduling decisions.
        """
        data_gb = data_bytes / (1024**3)
        transfer_time = (data_gb / self.bandwidth_gb_s) * 1000  # Convert s to ms
        return self.setup_overhead_ms + transfer_time


@dataclass
class ScheduleDecision:
    """One scheduling decision: which unit runs which operator."""
    operator_name: str
    assigned_unit: str
    execution_time_ms: float
    transfer_time_ms: float         # Cost to get data TO this unit
    total_time_ms: float            # execution + transfer
    reason: str                     # Why this assignment was chosen


@dataclass
class Schedule:
    """Complete schedule for an inference pass."""
    name: str
    decisions: List[ScheduleDecision]
    total_time_ms: float
    total_transfer_overhead_ms: float
    transfer_count: int


# =============================================================================
# HARDWARE DEFINITION — Snapdragon 8 Gen 3 class SoC
# =============================================================================

def get_compute_units() -> Dict[str, ComputeUnit]:
    """Define the compute units on a Snapdragon 8 Gen 3 class SoC.

    Real specs (approximate):
    - CPU: Kryo (1x Cortex-X4 @ 3.3 GHz + 3x A720 + 4x A520)
      ~3 TOPS INT8 for the big cores combined
    - GPU: Adreno 750, ~4.6 TFLOPS FP16, ~9.2 TOPS INT8
    - NPU: Hexagon, ~73 TOPS INT8 (peak, but real sustained is lower)

    The NPU's advantage for quantized matmul is massive: 73 vs 9.2 vs 3 TOPS.
    But the NPU can only run operators it was designed for.
    """
    return {
        "CPU": ComputeUnit(
            name="CPU",
            peak_tops=3.0,
            supported_dtypes=["FP32", "FP16", "INT8", "INT4"],
            power_w=3.0,
            description="Kryo CPU (big cores)"
        ),
        "GPU": ComputeUnit(
            name="GPU",
            peak_tops=9.2,
            supported_dtypes=["FP32", "FP16", "INT8"],
            power_w=4.0,
            description="Adreno 750 GPU"
        ),
        "NPU": ComputeUnit(
            name="NPU",
            peak_tops=73.0,
            supported_dtypes=["INT8", "INT4"],
            power_w=5.0,
            description="Hexagon NPU (AI Engine)"
        ),
    }


def get_transfer_costs() -> Dict[Tuple[str, str], TransferCost]:
    """Define data transfer costs between compute units.

    On a mobile SoC, all units share the same LPDDR5 memory. However:
    - Each unit has its own L1/L2 cache
    - The NPU has dedicated VTCM (Vector Tightly Coupled Memory, ~8 MB)
    - Data format may differ (layout, precision)
    - Cache coherency protocols add overhead

    CPU↔GPU is relatively cheap (shared cache hierarchy on some SoCs).
    CPU/GPU↔NPU is expensive (NPU has separate memory path, needs DMA).
    Same→Same is zero cost (data is already in the right place).
    """
    costs = {}

    # Same unit: zero transfer cost
    for unit in ["CPU", "GPU", "NPU"]:
        costs[(unit, unit)] = TransferCost(
            source=unit, destination=unit,
            setup_overhead_ms=0.0,
            bandwidth_gb_s=float('inf'),  # No transfer needed
        )

    # CPU ↔ GPU: Relatively cheap (shared memory controller on most SoCs)
    costs[("CPU", "GPU")] = TransferCost(
        source="CPU", destination="GPU",
        setup_overhead_ms=0.05,
        bandwidth_gb_s=30.0,  # Through shared cache/memory
    )
    costs[("GPU", "CPU")] = TransferCost(
        source="GPU", destination="CPU",
        setup_overhead_ms=0.05,
        bandwidth_gb_s=30.0,
    )

    # CPU ↔ NPU: Expensive (different memory path, DMA required)
    costs[("CPU", "NPU")] = TransferCost(
        source="CPU", destination="NPU",
        setup_overhead_ms=0.10,  # DMA setup is more expensive
        bandwidth_gb_s=15.0,     # NPU DMA is slower than GPU path
    )
    costs[("NPU", "CPU")] = TransferCost(
        source="NPU", destination="CPU",
        setup_overhead_ms=0.10,
        bandwidth_gb_s=15.0,
    )

    # GPU ↔ NPU: Most expensive (must go through system memory)
    costs[("GPU", "NPU")] = TransferCost(
        source="GPU", destination="NPU",
        setup_overhead_ms=0.12,
        bandwidth_gb_s=12.0,
    )
    costs[("NPU", "GPU")] = TransferCost(
        source="NPU", destination="GPU",
        setup_overhead_ms=0.12,
        bandwidth_gb_s=12.0,
    )

    return costs


# =============================================================================
# MODEL OPERATOR BREAKDOWN — One Transformer Layer
# =============================================================================

def get_transformer_layer_operators() -> List[OperatorProfile]:
    """Define the operators in one transformer decoder layer.

    A typical decoder layer has:
    1. LayerNorm (pre-attention)
    2. Q/K/V projection (matmul)
    3. RoPE (rotary position embedding)
    4. Attention scores (matmul)
    5. Softmax
    6. Attention output (matmul)
    7. Output projection (matmul)
    8. Residual add
    9. LayerNorm (pre-FFN)
    10. Gate projection (matmul)
    11. Up projection (matmul)
    12. SiLU activation
    13. Element-wise multiply
    14. Down projection (matmul)
    15. Residual add

    For decode (batch=1, seq_len=1), the matmuls are matrix-vector products.
    The execution times below are SIMULATED but proportionally realistic:
    NPU dominates for matmul, CPU/GPU are better for irregular ops.

    Output sizes are for a 7B model decode step:
    hidden_dim = 4096, intermediate_dim = 11008, num_heads = 32
    """

    hidden_bytes = 4096 * 2     # FP16 hidden state: 8 KB
    intermediate_bytes = 11008 * 2  # FP16 intermediate: ~22 KB
    head_bytes = 128 * 2        # FP16 per head: 256 bytes
    attn_bytes = 32 * 128 * 2   # All heads: 8 KB

    return [
        # === ATTENTION BLOCK ===
        OperatorProfile(
            name="LayerNorm_Attn",
            category="norm",
            execution_time_ms={"CPU": 0.02, "GPU": 0.03, "NPU": 0.05},
            output_size_bytes=hidden_bytes,
            can_fuse_with_next=True,
            description="Pre-attention layer norm. Small op, CPU is fast."
        ),
        OperatorProfile(
            name="QKV_Projection",
            category="matmul",
            execution_time_ms={"CPU": 1.20, "GPU": 0.45, "NPU": 0.08},
            output_size_bytes=attn_bytes * 3,  # Q, K, V concatenated
            can_fuse_with_next=False,
            description="Q/K/V projection. THE dominant op. NPU excels here."
        ),
        OperatorProfile(
            name="RoPE",
            category="other",
            execution_time_ms={"CPU": 0.03, "GPU": 0.04, "NPU": 0.15},
            output_size_bytes=attn_bytes * 2,  # Q and K after rotation
            can_fuse_with_next=True,
            description="Rotary position embedding. Complex math, NPU is slow."
        ),
        OperatorProfile(
            name="Attention_Scores",
            category="attention",
            execution_time_ms={"CPU": 0.15, "GPU": 0.08, "NPU": 0.04},
            output_size_bytes=32 * 512 * 2,  # num_heads * seq_len * FP16 (for 512 ctx)
            can_fuse_with_next=True,
            description="Q @ K^T. Small matmul during decode."
        ),
        OperatorProfile(
            name="Softmax",
            category="activation",
            execution_time_ms={"CPU": 0.04, "GPU": 0.03, "NPU": 0.08},
            output_size_bytes=32 * 512 * 2,
            can_fuse_with_next=True,
            description="Attention softmax. Reduction op, NPU less efficient."
        ),
        OperatorProfile(
            name="Attention_Output",
            category="attention",
            execution_time_ms={"CPU": 0.12, "GPU": 0.06, "NPU": 0.03},
            output_size_bytes=attn_bytes,
            can_fuse_with_next=False,
            description="Attention weights @ V. Small matmul."
        ),
        OperatorProfile(
            name="Output_Projection",
            category="matmul",
            execution_time_ms={"CPU": 0.40, "GPU": 0.15, "NPU": 0.03},
            output_size_bytes=hidden_bytes,
            can_fuse_with_next=True,
            description="Attention output projection. Large matmul."
        ),
        OperatorProfile(
            name="Residual_Add_1",
            category="other",
            execution_time_ms={"CPU": 0.01, "GPU": 0.01, "NPU": 0.02},
            output_size_bytes=hidden_bytes,
            can_fuse_with_next=True,
            description="Residual connection. Trivial, runs anywhere."
        ),

        # === FFN BLOCK ===
        OperatorProfile(
            name="LayerNorm_FFN",
            category="norm",
            execution_time_ms={"CPU": 0.02, "GPU": 0.03, "NPU": 0.05},
            output_size_bytes=hidden_bytes,
            can_fuse_with_next=True,
            description="Pre-FFN layer norm."
        ),
        OperatorProfile(
            name="Gate_Projection",
            category="matmul",
            execution_time_ms={"CPU": 1.30, "GPU": 0.50, "NPU": 0.09},
            output_size_bytes=intermediate_bytes,
            can_fuse_with_next=True,
            description="Gate projection matmul. Largest single op."
        ),
        OperatorProfile(
            name="Up_Projection",
            category="matmul",
            execution_time_ms={"CPU": 1.30, "GPU": 0.50, "NPU": 0.09},
            output_size_bytes=intermediate_bytes,
            can_fuse_with_next=True,
            description="Up projection matmul."
        ),
        OperatorProfile(
            name="SiLU_Activation",
            category="activation",
            execution_time_ms={"CPU": 0.02, "GPU": 0.02, "NPU": 0.06},
            output_size_bytes=intermediate_bytes,
            can_fuse_with_next=True,
            description="SiLU activation. Element-wise, fast everywhere."
        ),
        OperatorProfile(
            name="Gate_Multiply",
            category="other",
            execution_time_ms={"CPU": 0.02, "GPU": 0.02, "NPU": 0.03},
            output_size_bytes=intermediate_bytes,
            can_fuse_with_next=True,
            description="SiLU(gate) * up. Element-wise multiply."
        ),
        OperatorProfile(
            name="Down_Projection",
            category="matmul",
            execution_time_ms={"CPU": 1.30, "GPU": 0.50, "NPU": 0.09},
            output_size_bytes=hidden_bytes,
            can_fuse_with_next=True,
            description="Down projection matmul."
        ),
        OperatorProfile(
            name="Residual_Add_2",
            category="other",
            execution_time_ms={"CPU": 0.01, "GPU": 0.01, "NPU": 0.02},
            output_size_bytes=hidden_bytes,
            can_fuse_with_next=False,
            description="Final residual connection."
        ),
    ]


# =============================================================================
# SCHEDULING ALGORITHMS
# =============================================================================

def schedule_all_on_one_unit(
    operators: List[OperatorProfile],
    unit_name: str,
    transfer_costs: Dict[Tuple[str, str], TransferCost],
) -> Schedule:
    """Schedule all operators on a single compute unit (no transfers).

    This is the simplest strategy: just use one unit for everything.
    For NPU, this means running even inefficient ops (like RoPE, Softmax)
    on the NPU to avoid data transfer overhead.

    Counter-intuitive insight: this is often BETTER than mixed scheduling
    for small models during decode, because the transfer costs between
    units can exceed the execution time savings.
    """
    decisions: List[ScheduleDecision] = []
    total_time = 0.0

    for op in operators:
        exec_time = op.execution_time_ms.get(unit_name, float('inf'))
        if exec_time == float('inf'):
            # This unit can't run this op — fatal for all-on-one strategy
            exec_time = 999.0  # Penalty
            reason = f"CANNOT RUN on {unit_name} — requires fallback"
        else:
            reason = f"All-on-{unit_name} strategy (no transfers)"

        decisions.append(ScheduleDecision(
            operator_name=op.name,
            assigned_unit=unit_name,
            execution_time_ms=exec_time,
            transfer_time_ms=0.0,  # No transfers when everything is on one unit
            total_time_ms=exec_time,
            reason=reason,
        ))
        total_time += exec_time

    return Schedule(
        name=f"All-on-{unit_name}",
        decisions=decisions,
        total_time_ms=total_time,
        total_transfer_overhead_ms=0.0,
        transfer_count=0,
    )


def schedule_greedy_best_unit(
    operators: List[OperatorProfile],
    transfer_costs: Dict[Tuple[str, str], TransferCost],
) -> Schedule:
    """Greedy scheduling: pick the fastest unit for each op, pay transfer costs.

    Algorithm:
    1. For each operator, compute total_cost = execution_time + transfer_time
       for each possible unit.
    2. Pick the unit with the lowest total_cost.
    3. Track which unit the data is currently on (for transfer cost calculation).

    This is the naive "pick the best unit" approach that ignores future
    consequences. It often produces poor schedules because it doesn't
    account for the CHAIN of transfers.

    Example: If Op1 is best on NPU and Op2 is best on CPU, the greedy
    scheduler puts them on NPU→CPU. But the transfer cost might make
    it better to run Op2 on NPU (slightly slower) to avoid the transfer.
    """
    decisions: List[ScheduleDecision] = []
    total_time = 0.0
    total_transfer = 0.0
    transfer_count = 0

    current_unit = "NPU"  # Assume model starts on NPU (weights loaded there)

    for op in operators:
        best_unit = None
        best_total = float('inf')
        best_exec = 0.0
        best_transfer = 0.0

        for unit_name, exec_time in op.execution_time_ms.items():
            # Compute transfer cost from current unit to this unit
            key = (current_unit, unit_name)
            if key in transfer_costs:
                t_cost = transfer_costs[key].compute_transfer_time_ms(op.output_size_bytes)
            else:
                t_cost = 0.0

            total_cost = exec_time + t_cost

            if total_cost < best_total:
                best_total = total_cost
                best_unit = unit_name
                best_exec = exec_time
                best_transfer = t_cost

        if best_unit != current_unit:
            transfer_count += 1

        decisions.append(ScheduleDecision(
            operator_name=op.name,
            assigned_unit=best_unit,
            execution_time_ms=best_exec,
            transfer_time_ms=best_transfer,
            total_time_ms=best_total,
            reason=f"Greedy best: {best_unit} (exec={best_exec:.3f}ms + xfer={best_transfer:.3f}ms)",
        ))

        total_time += best_total
        total_transfer += best_transfer
        current_unit = best_unit

    return Schedule(
        name="Greedy Best-Unit",
        decisions=decisions,
        total_time_ms=total_time,
        total_transfer_overhead_ms=total_transfer,
        transfer_count=transfer_count,
    )


def schedule_transfer_aware(
    operators: List[OperatorProfile],
    transfer_costs: Dict[Tuple[str, str], TransferCost],
    lookahead: int = 3,
) -> Schedule:
    """Transfer-aware scheduling with lookahead.

    Improvement over greedy: consider the next N operators when making a
    scheduling decision. If the next 3 ops all prefer NPU, keep the current
    op on NPU even if CPU is marginally faster — avoid the transfer cascade.

    This is a simplified version of what real heterogeneous schedulers do.
    Production schedulers (like Qualcomm's QNN) use profile-guided optimization:
    1. Profile every op on every unit
    2. Build a cost graph including transfer edges
    3. Find the minimum-cost path through the graph

    Our lookahead heuristic approximates this without the full graph search.
    """
    decisions: List[ScheduleDecision] = []
    total_time = 0.0
    total_transfer = 0.0
    transfer_count = 0

    current_unit = "NPU"

    for i, op in enumerate(operators):
        best_unit = None
        best_score = float('inf')
        best_exec = 0.0
        best_transfer = 0.0

        for unit_name, exec_time in op.execution_time_ms.items():
            # Cost of running this op on this unit
            key = (current_unit, unit_name)
            if key in transfer_costs:
                t_cost = transfer_costs[key].compute_transfer_time_ms(op.output_size_bytes)
            else:
                t_cost = 0.0

            immediate_cost = exec_time + t_cost

            # Lookahead: estimate future transfer costs if we end up on this unit
            # Look at the next `lookahead` operators and estimate the cost of
            # being on `unit_name` for them
            future_penalty = 0.0
            temp_unit = unit_name
            for j in range(1, min(lookahead + 1, len(operators) - i)):
                next_op = operators[i + j]
                # What's the best exec time for next_op on each unit?
                # If we stay on temp_unit, no transfer. If we switch, add transfer.
                stay_cost = next_op.execution_time_ms.get(temp_unit, float('inf'))

                # Find best alternative
                best_alt_cost = float('inf')
                for alt_unit, alt_exec in next_op.execution_time_ms.items():
                    if alt_unit == temp_unit:
                        continue
                    alt_key = (temp_unit, alt_unit)
                    if alt_key in transfer_costs:
                        alt_transfer = transfer_costs[alt_key].compute_transfer_time_ms(
                            next_op.output_size_bytes)
                    else:
                        alt_transfer = 0.0
                    best_alt_cost = min(best_alt_cost, alt_exec + alt_transfer)

                # Take the minimum of staying vs switching
                future_penalty += min(stay_cost, best_alt_cost)

            total_score = immediate_cost + future_penalty * 0.3  # Discount future

            if total_score < best_score:
                best_score = total_score
                best_unit = unit_name
                best_exec = exec_time
                best_transfer = t_cost

        if best_unit != current_unit:
            transfer_count += 1

        actual_total = best_exec + best_transfer

        decisions.append(ScheduleDecision(
            operator_name=op.name,
            assigned_unit=best_unit,
            execution_time_ms=best_exec,
            transfer_time_ms=best_transfer,
            total_time_ms=actual_total,
            reason=f"Lookahead-{lookahead}: {best_unit} (score={best_score:.3f}ms)",
        ))

        total_time += actual_total
        total_transfer += best_transfer
        current_unit = best_unit

    return Schedule(
        name=f"Transfer-Aware (lookahead={lookahead})",
        decisions=decisions,
        total_time_ms=total_time,
        total_transfer_overhead_ms=total_transfer,
        transfer_count=transfer_count,
    )


def schedule_fused_blocks(
    operators: List[OperatorProfile],
    transfer_costs: Dict[Tuple[str, str], TransferCost],
) -> Schedule:
    """Block-level scheduling: fuse consecutive fusable ops into blocks.

    This mimics what production compilers (TVM, QNN, ONNX Runtime) do:
    1. Identify sequences of operators that can be fused
    2. Assign each BLOCK to the best unit (not individual ops)
    3. Only pay transfer costs between blocks, not between ops

    Fusion is critical because it eliminates intermediate memory writes.
    Instead of: matmul → write to DRAM → read for activation → write → read for norm
    You get:    matmul → activation → norm (all in SRAM/registers)

    On NPU, fused blocks can stay entirely in VTCM (8 MB on-chip memory),
    avoiding DRAM round-trips entirely for intermediate results.
    """
    # Step 1: Identify fusable blocks
    blocks: List[List[int]] = []  # Each block is a list of operator indices
    current_block: List[int] = [0]

    for i in range(len(operators) - 1):
        if operators[i].can_fuse_with_next:
            current_block.append(i + 1)
        else:
            blocks.append(current_block)
            current_block = [i + 1]
    blocks.append(current_block)

    # Step 2: For each block, find the best unit
    decisions: List[ScheduleDecision] = []
    total_time = 0.0
    total_transfer = 0.0
    transfer_count = 0
    current_unit = "NPU"

    for block_indices in blocks:
        block_ops = [operators[i] for i in block_indices]

        # Compute total execution time for this block on each unit
        best_unit = None
        best_block_time = float('inf')
        best_transfer_cost = 0.0

        for unit_name in ["CPU", "GPU", "NPU"]:
            # Can all ops in the block run on this unit?
            block_exec_time = 0.0
            can_run = True
            for op in block_ops:
                et = op.execution_time_ms.get(unit_name, float('inf'))
                if et == float('inf'):
                    can_run = False
                    break
                block_exec_time += et

            if not can_run:
                continue

            # Transfer cost to get data to this unit
            key = (current_unit, unit_name)
            if key in transfer_costs:
                # Use the first op's output size as representative
                t_cost = transfer_costs[key].compute_transfer_time_ms(
                    block_ops[0].output_size_bytes)
            else:
                t_cost = 0.0

            total_cost = block_exec_time + t_cost

            if total_cost < best_block_time:
                best_block_time = total_cost
                best_unit = unit_name
                best_transfer_cost = t_cost

        if best_unit is None:
            best_unit = "CPU"  # Fallback
            best_transfer_cost = 0.0

        # Record decisions for each op in the block
        for idx, op in enumerate(block_ops):
            exec_time = op.execution_time_ms.get(best_unit, 999.0)
            t_cost = best_transfer_cost if idx == 0 else 0.0  # Only first op pays transfer

            decisions.append(ScheduleDecision(
                operator_name=op.name,
                assigned_unit=best_unit,
                execution_time_ms=exec_time,
                transfer_time_ms=t_cost,
                total_time_ms=exec_time + t_cost,
                reason=f"Fused block [{', '.join(o.name for o in block_ops)}] on {best_unit}",
            ))

        if best_unit != current_unit:
            transfer_count += 1

        total_time += best_block_time
        total_transfer += best_transfer_cost
        current_unit = best_unit

    return Schedule(
        name="Fused Block Scheduling",
        decisions=decisions,
        total_time_ms=total_time,
        total_transfer_overhead_ms=total_transfer,
        transfer_count=transfer_count,
    )


# =============================================================================
# DISPLAY — Making scheduling decisions visible
# =============================================================================

def print_separator(char: str = "=", width: int = 100):
    print(char * width)


def print_operator_profiles(operators: List[OperatorProfile]):
    """Print the execution time profile for each operator on each unit."""
    print_separator("-")
    print("OPERATOR PROFILES: Execution Time (ms) per Compute Unit")
    print_separator("-")
    print()
    print(f"  {'Operator':<22} {'Category':<12} {'CPU(ms)':>8} {'GPU(ms)':>8} {'NPU(ms)':>8} {'Best Unit':<10}")
    print(f"  {'-'*22} {'-'*12} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")

    total_cpu = 0.0
    total_gpu = 0.0
    total_npu = 0.0

    for op in operators:
        cpu_t = op.execution_time_ms.get("CPU", float('inf'))
        gpu_t = op.execution_time_ms.get("GPU", float('inf'))
        npu_t = op.execution_time_ms.get("NPU", float('inf'))

        total_cpu += cpu_t
        total_gpu += gpu_t
        total_npu += npu_t

        best = min(op.execution_time_ms, key=op.execution_time_ms.get)

        print(f"  {op.name:<22} {op.category:<12} {cpu_t:>7.3f}  {gpu_t:>7.3f}  {npu_t:>7.3f}  {best:<10}")

    print(f"  {'-'*22} {'-'*12} {'-'*8} {'-'*8} {'-'*8}")
    print(f"  {'TOTAL (no transfers)':<34} {total_cpu:>7.3f}  {total_gpu:>7.3f}  {total_npu:>7.3f}")
    print()
    print(f"  If there were NO transfer costs, all-on-NPU = {total_npu:.3f} ms, which is best.")
    print(f"  But 'best unit per op' = {sum(min(op.execution_time_ms.values()) for op in operators):.3f} ms")
    print(f"  The question is: does the transfer overhead of mixed scheduling exceed")
    print(f"  the execution time savings?")
    print()


def print_schedule_comparison(schedules: List[Schedule]):
    """Compare all scheduling strategies side by side."""
    print_separator()
    print("SCHEDULING STRATEGY COMPARISON")
    print_separator()
    print()
    print(f"  {'Strategy':<35} {'Total(ms)':>10} {'Xfer(ms)':>10} {'#Xfers':>8} {'vs Best':>9}")
    print(f"  {'-'*35} {'-'*10} {'-'*10} {'-'*8} {'-'*9}")

    best_time = min(s.total_time_ms for s in schedules)

    for s in sorted(schedules, key=lambda x: x.total_time_ms):
        ratio = s.total_time_ms / best_time if best_time > 0 else 1.0
        marker = " <-- BEST" if s.total_time_ms == best_time else ""

        print(f"  {s.name:<35} {s.total_time_ms:>9.3f}  {s.total_transfer_overhead_ms:>9.3f}  "
              f"{s.transfer_count:>7}  {ratio:>7.2f}x{marker}")

    print()


def print_detailed_schedule(schedule: Schedule):
    """Print the operator-by-operator assignment for one schedule."""
    print(f"\n  Schedule: {schedule.name}")
    print(f"  {'Operator':<22} {'Unit':<6} {'Exec(ms)':>9} {'Xfer(ms)':>9} {'Total(ms)':>10}")
    print(f"  {'-'*22} {'-'*6} {'-'*9} {'-'*9} {'-'*10}")

    for d in schedule.decisions:
        xfer_str = f"{d.transfer_time_ms:.3f}" if d.transfer_time_ms > 0 else "-"
        print(f"  {d.operator_name:<22} {d.assigned_unit:<6} {d.execution_time_ms:>8.3f}  "
              f"{xfer_str:>8}  {d.total_time_ms:>9.3f}")

    print(f"  {'':22} {'':6} {'':9} {'':9} {'-'*10}")
    print(f"  {'TOTAL':<22} {'':6} {'':9} {'':9} {schedule.total_time_ms:>9.3f}")


def print_transfer_cost_analysis(
    operators: List[OperatorProfile],
    transfer_costs: Dict[Tuple[str, str], TransferCost],
):
    """Show transfer costs to make the scheduling trade-off concrete.

    This demonstrates WHY data transfer overhead makes heterogeneous
    scheduling non-trivial. For small tensors, the DMA setup overhead
    alone can exceed the execution time savings from using a faster unit.
    """
    print_separator()
    print("DATA TRANSFER COST ANALYSIS")
    print_separator()
    print()
    print("Transfer time = setup_overhead + data_size / bandwidth")
    print("For small tensors, setup overhead DOMINATES. This is why frequent")
    print("unit switches are devastating even for small data sizes.")
    print()

    # Show transfer costs for different data sizes
    sample_sizes = [1024, 8192, 22016, 65536, 262144]  # 1KB to 256KB

    print(f"  {'Route':<14} {'Setup(ms)':>10} ", end="")
    for size in sample_sizes:
        print(f"  {size//1024}KB", end="")
    print()
    print(f"  {'-'*14} {'-'*10} ", end="")
    for _ in sample_sizes:
        print(f"  {'-'*5}", end="")
    print()

    routes = [("CPU", "GPU"), ("GPU", "CPU"), ("CPU", "NPU"), ("NPU", "CPU"),
              ("GPU", "NPU"), ("NPU", "GPU")]

    for src, dst in routes:
        key = (src, dst)
        tc = transfer_costs[key]
        route_name = f"{src}->{dst}"
        print(f"  {route_name:<14} {tc.setup_overhead_ms:>9.3f}  ", end="")
        for size in sample_sizes:
            time_ms = tc.compute_transfer_time_ms(size)
            print(f" {time_ms:>5.3f}", end="")
        print(" ms")

    print()
    print("  Key insight: NPU->GPU transfer for 8 KB takes ~0.12 ms (setup dominated).")
    print("  If moving to GPU saves only 0.05 ms of execution time, the transfer")
    print("  COSTS MORE than staying on NPU. This is why 'always use the fastest unit'")
    print("  is wrong — you must account for data movement.")
    print()


def print_key_insight(schedules: List[Schedule]):
    """Print the key takeaway from the scheduling analysis."""

    # Find specific strategies
    npu_only = next((s for s in schedules if "NPU" in s.name), None)
    greedy = next((s for s in schedules if "Greedy" in s.name), None)
    fused = next((s for s in schedules if "Fused" in s.name), None)
    transfer_aware = next((s for s in schedules if "Transfer-Aware" in s.name), None)

    print_separator()
    print("KEY INSIGHT: Why Heterogeneous Scheduling is Non-Trivial")
    print_separator()
    print()

    if npu_only and greedy:
        if npu_only.total_time_ms < greedy.total_time_ms:
            diff = greedy.total_time_ms - npu_only.total_time_ms
            print(f"  COUNTER-INTUITIVE RESULT: All-on-NPU ({npu_only.total_time_ms:.3f} ms)")
            print(f"  BEATS greedy best-unit ({greedy.total_time_ms:.3f} ms) by {diff:.3f} ms!")
            print()
            print(f"  The greedy scheduler picks the 'best' unit for each op individually,")
            print(f"  but it incurs {greedy.transfer_count} unit switches costing "
                  f"{greedy.total_transfer_overhead_ms:.3f} ms in transfers.")
            print(f"  Those transfers wipe out the execution time savings.")
        else:
            diff = npu_only.total_time_ms - greedy.total_time_ms
            print(f"  Greedy best-unit ({greedy.total_time_ms:.3f} ms) beats")
            print(f"  all-on-NPU ({npu_only.total_time_ms:.3f} ms) by {diff:.3f} ms.")
            print(f"  But note the {greedy.transfer_count} transfers adding "
                  f"{greedy.total_transfer_overhead_ms:.3f} ms overhead.")

    if fused:
        print()
        print(f"  BEST STRATEGY: {fused.name} at {fused.total_time_ms:.3f} ms")
        print(f"  By fusing consecutive ops into blocks and scheduling blocks as units,")
        print(f"  we minimize transfers ({fused.transfer_count} switches) while still")
        print(f"  using the best unit for each BLOCK of operations.")

    print()
    print("  IMPLICATIONS FOR QUALCOMM:")
    print("  1. The scheduling decision depends on operator type AND data transfer cost")
    print("  2. Sometimes running everything on NPU (even suboptimal ops) beats CPU-fallback")
    print("  3. Operator fusion is critical — it reduces both compute AND transfer overhead")
    print("  4. Benchmarking must measure the WHOLE pipeline, not individual operators")
    print("  5. The 'optimal' schedule changes with model architecture and sequence length")
    print()
    print("  The JD mentions 'optimize performance on multiple hardware accelerators")
    print("  (like CPU/GPU/NPU).' This simulation demonstrates WHY heterogeneous")
    print("  scheduling is non-trivial — and why systematic benchmarking is essential")
    print("  to validate scheduling decisions.")
    print()


# =============================================================================
# MAIN
# =============================================================================

def main():
    print()
    print_separator()
    print("  HETEROGENEOUS COMPUTE SCHEDULING: CPU / GPU / NPU")
    print("  Why 'just use the fastest unit' is wrong")
    print_separator()
    print()
    print("A mobile SoC has three distinct compute units, each with different")
    print("strengths. The NPU is 10-50x faster for quantized matmul, but moving")
    print("data between units has non-trivial cost. The scheduling problem is:")
    print("which unit runs which operator, considering execution time AND transfer cost?")
    print()

    # Setup
    operators = get_transformer_layer_operators()
    transfer_costs = get_transfer_costs()

    # Show operator profiles
    print_operator_profiles(operators)

    # Show transfer costs
    print_transfer_cost_analysis(operators, transfer_costs)

    # Run all scheduling strategies
    schedules: List[Schedule] = []

    # Strategy 1: All on one unit (for each unit)
    for unit_name in ["CPU", "GPU", "NPU"]:
        s = schedule_all_on_one_unit(operators, unit_name, transfer_costs)
        schedules.append(s)

    # Strategy 2: Greedy best-unit
    s = schedule_greedy_best_unit(operators, transfer_costs)
    schedules.append(s)

    # Strategy 3: Transfer-aware with lookahead
    s = schedule_transfer_aware(operators, transfer_costs, lookahead=3)
    schedules.append(s)

    # Strategy 4: Fused block scheduling
    s = schedule_fused_blocks(operators, transfer_costs)
    schedules.append(s)

    # Print comparison
    print_schedule_comparison(schedules)

    # Print detailed schedules for the most interesting strategies
    print_separator("-")
    print("DETAILED SCHEDULES")
    print_separator("-")

    # Show greedy (to see the transfer problem) and fused (to see the solution)
    for s in schedules:
        if "Greedy" in s.name or "Fused" in s.name or "NPU" in s.name:
            print_detailed_schedule(s)

    # Key insight
    print()
    print_key_insight(schedules)


if __name__ == "__main__":
    main()
