# 04 Benchmarking Framework

## Design Philosophy

This module implements a benchmarking framework for evaluating LLM inference on edge devices. It is the core deliverable described in the JD: "developing and maintaining benchmark harnesses" and "deciding key performance metrics."

### Separation of Measurement from Configuration

The framework separates three concerns that are often tangled in ad-hoc benchmarking scripts:

1. **What we measure** (`kpis.py`): Eight KPIs, each motivated by a specific hardware constraint. These are not arbitrary — each one answers a question an OEM engineer would ask before shipping a model on their device.

2. **How we measure** (`benchmark_harness.py`): The measurement engine handles warmup, synchronization, memory tracking, and FLOPS estimation. It works with any `nn.Module`, not just a specific model family.

3. **What hardware we target** (`configs/*.yaml`): Device profiles are data, not code. Swapping from Snapdragon 8 Elite to H100 is a config change, not a code change. This matters because Qualcomm supports dozens of SoC variants, each with different memory/compute/thermal profiles.

### Why Each KPI Was Chosen

Every KPI maps to a hardware constraint that determines whether a model can ship:

| KPI | Hardware Constraint | Why It Matters |
|-----|-------------------|----------------|
| Tokens/sec | Memory bandwidth | Users perceive < 5 tok/s as "slow" |
| TTFT | Compute throughput | < 500ms feels responsive |
| Peak Memory | DRAM capacity | Exceed budget = OS kills the process |
| tok/s/Watt | Thermal envelope | Determines battery drain during AI use |
| KV Cache Memory | DRAM capacity | Grows linearly with context — the silent OOM killer |
| Quality Score | N/A (pure software) | Quantization trades quality for speed; must track the trade-off |
| Bandwidth Utilization | Memory bandwidth | Tells us if we're near the hardware limit |
| Hybrid Latency | Network + compute | The future is split inference; must measure end-to-end |

### Connection to the Role

The Senior Staff Engineer role at Qualcomm requires:
- **Benchmark harness development**: `benchmark_harness.py` is a clean, extensible harness that can evaluate any model against any hardware profile.
- **KPI definition**: `kpis.py` proposes 8 metrics, each tied to a real hardware constraint on Snapdragon-class silicon.
- **Automation**: `report_generator.py` turns raw measurements into actionable reports — no manual formatting, no copy-paste errors.
- **Cross-hardware comparison**: The YAML config system makes it trivial to compare edge vs. datacenter, or Snapdragon 8 Elite vs. Snapdragon 7 Gen 3.

### Extensibility

Adding a new hardware target:
1. Create a new YAML file in `configs/`
2. Run the harness with the new config
3. The report generator handles the rest

Adding a new KPI:
1. Subclass `KPIBase` in `kpis.py`
2. Implement `measure()`
3. Register it in `KPIRegistry`
4. It automatically appears in reports

Adding a new model:
1. Wrap it in an `nn.Module` with `forward()`
2. Pass it to `BenchmarkHarness`
3. No changes to the framework code

## File Structure

```
04_benchmarking_framework/
  benchmark_harness.py    # Core measurement engine
  kpis.py                 # KPI definitions and registry
  report_generator.py     # Automated report generation
  configs/
    edge_config.yaml      # Snapdragon 8 Elite profile
    datacenter_config.yaml # H100 profile (for comparison)
```

## Running

Each script is independently runnable:

```bash
python benchmark_harness.py    # Benchmarks a demo transformer
python kpis.py                 # Demonstrates all 8 KPIs
python report_generator.py     # Generates a sample report
```

No dependencies beyond `torch`, `numpy`, `pyyaml`, and Python standard library.
