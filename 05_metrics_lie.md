# Memo 5: Lessons from Benchmarking — When Your Metrics Lie

## The Problem in One Sentence

A well-designed evaluation framework can produce clean, reproducible, internally consistent results that are systematically wrong — and recognizing this failure mode is the most important skill a benchmarking engineer can have.

## What Happened

I built a benchmarking framework to study how transformer models converge on a controlled task. The task was designed to isolate a specific phenomenon: the model has all the information it needs to solve the problem, but convergence is slower than expected. The question was: what drives the slowdown?

The framework had all the right engineering:
- Deterministic seeding across PyTorch, NumPy, and CUDA
- Structured JSON logging with full hyperparameter snapshots
- Automated metric aggregation across experiment configurations
- Checkpointing with resume capability
- GPU experiment orchestration across cloud instances

I defined three KPIs:
1. **Excess loss:** gap between current loss and the information-theoretic floor
2. **Gradient norm dynamics:** detecting when the model transitions out of a plateau
3. **Convergence latency (τ):** steps to reach a threshold loss, as a function of a task difficulty parameter K

The result was clean. Convergence latency scaled as τ ∝ K^1.3. The fit was good. The result was reproducible. I had multiple runs confirming it.

**The result was wrong.**

## How I Found the Problem

The clue came from a Hessian analysis. I computed the eigenvalue spectrum of the loss Hessian during the plateau phase and found that the model was sitting at a saddle point with gradient cancellation — different training examples were pushing the gradient in opposing directions, resulting in near-zero net gradient despite high per-example gradients.

This was interesting, but it also made me suspicious. If the mechanism was gradient cancellation, then the convergence barrier should depend on how many training examples are pushing in each direction — which is a property of the **dataset**, not the task. In my experimental design, dataset size D was set proportional to K (specifically D = 1000K). This meant K and D were perfectly confounded. My metric couldn't distinguish whether K or D was the true driver.

I designed a deconfounding experiment: a sweep where K and D varied independently. The results were unambiguous. Convergence latency scaled with D, not K. The apparent K^1.3 law was an artifact of the confound.

## What This Teaches About Evaluation

This experience generalized into a principle I now apply to any evaluation problem:

**A metric is only as good as the experimental design behind it.**

It's not enough for the metric to be well-defined, reproducible, and computed correctly. You also need to ask: **what else could explain this number?**

In the context of edge AI evaluation, this principle manifests in several ways:

### Example 1: Benchmark overfitting

A model scores 92% on a benchmark after quantization. Only 1% drop from float. Ship it?

Not so fast. Is the benchmark representative of real-world inputs? If the benchmark over-represents easy queries (short, single-topic, unambiguous), the 92% might mask a 75% on hard queries (long-context, multi-step, ambiguous). The confound: benchmark difficulty distribution vs. real-world difficulty distribution.

**Diagnostic:** Stratify the benchmark by difficulty. Report per-stratum accuracy. If the easy stratum is 98% and the hard stratum is 72%, the aggregate 92% is misleading.

### Example 2: Latency benchmarks under ideal conditions

A model achieves 30 tokens/sec on-device. Meets the product requirement.

But the benchmark ran with the phone at room temperature, no other apps running, fresh boot, battery at 100%. Real users have 47 apps in background, battery at 30%, phone in their warm pocket. Thermal throttling kicks in. Actual sustained throughput is 18 tokens/sec.

**Diagnostic:** Benchmark under realistic thermal and memory pressure conditions. Report sustained throughput, not peak. Include p95 and p99 latency, not just median.

### Example 3: Aggregate metrics hiding per-task collapse

This is Memo 2's Failure Mode 2 again — overall accuracy looks fine, but a specific capability collapses. The confound: task mixture in the benchmark. If math is 5% of the test suite, a 50% math regression contributes only 2.5% to the aggregate, which gets lost in noise.

**Diagnostic:** Always report per-task metrics alongside aggregates. Set regression thresholds per-task, not just overall.

## The General Principle

Every evaluation result is the answer to an implicit question. The metric you compute is the answer. The experimental design defines the question. If the question is wrong — because of confounds, unrepresentative data, unrealistic conditions — then a correct answer to the wrong question is worse than no answer at all, because it creates false confidence.

The skill I developed through this research experience is the habit of asking: **"What question is this metric actually answering, and is that the question I think I'm asking?"** That habit is more valuable than knowing any specific tool or framework, because it applies to every evaluation problem regardless of domain.

## Application to This Role

If I were building evaluation frameworks for Qualcomm's edge AI stack, I would apply this principle at every stage:

- Before trusting quantization simulation: what are the conditions under which simulation diverges from hardware? (Memo 4)
- Before trusting accuracy benchmarks: are the benchmarks representative of the target use case, and are they stratified enough to catch per-task regressions? (Memo 2)
- Before trusting latency numbers: were they measured under realistic device conditions? (Memo 1)
- Before trusting agentic AI evaluations: are the test cases covering multi-step plans and edge cases, or just simple single-tool queries? (Memo 3)

The thread connecting all of this: **evaluation is not measurement. Measurement is mechanical. Evaluation requires judgment about whether the measurement is answering the right question.**
