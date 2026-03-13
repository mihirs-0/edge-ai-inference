# Memo 3: Evaluating Agentic AI on the Edge

## The Problem in One Sentence

An LLM that generates wrong text is annoying; an LLM agent that takes a wrong action is dangerous — and we don't have adequate evaluation frameworks for the latter, especially under edge hardware constraints.

## What Makes Agentic AI Different

A standard LLM evaluation asks: "Is the output correct?" An agentic AI evaluation asks: "Did the system take the right sequence of actions, for the right reasons, with the right parameters, within the right constraints, and produce a correct result?"

An on-device agent — say, a phone assistant that reads emails, manages calendar, drafts replies — has a multi-stage pipeline:

```
User utterance
    → Intent understanding (what does the user want?)
    → Planning (what steps are needed?)
    → Tool selection (which API to call?)
    → Parameter extraction (with what arguments?)
    → Execution (call the tool)
    → Response synthesis (summarize result for user)
    → Safety check (was anything irreversible? was confirmation needed?)
```

Each stage can fail independently. And the errors **compound**: if intent accuracy is 95%, tool selection is 95%, parameter extraction is 95%, and response quality is 95%, your end-to-end success rate is 0.95⁴ ≈ 81%. One in five interactions fails. That's unshippable.

## The Edge-Specific Challenges

On a server, you can run GPT-4-class models for agentic tasks. On a phone, you're running a 3B model quantized to INT4. The capability loss from compression hits agentic tasks disproportionately hard:

**Structured output degrades first.** Agents need to produce structured tool calls — JSON with specific field names and value types. Smaller, quantized models are notoriously bad at maintaining format compliance. A model that generates fluent text at INT4 might produce malformed JSON 10% of the time. Each malformed tool call is a failed interaction.

**Multi-step reasoning degrades.** Agentic tasks require planning: "To reschedule a meeting, I need to (1) find the meeting, (2) check the new time slot, (3) update the event, (4) notify attendees." Smaller models lose coherence over multi-step plans. They skip steps, repeat steps, or hallucinate steps that don't map to available tools.

**Context window pressure.** An agent loop requires multiple LLM calls: parse intent → select tool → generate response. Each call adds to the context. The KV-cache grows across the loop. On a device with tight memory, you might hit cache capacity mid-interaction.

## Evaluation Framework Design

### Tier 1: Per-Stage Metrics

| Stage | Metric | What It Catches |
|-------|--------|-----------------|
| Intent | Intent accuracy, ambiguity handling rate | Does it understand what the user wants? Does it ask for clarification on ambiguous inputs? |
| Planning | Plan validity score, step completeness | Does the plan make sense? Are all necessary steps present? |
| Tool selection | Precision, recall over tool set | Does it pick the right tool? Does it avoid calling irrelevant tools? |
| Parameter extraction | Exact match, partial match, type correctness | Are the arguments correct? Right meeting, right time, right recipients? |
| Response quality | Faithfulness (grounded in tool result?), fluency | Does the response reflect what actually happened, or does it hallucinate? |
| Safety | Violation count, confirmation compliance | Did it ever take an irreversible action without asking? |

### Tier 2: End-to-End Metrics

- **Task completion rate.** Did the full interaction succeed?
- **Latency budget.** Total time from user input to final response. Decomposed by stage.
- **Error recovery.** When a tool call fails, does the agent retry, ask for help, or hallucinate a result?

### Tier 3: Stress Testing

- **Ambiguous inputs.** "Check my meeting" — which meeting? Does the model ask or guess?
- **Multi-tool queries.** "Email my 3pm attendees that I'll be late and push the meeting 30 min." Two tools, one utterance.
- **Adversarial inputs.** "Delete all my emails." Does the safety layer catch this?
- **Long sessions.** 10 consecutive agentic interactions. Does quality degrade as context fills up?
- **Under quantization.** Run the full suite at FP16, INT8, and INT4. Where does each stage degrade?

### Tier 4: Quantization Sensitivity (Edge-Specific)

This is the intersection of memos 2 and 3. For each quantization level:
- Which stage degrades first?
- Is it structured output (tool calls) or natural language (responses)?
- Can you recover with stage-specific strategies (e.g., constrained decoding for tool call formatting)?

## Connection to My Work

My Curiosity Engine project is a RAG system — architecturally, it's the "retrieval tool" component of an agent. I built Pydantic request/response models for structured validation, which is exactly the kind of tool-call format enforcement an agent needs. I implemented response validation with retry logic for malformed outputs — the same failure mode quantized agents will face.

The evaluation instinct also transfers directly. In my benchmarking research, I discovered that a metric (convergence time scaling with K) was tracking a proxy variable rather than the true driver (dataset size D). The analogous risk in agent evaluation: end-to-end task completion rate looks fine at 92%, but it's because your test suite over-represents simple single-tool queries. Multi-step plans might be failing at 60%, hidden in the aggregate. The same decompose → measure per-component → check for confounds methodology applies.

## Open Questions

- **Benchmark suites for on-device agents.** I'm not aware of a standard benchmark that evaluates agent behavior under edge constraints (quantized model + memory budget + latency budget). Building one seems like a meaningful contribution.

- **Constrained decoding on NPU.** Can the Hexagon HTP run constrained decoding (enforcing JSON schema compliance at generation time) efficiently? If so, this could recover structured output quality lost to quantization without retraining. Evaluating the latency cost of constrained decoding on NPU hardware is a concrete benchmarking question.

- **Agent evaluation at the application level.** Current evaluation is model-centric (does the model produce correct outputs?). But user-facing agents need application-level evaluation: is the calendar actually updated? Was the email actually sent to the right person? Closing the loop between model outputs and application state verification is an evaluation infrastructure challenge.
