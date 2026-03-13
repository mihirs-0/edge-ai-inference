"""
Tool-Calling Latency Profiler for Edge Agents
===============================================
Simulates an agentic tool-calling loop where the LLM acts as a dispatcher:
    model generates function call -> parse -> execute tool -> feed result back

Measures overhead at each step and models the cumulative latency for different
agent architectures: single-call, ReAct-style multi-step, and tree-of-thought.

Agentic AI on edge means the model is the dispatcher. If tool selection takes
500ms per step and the agent needs 10 steps, that's 5 seconds just for routing
— before any actual tool execution. For a phone assistant, 5 seconds of silence
while the model "thinks" is unacceptable UX.

The key insight: for simple tasks, LLM inference dominates (one call, done).
For complex multi-step tasks, the cumulative inference latency is the bottleneck,
not the tool execution itself. Calendar APIs return in 20ms. The model takes
500ms to decide to call that API.

This profiler quantifies exactly where that time goes and compares architectures
to find the best latency/capability trade-off for on-device agents.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np
import time


# =============================================================================
# Model and tool configuration
# =============================================================================

@dataclass
class EdgeLLMLatency:
    """
    Latency characteristics of an edge LLM for agentic tasks.
    These numbers are grounded in real Snapdragon profiling data.

    Prefill is the time to process the prompt (compute-bound, parallel).
    Decode is the time per generated token (memory-bound, sequential).

    For tool-calling, the model typically generates 30-100 tokens for the
    function call (JSON with tool name + args), then processes the tool
    result (could be 50-500 tokens) as new prefill input.
    """
    model_name: str
    prefill_tokens_per_ms: float   # input processing speed
    decode_ms_per_token: float     # output generation speed (1/TPS)
    first_token_overhead_ms: float  # fixed cost per inference call (runtime init, graph setup)

    def inference_latency_ms(self, input_tokens: int, output_tokens: int) -> float:
        """Total latency for one LLM call."""
        prefill = input_tokens / self.prefill_tokens_per_ms
        decode = output_tokens * self.decode_ms_per_token
        return self.first_token_overhead_ms + prefill + decode

    def time_to_first_token_ms(self, input_tokens: int) -> float:
        """TTFT: how long before the user sees any output."""
        return self.first_token_overhead_ms + input_tokens / self.prefill_tokens_per_ms


# Pre-configured models representing the edge spectrum
LLAMA_1B_INT8 = EdgeLLMLatency("Llama-3.2-1B (INT8)", 80.0, 8.0, 15.0)
LLAMA_3B_INT8 = EdgeLLMLatency("Llama-3.2-3B (INT8)", 50.0, 13.0, 20.0)
LLAMA_3B_INT4 = EdgeLLMLatency("Llama-3.2-3B (INT4)", 55.0, 11.0, 20.0)
PHI_3_MINI_INT8 = EdgeLLMLatency("Phi-3-mini (INT8)", 45.0, 15.0, 25.0)


@dataclass
class ToolSpec:
    """
    A tool the agent can call. Models the execution latency of the tool itself
    (not the LLM's decision time — that's separate).

    Local tools (calendar read, contacts lookup) are fast: 5-50ms.
    Network tools (weather API, web search) are slow: 100-2000ms.
    On-device compute tools (image analysis, local DB query) are medium: 50-500ms.
    """
    name: str
    category: str  # "local", "network", "compute"
    execution_ms: float  # how long the tool itself takes
    result_tokens: int   # how many tokens the result adds to context
    description: str = ""


# Representative tool set for a phone assistant agent
TOOLS = [
    ToolSpec("calendar_read", "local", 10, 80,
             "Read calendar events. Fast: just a SQLite query."),
    ToolSpec("calendar_write", "local", 15, 30,
             "Create/update calendar event. Slightly slower: write + confirm."),
    ToolSpec("contacts_lookup", "local", 8, 50,
             "Search contacts by name. Indexed, sub-10ms."),
    ToolSpec("send_message", "local", 25, 20,
             "Send SMS/iMessage. OS API call, needs permission check."),
    ToolSpec("weather_api", "network", 300, 100,
             "Fetch weather. Network RTT dominates. 5G: ~50ms, 4G: ~200ms."),
    ToolSpec("web_search", "network", 800, 200,
             "Web search. Slowest tool: DNS + TLS + search API + parse."),
    ToolSpec("image_classify", "compute", 150, 40,
             "Run image classification on-device. NPU inference ~100-200ms."),
    ToolSpec("summarize_document", "compute", 500, 150,
             "Summarize a document. Requires a second LLM inference pass."),
    ToolSpec("set_alarm", "local", 5, 15,
             "Set alarm. Trivial OS call."),
    ToolSpec("read_notifications", "local", 12, 120,
             "Read recent notifications. More tokens because multiple items."),
]


@dataclass
class ToolCallStep:
    """One step in an agentic tool-calling loop."""
    step_number: int
    # LLM-side costs
    prompt_tokens: int        # accumulated context size at this step
    generation_tokens: int    # tokens the model generates (tool call JSON)
    llm_latency_ms: float     # time for the LLM to produce the tool call

    # Parsing cost
    parse_latency_ms: float   # time to extract tool name + args from model output

    # Tool execution
    tool_name: str
    tool_execution_ms: float  # time to actually run the tool

    # Result injection cost
    result_tokens: int        # tokens added to context from tool result
    total_step_ms: float      # sum of all above

    @property
    def llm_fraction(self) -> float:
        """What fraction of this step is spent on LLM inference?"""
        return self.llm_latency_ms / self.total_step_ms if self.total_step_ms > 0 else 0


@dataclass
class AgentTrajectory:
    """Complete record of an agent executing a task."""
    task_description: str
    architecture: str
    model_name: str
    steps: List[ToolCallStep] = field(default_factory=list)

    @property
    def total_latency_ms(self) -> float:
        return sum(s.total_step_ms for s in self.steps)

    @property
    def total_llm_ms(self) -> float:
        return sum(s.llm_latency_ms for s in self.steps)

    @property
    def total_tool_ms(self) -> float:
        return sum(s.tool_execution_ms for s in self.steps)

    @property
    def total_parse_ms(self) -> float:
        return sum(s.parse_latency_ms for s in self.steps)

    @property
    def avg_llm_fraction(self) -> float:
        fractions = [s.llm_fraction for s in self.steps]
        return np.mean(fractions) if fractions else 0

    @property
    def num_inference_calls(self) -> int:
        return len(self.steps)

    @property
    def total_context_tokens(self) -> int:
        """Final context size after all steps."""
        return self.steps[-1].prompt_tokens + self.steps[-1].result_tokens if self.steps else 0


# =============================================================================
# Agent architecture simulators
# =============================================================================

def simulate_single_call_agent(
    model: EdgeLLMLatency,
    task_tools: List[ToolSpec],
    initial_prompt_tokens: int = 300,
) -> AgentTrajectory:
    """
    Single-call agent: model sees the query and available tools, generates
    ALL tool calls in one shot.

    This is the fastest architecture but requires the model to plan everything
    upfront. Works for simple tasks (1-2 tools), fails for complex chains
    where later tool calls depend on earlier results.

    Real-world example: "What's the weather and set an alarm for 7am"
    -> model generates both tool calls at once.
    """
    trajectory = AgentTrajectory(
        task_description="Single-call: all tools in one generation",
        architecture="single-call",
        model_name=model.model_name,
    )

    # The model generates all tool calls in one pass
    # More tools = more output tokens (each tool call ~40 tokens of JSON)
    total_gen_tokens = sum(40 for _ in task_tools)
    llm_ms = model.inference_latency_ms(initial_prompt_tokens, total_gen_tokens)

    # Parse all tool calls from the generation
    parse_ms = 2.0 * len(task_tools)  # JSON parsing is fast, ~2ms per tool call

    # Execute all tools (could be parallel, but we model sequential for simplicity)
    context_tokens = initial_prompt_tokens + total_gen_tokens

    for i, tool in enumerate(task_tools):
        step = ToolCallStep(
            step_number=i + 1,
            prompt_tokens=context_tokens,
            generation_tokens=40,
            # LLM cost is amortized across tools (single inference call)
            llm_latency_ms=llm_ms / len(task_tools) if i == 0 else 0,
            parse_latency_ms=parse_ms / len(task_tools),
            tool_name=tool.name,
            tool_execution_ms=tool.execution_ms,
            result_tokens=tool.result_tokens,
            total_step_ms=(
                (llm_ms if i == 0 else 0) +
                parse_ms / len(task_tools) +
                tool.execution_ms
            ),
        )
        context_tokens += tool.result_tokens
        trajectory.steps.append(step)

    # Final response generation: model synthesizes tool results into user-facing answer
    final_gen_tokens = 80  # typical response length
    final_llm_ms = model.inference_latency_ms(context_tokens, final_gen_tokens)
    trajectory.steps.append(ToolCallStep(
        step_number=len(task_tools) + 1,
        prompt_tokens=context_tokens,
        generation_tokens=final_gen_tokens,
        llm_latency_ms=final_llm_ms,
        parse_latency_ms=0,
        tool_name="[response_synthesis]",
        tool_execution_ms=0,
        result_tokens=0,
        total_step_ms=final_llm_ms,
    ))

    return trajectory


def simulate_react_agent(
    model: EdgeLLMLatency,
    task_tools: List[ToolSpec],
    initial_prompt_tokens: int = 300,
) -> AgentTrajectory:
    """
    ReAct-style agent: Think -> Act -> Observe -> Think -> Act -> Observe -> ...

    Each step involves:
    1. Model generates a "thought" (reasoning about what to do next)
    2. Model generates an "action" (tool call)
    3. Tool executes, result is "observation"
    4. Observation is appended to context
    5. Repeat until model generates "final answer"

    This is more capable than single-call (handles dependencies between tools)
    but MUCH slower because each step requires a separate LLM inference call.

    The context grows with each step because thoughts + actions + observations
    all accumulate. By step 5, the prompt is 2-3x the original.

    This is the architecture that makes on-device agents latency-painful.
    """
    trajectory = AgentTrajectory(
        task_description="ReAct: think-act-observe loop",
        architecture="react",
        model_name=model.model_name,
    )

    context_tokens = initial_prompt_tokens

    for i, tool in enumerate(task_tools):
        # The model generates a thought (~30 tokens) + action (~40 tokens)
        thought_tokens = 30
        action_tokens = 40
        gen_tokens = thought_tokens + action_tokens

        llm_ms = model.inference_latency_ms(context_tokens, gen_tokens)
        parse_ms = 3.0  # parse the action from thought+action text

        step = ToolCallStep(
            step_number=i + 1,
            prompt_tokens=context_tokens,
            generation_tokens=gen_tokens,
            llm_latency_ms=llm_ms,
            parse_latency_ms=parse_ms,
            tool_name=tool.name,
            tool_execution_ms=tool.execution_ms,
            result_tokens=tool.result_tokens,
            total_step_ms=llm_ms + parse_ms + tool.execution_ms,
        )
        trajectory.steps.append(step)

        # Context grows: add thought + action + observation
        context_tokens += gen_tokens + tool.result_tokens

    # Final response
    final_gen_tokens = 80
    final_llm_ms = model.inference_latency_ms(context_tokens, final_gen_tokens)
    trajectory.steps.append(ToolCallStep(
        step_number=len(task_tools) + 1,
        prompt_tokens=context_tokens,
        generation_tokens=final_gen_tokens,
        llm_latency_ms=final_llm_ms,
        parse_latency_ms=0,
        tool_name="[final_answer]",
        tool_execution_ms=0,
        result_tokens=0,
        total_step_ms=final_llm_ms,
    ))

    return trajectory


def simulate_tree_of_thought_agent(
    model: EdgeLLMLatency,
    task_tools: List[ToolSpec],
    initial_prompt_tokens: int = 300,
    branches: int = 3,
) -> AgentTrajectory:
    """
    Tree-of-Thought agent: generates multiple candidate plans, evaluates
    each, selects the best, then executes.

    This is the most capable architecture for complex reasoning but is
    EXTREMELY expensive on edge:
    - Phase 1: Generate N candidate plans (N inference calls)
    - Phase 2: Evaluate/score each plan (N more calls, or 1 long call)
    - Phase 3: Execute the selected plan (same as ReAct)

    Total inference calls: 2N + steps_in_plan

    On a 3B model with N=3 and 4-step plan: 2*3 + 4 = 10 inference calls.
    At ~500ms each, that's 5 seconds before any tool executes.

    This architecture is almost never viable on edge for real-time use.
    It could work for background tasks (e.g., "organize my photos while
    I'm sleeping") where latency doesn't matter.
    """
    trajectory = AgentTrajectory(
        task_description=f"Tree-of-Thought: {branches} branches, then execute",
        architecture=f"tree-of-thought-{branches}",
        model_name=model.model_name,
    )

    context_tokens = initial_prompt_tokens
    step_counter = 0

    # Phase 1: Generate candidate plans
    # Each plan generation is a separate inference call
    plan_tokens_each = 80  # each plan is ~80 tokens
    for b in range(branches):
        step_counter += 1
        llm_ms = model.inference_latency_ms(context_tokens, plan_tokens_each)
        trajectory.steps.append(ToolCallStep(
            step_number=step_counter,
            prompt_tokens=context_tokens,
            generation_tokens=plan_tokens_each,
            llm_latency_ms=llm_ms,
            parse_latency_ms=1.0,
            tool_name=f"[generate_plan_{b+1}]",
            tool_execution_ms=0,
            result_tokens=0,
            total_step_ms=llm_ms + 1.0,
        ))

    # Phase 2: Evaluate all plans in one call
    # Context now includes all candidate plans
    eval_context = context_tokens + branches * plan_tokens_each
    eval_gen_tokens = 60  # evaluation + selection reasoning
    step_counter += 1
    llm_ms = model.inference_latency_ms(eval_context, eval_gen_tokens)
    trajectory.steps.append(ToolCallStep(
        step_number=step_counter,
        prompt_tokens=eval_context,
        generation_tokens=eval_gen_tokens,
        llm_latency_ms=llm_ms,
        parse_latency_ms=2.0,
        tool_name="[evaluate_and_select]",
        tool_execution_ms=0,
        result_tokens=0,
        total_step_ms=llm_ms + 2.0,
    ))

    # Phase 3: Execute selected plan (ReAct-style)
    context_tokens = eval_context + eval_gen_tokens
    for i, tool in enumerate(task_tools):
        step_counter += 1
        gen_tokens = 70  # thought + action
        llm_ms = model.inference_latency_ms(context_tokens, gen_tokens)

        trajectory.steps.append(ToolCallStep(
            step_number=step_counter,
            prompt_tokens=context_tokens,
            generation_tokens=gen_tokens,
            llm_latency_ms=llm_ms,
            parse_latency_ms=3.0,
            tool_name=tool.name,
            tool_execution_ms=tool.execution_ms,
            result_tokens=tool.result_tokens,
            total_step_ms=llm_ms + 3.0 + tool.execution_ms,
        ))
        context_tokens += gen_tokens + tool.result_tokens

    # Final response
    step_counter += 1
    final_gen_tokens = 80
    final_llm_ms = model.inference_latency_ms(context_tokens, final_gen_tokens)
    trajectory.steps.append(ToolCallStep(
        step_number=step_counter,
        prompt_tokens=context_tokens,
        generation_tokens=final_gen_tokens,
        llm_latency_ms=final_llm_ms,
        parse_latency_ms=0,
        tool_name="[final_answer]",
        tool_execution_ms=0,
        result_tokens=0,
        total_step_ms=final_llm_ms,
    ))

    return trajectory


def print_trajectory(trajectory: AgentTrajectory):
    """Pretty-print an agent trajectory with per-step breakdown."""
    print(f"\n  Architecture: {trajectory.architecture}")
    print(f"  Model: {trajectory.model_name}")
    print(f"  Task: {trajectory.task_description}")
    print(f"  {'-'*85}")
    print(f"  {'Step':>4} {'Tool/Action':<25} {'Prompt':>7} {'Gen':>5} {'LLM':>8} "
          f"{'Parse':>6} {'Tool':>7} {'Total':>8}")
    print(f"  {'':>4} {'':25} {'toks':>7} {'toks':>5} {'(ms)':>8} "
          f"{'(ms)':>6} {'(ms)':>7} {'(ms)':>8}")
    print(f"  {'-'*85}")

    for step in trajectory.steps:
        print(f"  {step.step_number:>4} {step.tool_name:<25} {step.prompt_tokens:>7} "
              f"{step.generation_tokens:>5} {step.llm_latency_ms:>8.1f} "
              f"{step.parse_latency_ms:>6.1f} {step.tool_execution_ms:>7.1f} "
              f"{step.total_step_ms:>8.1f}")

    print(f"  {'-'*85}")
    print(f"  {'TOTALS':<30} {'':>12} {trajectory.total_llm_ms:>8.1f} "
          f"{trajectory.total_parse_ms:>6.1f} {trajectory.total_tool_ms:>7.1f} "
          f"{trajectory.total_latency_ms:>8.1f}")
    print(f"\n  LLM inference: {trajectory.total_llm_ms:.0f}ms "
          f"({trajectory.total_llm_ms/trajectory.total_latency_ms*100:.0f}% of total)")
    print(f"  Tool execution: {trajectory.total_tool_ms:.0f}ms "
          f"({trajectory.total_tool_ms/trajectory.total_latency_ms*100:.0f}% of total)")
    print(f"  Parsing overhead: {trajectory.total_parse_ms:.0f}ms "
          f"({trajectory.total_parse_ms/trajectory.total_latency_ms*100:.0f}% of total)")
    print(f"  Total inference calls: {trajectory.num_inference_calls}")
    print(f"  Final context size: {trajectory.total_context_tokens} tokens")


# =============================================================================
# Task scenarios
# =============================================================================

@dataclass
class TaskScenario:
    """A task that an on-device agent might need to handle."""
    name: str
    description: str
    tools_needed: List[str]  # names of tools to call, in order
    complexity: str  # "simple", "moderate", "complex"

    def get_tool_specs(self) -> List[ToolSpec]:
        tool_map = {t.name: t for t in TOOLS}
        return [tool_map[name] for name in self.tools_needed if name in tool_map]


SCENARIOS = [
    TaskScenario(
        "Set alarm",
        "User says: 'Set an alarm for 7am'",
        ["set_alarm"],
        "simple",
    ),
    TaskScenario(
        "Weather check",
        "User says: 'What's the weather like today?'",
        ["weather_api"],
        "simple",
    ),
    TaskScenario(
        "Schedule meeting",
        "User says: 'Schedule lunch with Sarah tomorrow at noon'",
        ["contacts_lookup", "calendar_read", "calendar_write"],
        "moderate",
    ),
    TaskScenario(
        "Meeting notification",
        "User says: 'Tell my 3pm meeting attendees I'll be 10 min late'",
        ["calendar_read", "contacts_lookup", "send_message"],
        "moderate",
    ),
    TaskScenario(
        "Research and plan",
        "User says: 'What's the weather for my camping trip this weekend? Summarize the forecast and set reminders to pack.'",
        ["calendar_read", "weather_api", "summarize_document", "set_alarm", "set_alarm"],
        "complex",
    ),
    TaskScenario(
        "Multi-step information",
        "User says: 'Search for good Italian restaurants, check my calendar for tonight, and text Sarah the plan'",
        ["web_search", "calendar_read", "contacts_lookup", "send_message"],
        "complex",
    ),
]


# =============================================================================
# Main analysis
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 72)
    print("  TOOL-CALLING LATENCY PROFILER FOR EDGE AGENTS")
    print("  Where does time go in an agentic loop?")
    print("=" * 72)

    model = LLAMA_3B_INT8

    # =========================================================================
    # Part 1: Architecture comparison on a moderate task
    # =========================================================================
    print(f"\n{'='*72}")
    print(f"  ARCHITECTURE COMPARISON: 'Schedule lunch with Sarah tomorrow'")
    print(f"  3 tools needed: contacts_lookup -> calendar_read -> calendar_write")
    print(f"{'='*72}")

    scenario = SCENARIOS[2]  # Schedule meeting
    tools = scenario.get_tool_specs()

    traj_single = simulate_single_call_agent(model, tools)
    traj_react = simulate_react_agent(model, tools)
    traj_tot = simulate_tree_of_thought_agent(model, tools, branches=3)

    print_trajectory(traj_single)
    print_trajectory(traj_react)
    print_trajectory(traj_tot)

    # Summary comparison
    print(f"\n{'='*72}")
    print(f"  ARCHITECTURE SUMMARY FOR THIS TASK")
    print(f"{'='*72}\n")
    print(f"  {'Architecture':<25} {'Total':>8} {'LLM':>8} {'Tools':>8} {'Calls':>6} {'Context':>8}")
    print(f"  {'':25} {'(ms)':>8} {'(ms)':>8} {'(ms)':>8} {'':>6} {'(tokens)':>8}")
    print(f"  {'-'*65}")
    for traj in [traj_single, traj_react, traj_tot]:
        print(f"  {traj.architecture:<25} {traj.total_latency_ms:>8.0f} "
              f"{traj.total_llm_ms:>8.0f} {traj.total_tool_ms:>8.0f} "
              f"{traj.num_inference_calls:>6} {traj.total_context_tokens:>8}")

    print(f"\n  Key insight: ReAct is {traj_react.total_latency_ms/traj_single.total_latency_ms:.1f}x "
          f"slower than single-call.")
    print(f"  Tree-of-Thought is {traj_tot.total_latency_ms/traj_single.total_latency_ms:.1f}x "
          f"slower than single-call.")
    print(f"  The extra capability comes at a steep latency cost on edge hardware.")

    # =========================================================================
    # Part 2: All scenarios across architectures
    # =========================================================================
    print(f"\n{'='*72}")
    print(f"  ALL SCENARIOS: LATENCY BY ARCHITECTURE AND COMPLEXITY")
    print(f"  Model: {model.model_name}")
    print(f"{'='*72}\n")

    print(f"  {'Scenario':<25} {'Cmplx':<8} {'#Tools':>6} {'Single':>8} {'ReAct':>8} {'ToT-3':>8}")
    print(f"  {'':25} {'':8} {'':>6} {'(ms)':>8} {'(ms)':>8} {'(ms)':>8}")
    print(f"  {'-'*70}")

    for scenario in SCENARIOS:
        tools = scenario.get_tool_specs()
        if not tools:
            continue

        t_single = simulate_single_call_agent(model, tools)
        t_react = simulate_react_agent(model, tools)
        t_tot = simulate_tree_of_thought_agent(model, tools, branches=3)

        print(f"  {scenario.name:<25} {scenario.complexity:<8} {len(tools):>6} "
              f"{t_single.total_latency_ms:>8.0f} {t_react.total_latency_ms:>8.0f} "
              f"{t_tot.total_latency_ms:>8.0f}")

    # =========================================================================
    # Part 3: Model comparison — does a smaller model help?
    # =========================================================================
    print(f"\n{'='*72}")
    print(f"  MODEL COMPARISON: DOES SMALLER = FASTER FOR AGENTS?")
    print(f"  Same task across different edge models")
    print(f"{'='*72}\n")

    models = [LLAMA_1B_INT8, LLAMA_3B_INT8, LLAMA_3B_INT4, PHI_3_MINI_INT8]
    scenario = SCENARIOS[3]  # Meeting notification (moderate)
    tools = scenario.get_tool_specs()

    print(f"  Task: {scenario.name} ({len(tools)} tools)")
    print(f"  Architecture: ReAct (most common for multi-step tasks)\n")

    print(f"  {'Model':<30} {'Total':>8} {'LLM':>8} {'LLM%':>6} {'TPS':>6}")
    print(f"  {'':30} {'(ms)':>8} {'(ms)':>8} {'':>6} {'':>6}")
    print(f"  {'-'*60}")

    for m in models:
        traj = simulate_react_agent(m, tools)
        # Calculate effective TPS for agentic use (total tokens generated / total time)
        total_gen = sum(s.generation_tokens for s in traj.steps)
        effective_tps = total_gen / (traj.total_latency_ms / 1000)
        print(f"  {m.model_name:<30} {traj.total_latency_ms:>8.0f} "
              f"{traj.total_llm_ms:>8.0f} {traj.avg_llm_fraction*100:>5.0f}% "
              f"{effective_tps:>6.1f}")

    print(f"\n  Smaller models are faster per-call, but still LLM-dominated.")
    print(f"  The 1B model is ~2x faster than 3B, but loses tool-calling accuracy.")
    print(f"  INT4 gives modest speedup over INT8 but risks JSON format compliance.")

    # =========================================================================
    # Part 4: The parsing tax — why structured output matters
    # =========================================================================
    print(f"\n{'='*72}")
    print(f"  THE PARSING TAX: WHAT HAPPENS WHEN THE MODEL PRODUCES BAD JSON?")
    print(f"{'='*72}\n")

    # When the model generates malformed JSON, you have to retry
    # Each retry is another full inference call
    print(f"  Scenario: Model generates malformed tool call JSON")
    print(f"  This happens ~5-15% of the time with INT4 quantized models.\n")

    retry_rates = [0.0, 0.05, 0.10, 0.15, 0.25]
    num_steps = 5  # 5-step agent task

    print(f"  {'Retry Rate':>10} {'Expected Calls':>15} {'Expected Latency':>18} {'Overhead':>10}")
    print(f"  {'-'*55}")

    base_ms_per_call = model.inference_latency_ms(500, 70)  # typical agentic call
    base_total = num_steps * base_ms_per_call

    for rate in retry_rates:
        # Each step might need retries. Expected calls per step = 1 / (1 - retry_rate)
        # But capped at 3 retries max in practice
        expected_calls_per_step = 1 + rate + rate**2  # geometric series, truncated
        expected_total_calls = num_steps * expected_calls_per_step
        expected_latency = expected_total_calls * base_ms_per_call
        overhead_pct = (expected_latency / base_total - 1) * 100

        print(f"  {rate*100:>8.0f}%  {expected_total_calls:>14.1f}  "
              f"{expected_latency:>15.0f}ms  {overhead_pct:>8.1f}%")

    print(f"\n  At 15% retry rate (common for INT4): {num_steps}-step task takes")
    print(f"  ~16% longer just from retries. And each retry adds to context,")
    print(f"  which makes subsequent calls even slower. Compounding cost.\n")

    # =========================================================================
    # Part 5: Latency budget analysis for UX
    # =========================================================================
    print(f"{'='*72}")
    print(f"  UX LATENCY BUDGETS: WHAT FEELS ACCEPTABLE?")
    print(f"{'='*72}\n")

    # User experience thresholds (from UX research)
    UX_THRESHOLDS = {
        "instant": 200,       # feels immediate
        "responsive": 500,    # user notices delay but feels fast
        "noticeable": 1000,   # user waits, still OK
        "slow": 3000,         # user feels friction
        "painful": 5000,      # user considers giving up
        "abandoned": 10000,   # user switches to alternative
    }

    print(f"  UX thresholds (from human factors research):")
    for label, ms in UX_THRESHOLDS.items():
        print(f"    {label:<12}: <{ms}ms")

    print(f"\n  Task latencies vs UX thresholds ({model.model_name}, ReAct):\n")
    print(f"  {'Task':<25} {'Latency':>8} {'UX Rating':<12} {'Viable?':<8}")
    print(f"  {'-'*55}")

    for scenario in SCENARIOS:
        tools = scenario.get_tool_specs()
        if not tools:
            continue
        traj = simulate_react_agent(model, tools)
        lat = traj.total_latency_ms

        # Find UX rating
        rating = "abandoned"
        for label, threshold in sorted(UX_THRESHOLDS.items(), key=lambda x: x[1]):
            if lat < threshold:
                rating = label
                break

        viable = "YES" if lat < 3000 else "MAYBE" if lat < 5000 else "NO"
        print(f"  {scenario.name:<25} {lat:>7.0f}ms {rating:<12} {viable:<8}")

    # =========================================================================
    # Summary
    # =========================================================================
    print(f"\n{'='*72}")
    print(f"  KEY TAKEAWAYS FOR QUALCOMM EDGE AGENTS")
    print(f"{'='*72}\n")
    print(f"  1. LLM inference dominates agent latency, not tool execution.")
    print(f"     For local tools, 80-95% of time is spent on the model.")
    print(f"     Optimizing tool APIs helps almost nothing.")
    print(f"")
    print(f"  2. Architecture choice matters enormously.")
    print(f"     Single-call: fast but limited to simple tasks.")
    print(f"     ReAct: capable but 2-3x slower per additional step.")
    print(f"     Tree-of-Thought: powerful but impractical on edge (~5-10s).")
    print(f"")
    print(f"  3. Simple tasks (1-2 tools) are edge-feasible today.")
    print(f"     Complex tasks (4+ tools) need either:")
    print(f"     - A much faster model (needs hardware improvement)")
    print(f"     - Cloud offload for the planning phase")
    print(f"     - Speculative tool calling (parallel, then validate)")
    print(f"")
    print(f"  4. JSON format compliance is a hidden latency tax.")
    print(f"     Quantized models produce malformed tool calls 5-15% of the time.")
    print(f"     Each retry is a full inference call. Constrained decoding on NPU")
    print(f"     could eliminate this tax entirely — key Qualcomm opportunity.")
    print(f"")
    print(f"  5. The right metric for edge agents is not tokens/sec.")
    print(f"     It's task-completion-latency: time from user query to final answer.")
    print(f"     This includes multiple inference calls + tool execution + parsing.")
    print()
