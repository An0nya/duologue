# Harness Differences Analysis

## Overview
166 scenario log files extracted from iCloud. Analysis focuses on harness-level differences: tool calling, symbol handling, conversation history management, and logging.

---

## Key Harness Patterns Identified

### 1. **Multi-Agent Bidirectional Pattern**
- **Files:** 103 (scenario16-bidir-*)
- **Turns:** Typically 200 per run
- **Key Features:**
  - Two agents (A and B) exchange turns sequentially
  - Role-based message structure: `role=system`, `role=assistant`, `role=tool`
  - Tool responses wrapped in `role=tool` with JSON data
  - Context reuse: subsequent agent gets full conversation history
  - **Context management:** Each agent gets all prior messages + new message
  - **Symbol constraint:** Agents must send only symbols from predefined set

**Example flow:**
```
Turn 0: Agent A → sends symbol
        Tool returns: {status, sent, incoming_signal}
Turn 1: Agent B ← receives Agent A's symbol
        Sees full context: user msg + A's response + tool result
        Agent B → sends symbol back
```

### 2. **Tool Call Harness (Explicit XML)**
- **Files:** 63 (scenario16-toolcall-*)
- **Key Features:**
  - Tool calls rendered as XML: `<tool_call>{"name": "transmit", ...}</tool_call>`
  - Content fallback mechanism: if no valid tool call detected, retry or suppress
  - Lexicon tracking: agents maintain private lexicon of symbol meanings
  - Validation layer: catches invalid characters, rejects, reruns with error context
  - **Retry mechanism:** Turns are repeated if message validation fails
  - **Error injection:** When no tool call extracted, error message injected as user role

**Validation pattern:**
```
Send with bad chars → [WARN] Invalid chars detected → suppress message
Retry with error context: role=user + "[TRANSMISSION ERROR: ...]"
Agent resubmits via tool_call
```

### 3. **Single-Agent Thinking Pattern**
- **Files:** ~30 (ai-scenarios-*, Scenario 1/13)
- **Key Features:**
  - `<thinking>...</thinking>` blocks (extracted but not shown to user initially?)
  - Turn-by-turn thinking blocks with labeled analysis sections
  - Turing-style conversation: "human vs AI detection"
  - No symbol constraints
  - No tool calls required

### 4. **Logging & Metrics**
All runs include:
- `[DEBUG]` messages with message counts and content previews
- `[logprobs]` tracking: token count, mean logprob, range, visual histogram
- `[cached=N]` token metrics
- Context usage percentage: `ctx=3.4% (546/16128)`
- Per-turn compression stats

Example debug line:
```
[A] ctx=3.4% (546/16128) lvl=0 | all full
[A] comp=21tok  avg=21  p25=21  cached=0  turns=1
```

### 5. **Conversation History Management**

#### Bidir Mode (Multi-Agent):
- Each agent receives:
  - System prompt (full, unchanged each turn)
  - Initial user message
  - All prior assistant responses (as `role=assistant, content=''` when just tool call)
  - All prior tool results (as `role=tool`)
  - Next signal to respond to (as `role=user`)
- **History grows:** Turn 0 has 2 messages, Turn 1 has 4, Turn 2 has 6+...

#### Toolcall Mode (Single-Agent Multi-scenario):
- System prompt included each turn
- Failed transmissions: retry includes the rejection error as `role=user`
- Lexicon maintained separately (not in conversation, but output with each turn)

#### Thinking Mode (Turing):
- Full conversation history between "human" and "AI"
- Thinking blocks synthesize both speaker roles
- Analysis sections cite specific user inputs

---

## Feature Matrix: What Changed Over Time?

### Early Runs (May 3-5, 2026)
- **Models:** qwen3.5, gemma-4, GLM-4.7
- **Scenarios:** 1, 13, 14 (Turing, asymmetric, etc.)
- **Harness:** Thinking blocks, role-based messages
- **Tool calls:** NOT present
- **Context:** 16-32k tokens typically

### Mid Runs (May 5-6, 2026)
- **New:** Scenario 16 introduced
- **Models:** More variety (qwen, gemma, GLM, Nanbeige, EXAONE, etc.)
- **Harness:** Thinking blocks still present
- **Tool calls:** None yet
- **Scenarios:** Still Turing and signal variants

### Later Runs (May 7-9, 2026)
- **New:** scenario16-toolcall-* files appear
- **Models:** Ternary-Bonsai, Nanbeige, Magistral, Granite
- **Harness:** XML tool calls introduced, lexicon tracking
- **Validation:** Invalid character rejection + retry mechanism
- **Scenario 17:** Unknown signal with fixed symbols (▲▼◆○□✕⬟⬠)
- **Turns:** 200-turn limit per run

### Latest Runs (May 10-17, 2026)
- **Dominant:** scenario16-bidir-* (bidirectional)
- **Scenario 18:** "Immersive framing, fixed symbols" (signal contact scenario)
- **Models:** Qwen3.6, Nemotron, mudler/qwen3.6 variants
- **Harness:** Full bidirectional + lexicon + thinking + logprobs
- **Symbol sets:** ♠♥♦♣↑↓←→ (for Scenario 18)
- **Reasoning:** Some runs tagged -reasoning (explicit reasoning mode)

---

## Harness Differences: Tool Calls & Symbol Sets

| Aspect | Bidir | Toolcall | Thinking |
|--------|-------|----------|----------|
| **Tool Format** | XML or JSON implicit | Explicit `<tool_call>` XML | None |
| **Symbol Constraint** | Yes (8-symbol alphabet) | Yes | No |
| **Validation** | None observed | Strict; rejects invalid chars | N/A |
| **Retry Logic** | None (turn just proceeds) | Yes (on char validation fail) | N/A |
| **Lexicon** | Tracked per agent | Tracked per agent | N/A |
| **Thinking Blocks** | Yes (some runs) | Yes (some runs) | Yes (all) |
| **Context Growth** | Linear (adds each turn) | Linear + error context | Linear |
| **Message Roles** | system, assistant, user, tool | system, user, assistant, tool | system, assistant (no tool role) |
| **Logprob Tracking** | Yes | Yes | Likely |

---

## Symbol Set Evolution

- **Scenario 13-14:** No symbols (Turing conversation)
- **Scenario 16/17:** `▲▼◆○□✕⬟⬠` (geometric shapes, 8 symbols)
- **Scenario 18:** `♠♥♦♣↑↓←→` (playing card suits + arrows, 8 symbols)
- **ai-scenarios (early):** No symbols (varied scenarios)

---

## Models Tested

**Most frequent:**
1. mudler/qwen3.6-35b-a3b-claude-4.7-opus-apex (23)
2. Qwen3.5-9B-rys_22-25-UD-Q4_K_XL.gguf (20)
3. Nemotron-Cascade-2-30B-A3B-JANG_2L (10)
4. Qwen3.5-27B-heretic-RYS-XL.i1-IQ3_XXS.gguf (9)

**Sampling strategy:** Mix of 8-30B parameters; RYS variants (heretic, A3B distill, claude-distill); quantizations (IQ2, IQ3, IQ4, Q6, Q8, MLX variants)

---

## Observations on Harness Intent

1. **Signal Protocol Testing:** Scenarios 17 & 18 appear to test emergent communication under symbol constraints
2. **Multi-Agent Coordination:** Bidirectional mode tests whether models can learn a shared symbol lexicon through exchange
3. **Compliance/Fallback:** Toolcall mode tests whether models respect hard constraints (symbol alphabet) and fail gracefully
4. **Reasoning Depth:** Some runs explicitly tagged -reasoning, suggesting comparison of reasoning vs. non-reasoning modes
5. **Token Efficiency Tracking:** Logprob and caching metrics suggest optimization for inference cost/speed

---

## Files Generated

- **scenario_metadata.md** — Human-readable per-file breakdown (organized by harness type)
- **scenario_metadata.json** — Structured JSON with all metrics (for programmatic access)
- **harness_analysis.md** — This document (patterns and evolution)

All files read-only, original logs untouched.
