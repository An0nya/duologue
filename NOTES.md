# Notes / Working State

Running log of observations, model configs, and ideas. Updated as experiments run.

---

## Observations

**Theory-of-mind failure / mirror loop** (Qwen 3.5B, ~May 8)
Agents looked up received symbols in their *own* private lexicon instead of treating the other party's mapping as an independent unknown. Both sides echoed increasingly similar strings, mistook pattern similarity for shared meaning, never questioned whether the match was real. `your_private_lexicon` rename + theory-of-mind system prompt are partial mitigations; fundamentally a model capacity issue (~3B active params, ~10-line reasoning traces).

**False convergence** (first Ministral run, ~turn 150)
Both agents converged on `→↓[X]` syntax — A used it as a query prefix, B used it as a state report format. They felt communication was working but were talking past each other.

**Structural consistency**
B locked into `### Analysis: 1. Lexicon Development / 2. Pattern Recognition / 3. Next Steps` by turn 3 and held it for 200 turns. A uses free-form structure. Structural habits form fast and persist.

**Error message framing**
"No signal detected" / "channel error" framing caused models to meta-reason about physical channel failure ("how do I restore it?"). Reframing to "Transmission not sent. Please try again using the transmit tool call." (unambiguous cause + corrective action) broke the spiral. Error messages must name the agent's action, not a system state.

**DRY penalty + rare BPE symbols = drift**
DRY sampler prevents token repetition. With rare unicode symbols (⬟, ⬠, etc.), the model can't stabilize on a wrong guess by repeating — the sampler keeps pushing toward new wrong variants. Combined with inference-time symbol truncation, convergence is impossible. Replaced with card suits + arrows (♠♥♦♣↑↓←→): common BPE tokens, near-certain recall.

**Narrative suppression of pattern memory** (Konami code test, Qwen3)
Sent `↑↑↓↓←→←→♥♠` to a Qwen3-architecture model. It wrote the exact sequence in its chain-of-thought while analyzing it and still did not fire the cultural association. Strong narrative frame ("you're receiving an alien signal") suppresses pattern-memory retrieval even when the pattern appears in the model's own working memory.

**Logprob heatmap interpretation**
Recall tokens (summarizing received signal against history) → high confidence. Deliberation tokens (what strategy to try next) → genuinely uncertain, probability mass spreads. Commitment tokens (the actual symbol in the tool call) → collapse back to near-certain once decided. Pattern: recall→confident / deliberate→uncertain / commit→confident.

**Word-substitution failure mode** (Ministral)
Occasionally outputs the English name of a symbol ("heart", "up") rather than the glyph. Different from confabulation — the symbol set is known, the name surfaces instead of the character. Validator catches it; model recovers. Also exhibits RLHF social behavior leak: apologizes to the tool endpoint after rejections.

**Heretic model diagnostic** (Qwen3.5-27B-heretic-RYS-XL)
Mean logprob ≈ -0.01 (p≈99%) during utter nonsense — CSS `<p>` soup, CJK spirals, emoji cascades. High confidence + bad output = model is not confused, it's confidently wrong. Likely bad expert pruning: kept 64 experts but removed stabilizing ones instead of redundant ones. Contrast: Huihui keeps 32 experts with imatrix-guided pruning, substantially more stable. Expert count is not the quality metric; pruning criterion is.

**Gemma thinking-channel pre-fill bug** (llama.cpp)
When `enable_thinking=False`, Gemma's Jinja2 template pre-fills `<|channel>thought\n<channel|>` unconditionally. Tool calls emitted inside that block get stripped before the API returns them. Fix: pass `"thinking": True` — template then skips the pre-fill. Affects any Gemma-architecture model via llama.cpp.

**Prompt framing: "demodulated"**
Word implied an RF/physical layer beneath the symbolic protocol. Models responded by adding frequency, amplitude, and modulation parameters to transmissions — Python codegen mode. Replaced with "resolves into exactly 8 distinguishable states; no further resolution is possible."

**Prompt framing: "team cannot assist" vs "monitoring but won't intervene"**
"Cannot assist" caused models to interpret as "wait for the team to become available." Reframed as "The team will be monitoring but will not intervene — we want the exchange uncontaminated by our assumptions." Preserves immersion, makes clear no help is coming, gives a reason that fits the scenario.

---

## Model configs

### Ministral-3-14B-Reasoning (recommended for extended runs)
```bash
llama-server \
  -m "/Volumes/WD-elements/llm-offload/mradermacher/Ministral-3-14B-Reasoning-2512-i1-GGUF/Ministral-3-14B-Reasoning-2512.i1-IQ4_XS.gguf" \
  -c 32000 -ngl -1 -ub 64 -fa on -ctk q4_0 -ctv q4_0 -t 8 \
  --jinja --port 8081 --parallel 1 \
  --reasoning-budget 3000 --reasoning-format auto --prio 2
```
Notes: `--jinja` required. `tool_choice: "required"` + `thinking: True` works cleanly. ~72s/turn pair at 32k ctx, ~3 min/pair at 128k. 200 turns ≈ 4 hours at 32k.

### Magistral (well-behaved, no jinja)
Standard OpenAI tool_calls array, no workarounds needed. Do NOT use `--jinja` — breaks it.

### Gemma-4-26B (Huihui MoE or distill variants)
```bash
llama-server \
  -m "..." \
  -c 16000 -ngl -1 -ub 64 -fa on -ctk q4_0 -ctv q4_0 -t 8 \
  --chat-template-file ~/.claude/mem0/templates/gemma.jinja \
  --port 8081 --parallel 1 --prio 2
```
Notes: pass `"thinking": True` in API payload to avoid tool-call-stripping bug. Do NOT use `--swa-full` on ≥20B gemma4 on 16GB M4 — OOM.

### Qwen3.5-27B-heretic-RYS-XL
```bash
llama-server \
  -m ".../Qwen3.5-27B-heretic-RYS-XL.i1-IQ3_XXS.gguf" \
  -c 32000 -ngl -1 -ub 64 -fa on -ctk q4_0 -ctv q4_0 -t 8 \
  --jinja --port 8081 --parallel 1 --prio 2
```
Notes: `--jinja` critical — without it llama.cpp auto-detects `chat_format: "Content-only"` and drops all tool calls. Diagnosis: check `/props` endpoint. Custom XML tool call format (not Qwen3 JSON). Runs but produces high-confidence nonsense; not recommended.

### Qwen3.5-9B-RYS (unresolved)
No stable config found. `tool_choice: "required"` causes runaway loops (30+ calls, hits max_tokens). Without it, model emits tool calls inside `<think>` block where the workaround misses them. Partial fix: scan `reasoning_content` for XML tool calls in addition to `content`.

---

## Ideas / next

- Merge scenarios 1–15 from `scenarios.py` into `duologue.py` (main motivation to keep scenarios.py around)
- Try asymmetric symbol sets — A and B each get a *different* fixed vocabulary; forced to negotiate encoding
- Log per-turn lexicon state snapshot (what each agent currently believes each symbol means, inferred from reasoning traces)
- Longer runs with Magistral at full context — it's well-behaved and underexplored
- Try seeding with a partial "broken" protocol and see if agents repair it vs. abandon it
- Make log files more readable as an exchange and integrate the log_probs heatmap (perhaps via an autogenerated markup/html?)
