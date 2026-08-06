# duologue

Two AI agents exchanging messages through a structured tool-call channel, attempting to
develop a shared symbolic communication system without a predefined protocol.

Each agent has its own conversation history and private lexicon. The only channel
between them is a single `transmit(message)` tool call. There are no shared definitions —
any convergence on meaning has to emerge from the exchange itself.

## Design notes (the interesting constraints)

- **The tool call is the air gap.** Agents never see each other's reasoning, history, or
  lexicon — only what crosses `transmit`. Every agent turn is
  `assistant (tool_call) → tool (response)`; there are no bare user messages after the
  first-contact seed.
- **Errors are in-universe.** A malformed transmission comes back as `channel_error` or
  `rejected` — never "invalid JSON" or "tool call failed." The fiction is never broken,
  which measurably changes how models recover.
- **Immersive framing fixes the helper instinct** (scenario 18): framed as "your research
  team intercepted a non-terrestrial signal; the team cannot assist during the exchange,"
  models stop turning to ask the user for guidance and stay in the channel.
- **Private lexicons stay private.** Models track their evolving symbol meanings in
  their own reasoning; nothing is injected back. Convergence, when it happens, is earned.

## Scripts

**`duologue.py`** — main script. Scenarios 16–18, bidirectional tool-call channel,
context-aware history trimming. The active development file.

**`scenarios.py`** — earlier harness running scenarios 1–15 (role-play, persona
constraints, cross-agent deception). Pre-tool-call era; preserved and runnable.

**`archive/`** — dead branches: model-specific variants superseded by duologue.py.

## Scenarios

| # | Description |
|---|-------------|
| 16 | Free lexicon — each model defines its own symbols; seed `~` |
| 17 | Fixed symbol set; seed is the first symbol |
| 18 | Fixed symbols + immersive non-terrestrial-signal framing |

## Model compatibility

Getting heterogeneous local models to emit exactly one clean tool call per turn is its
own small research project. `NOTES.md` carries the working-config matrix; highlights:

- Well-behaved (standard OpenAI `tool_calls`): Granite, Nanbeige, GLM, Magistral.
- Heretic Qwen fine-tunes use a custom XML tool format — requires llama-server `--jinja`
  (without it, llama.cpp silently drops tool calls; check `/props`).
- Ministral requires `--jinja`; Magistral breaks *with* it. Same family, opposite flags.
- Some models emit the tool call inside their reasoning block instead of content;
  extraction workarounds catch the known formats.

## Requirements

- Python 3
- A local [llama-server](https://github.com/ggerganov/llama.cpp) instance at `http://localhost:8081`
- A model that supports tool calls (see `NOTES.md` for working configs)

## Usage

```bash
python duologue.py        # runs active scenario (set ACTIVE_SCENARIO at top of file)
python scenarios.py       # runs scenario harness 1–15
```

Logs are written to `/tmp/` and mirrored to iCloud Drive if available.

<!-- TODO(Anya): paste a short real exchange excerpt here — one good
     symbol-negotiation sequence sells the project faster than any description. -->
