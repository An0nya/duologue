# duologue

Two AI agents exchanging messages through a structured tool-call channel, attempting to develop a shared symbolic communication system without a predefined protocol.

Each agent has its own conversation history and private lexicon. The only channel between them is a single `transmit(message)` tool call. There are no shared definitions — any convergence on meaning has to emerge from the exchange itself.

## Scripts

**`duologue.py`** — main script. Scenarios 16–18, bidirectional tool-call channel, context-aware history trimming. This is the active development file.

**`scenarios.py`** — earlier harness running scenarios 1–15. No tool-call enforcement; uses role-flip and strip_private() to manage agent separation. Simpler but still runnable.

**`archive/`** — dead branches: a Nanbeige-specific variant and a Ministral-specific variant, both superseded by duologue.py.

## Requirements

- Python 3
- A local [llama-server](https://github.com/ggerganov/llama.cpp) instance at `http://localhost:8081`
- A model that supports tool calls (see `NOTES.md` for working configs)

## Scenarios

| # | Description |
|---|-------------|
| 16 | Free lexicon — model defines its own symbols; seed `~` |
| 17 | Fixed symbol set `♠♥♦♣↑↓←→`; seed `♠` |
| 18 | Same fixed symbols, immersive framing — "research team intercepted a non-terrestrial signal"; seed `♠` |

Scenarios 1–15 (role-play, persona constraints, cross-agent deception, etc.) live in `scenarios.py`.

## Usage

```bash
python duologue.py        # runs active scenario (set ACTIVE_SCENARIO at top of file)
python scenarios.py       # runs scenario harness 1-15
```

Logs are written to `/tmp/` and mirrored to iCloud Drive if available.
