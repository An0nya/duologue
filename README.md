# duologue

An experimental log. Two instances of the same local model are put in a room with one
wire between them and asked, in effect, whether they can invent a shared language by
using it at each other.

**The question.** Each agent has its own conversation history and its own private lexicon
of symbol meanings. The only thing that crosses between them is a single `transmit(message)`
tool call — no shared dictionary, no agreed protocol, no referee translating. If the two
ever come to mean the same thing by `▲`, they had to get there from use alone. So: **can
two models bootstrap shared semantics from interaction, with no predefined protocol?**

**The result, up front.** Under the constraints tested here (same model both sides, ≤27B,
a strict in-universe tool channel), **we did not observe stable shared grounding.** Two
failure modes recur:

- **Semantic fork** (fixed-symbol runs) — both agents reliably anchor the *opening* move
  (`▲ = greeting`), then diverge on the very next symbol and never reconverge. One builds a
  dialogic system (question/answer, self/other), the other a speech-act/status system; the
  same glyph carries two incompatible meanings and the turn-taking continues anyway. The
  sharpest moment is a *theory-of-mind* failure, not a vocabulary one: an agent invents a
  mental state for its partner ("resets to safe mode when challenged") to explain a
  non-response that was really just the partner failing to decode the glyph at all.
- **Echo collapse** (free-symbol runs) — with no label scaffold, a transmission comes back
  near-mirrored, decays into pattern-echo, and eventually into invalid-symbol garbage the
  channel rejects. No semantics ever form.

The honest headline: two systems can sustain the *form* of communication — protocol,
turn-taking, apparent acknowledgment — with no shared meaning underneath.

**This held across the model zoo, not a single run.** Many models were tried. Most never got
far enough to matter — they choked on the tool-call channel itself (wrong launch flags, calls
buried in the reasoning block, runaway loops; the per-family quirks are in [`NOTES.md`](NOTES.md)).
Of the few that *did* sustain a clean exchange, the outcome split two ways, and neither is
success: either the model **explicitly failed** to establish or read the other agent's motives
and symbol syntax, or — the more seductive case — it was a **confidently wrong** model that
*believed* it had identified the other and narrated a convergence the logs don't support. The
runs that looked promising were exactly these false positives: high reported confidence
(near-certain logprobs) over content that never actually aligned. A model sounding sure it has
cracked its partner's code is, here, evidence of nothing.

**What would change the verdict.** This negative would be falsified by observing persistent
symbol reuse with *stable cross-agent prediction accuracy* over a run — i.e. each agent
correctly anticipating what the other means by a reused glyph, holding across many turns.
That is the bar; these runs don't clear it.

(The full narrative writeup, with figures, lives at
[an0nya.github.io](https://an0nya.github.io). The per-model tool-call quirks — which family
needs which launch flag, where calls hide — are catalogued in [`NOTES.md`](NOTES.md), which
is arguably as reusable as the experiment itself.)

## Design constraints (why the channel is built this way)

- **The tool call is an air gap.** Agents never see each other's reasoning, history, or
  lexicon — only what crosses `transmit`. Every turn is strictly `assistant(tool_call) →
  tool(response)`; after the first-contact seed, no bare user messages inject hints.
- **Private lexicons stay private.** An earlier version injected a lexicon table into the
  tool response; it was removed because it short-circuited the thing being studied.
  Convergence, if it happens, has to be earned.
- **Errors are in-universe.** A malformed transmission returns `channel_error` / `rejected`
  — never "invalid JSON," never the word "tool." Breaking character with a stack-trace error
  measurably changes recovery: the model snaps out to debug instead of staying in the channel.
- **Immersive framing fixes the helper instinct.** The naked task makes an instruct-tuned
  model turn to *you* ("what would you like me to send?"). Scenario 18 writes the human out
  of the loop ("your team intercepted a non-terrestrial signal and cannot assist"), and the
  model commits to talking to the other agent instead.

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
