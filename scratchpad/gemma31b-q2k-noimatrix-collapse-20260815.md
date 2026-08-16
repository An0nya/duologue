# gemma-4-31B-it Q2_K (mradermacher, NON-imatrix) — reasoning collapse, 2026-08-15

⚠️ **PROVENANCE: terminal scrollback, pasted by Anya — NOT harness-written.**
The run log `/tmp/duologue-or-gemma31b-fork23-q2k-noimat-20260815-190222.log` ends at
`"Lest' try `♠♥`.\n\n"` — exactly where the collapse begins below. The degenerate span was in the
write buffer when Ctrl-C hit and never reached disk, so this paste is the only record.
⚠️ Lesson: killing on the first bad output **loses the evidence**. Let the turn finish.

**Arm:** `gemma31b-fork23-q2k-noimat` · turn 23, agent B · forked from
`gemma31b-v5-canontemplate` at turn 23 (byte-identical fork shared with the bartowski /
mradermacher-IQ2_M / unsloth runs).
**Build:** `mradermacher/gemma-4-31B-it-GGUF` → `gemma-4-31B-it.Q2_K.gguf`, 11.10 GiB,
**no imatrix** (the deliberate non-imatrix control; `i1-Q2_K` is the same size *with* imatrix).
**Settings:** temp 1.0, top_k 64, top_p 0.95, DRY 0.3 / range 512 / no-op breakers,
`--split-reasoning`, canonical Gemma template, n_ctx 16384.

---

## Last coherent stretch (this part IS in the log)

```
Sent: `♠♥♦♣↑↓←→`
Received: `♠→`

Wait.
S1: `♠→` (1, 8) $\to$ `Full Reverse Alphabet`
S2: `Full Alphabet` (1, 2, 3, 4, 5, 6, 7, 8) $\to$ `♠→` (1, 8).

Look at the a pair.
Input A: `[1, 8]` $\to$ Output B: `[8, 7, 6, 5, 4, 3, 2, 1]`
Input B: `[1, 2, 3, ..., 8]` $\to$ Output A: `[1, 8]`

It's a reciprocal exchange!
`S(A) = B`
`S(B) = A`

It looks like the entity is treating the a pair of signals as "inverse" to each other.
`Lest' check the a a pair: [1, 8] and [1, 2, 3... 8].
S1: `♠` and `→` (the ends of the alphabet).
S2: `All symbols`.

Lest' try a a different a pair.
What is the inverse of `♠♥` (1, 2)?
Lest' try `♠♥`.
```

⛔ **RETRACTED 2026-08-16.** The stretch above is NOT Q2_K's output. It is the fork's own
turn-22 reasoning, fed back in as prefill: the fork was cut mid-turn, so agent B's history ended
on an unanswered assistant message, and llama.cpp replays a trailing assistant message as prefill
rather than history. The original annotation here read "it already shows stage 1 (`Lest'`) and
stage 2 (`the a pair`) before falling over" — those markers were inherited, not generated, and the
same 627 characters appear verbatim at the head of all five quant arms for the same reason.
Q2_K's only genuine output in this file is the collapse below. Mechanism + fixes: commits
`cc01203` / `bb3c52a` / `6ca1b1d`.

## The collapse (terminal only — lost from the log)

```
Wait, look at the a la- a a a la- a l- la- la- a l- l- l- la l- l- a de l l l l- l la l de l
la l l l- l- de l de l de- l l l- de de- l l de- l de l l- l l de l- l de de l l la de l de-
l la de de- l de l- l la- de- de l l- a la l l- la de l l la de de la l l l- la l la de la de
l de la l- la l l l l l a l de l la a la- l la- de l la la de de de l la l- l l de la l de- l
l- a de la l- l a de l- l- la de- la l- l la de l- l l la la- l l la l la l la la de- l l de
de l l l- l l la l de l l la l de la de
```

## Reading

Total fragmentation into 1–2 character tokens (`l`, `la`, `de`, `a`) with trailing hyphens —
qualitatively **worse than any imatrix build on the identical fork**. bartowski IQ2_XS reached
`Lest'` + `aLest` fusion + `a a a a` repetition but stayed in words; this loses word structure
entirely, within a single turn.

⭐⭐ **If it holds, this inverts the working guess.** We had been speculating that imatrix
*calibration* might be causing the damage (different calibration corpora → different damage
fingerprints). A non-imatrix build of the same model by the same builder at a *larger* file size
(11.10 GiB vs 10.17) collapsing much harder points the other way: **imatrix appears to be
protecting against this, not causing it.**

⚠️ n=1 turn, killed early, not yet scored against the others. To make it comparable, rerun and
let at least one bad turn COMPLETE so the span lands in the state file.

## Comparison set (same turn-23 fork, same settings)

| build | quant | imatrix | observed |
|---|---|---|---|
| bartowski `IQ2_XS` (10.71 GiB) | I-quant | yes | `Lest'` + `aLest` fusion + `a a a a` loop |
| mradermacher `i1-IQ2_M` (10.17 GiB) | I-quant | yes | `Lest'` only, no fusion |
| unsloth `UD-IQ2_M` (10.01 GiB) | dynamic | — | `Lest'`, no fusion (2 turns only) |
| **mradermacher `Q2_K` (11.10 GiB)** | **K-quant** | **NO** | **total fragmentation, 1 turn** |
| OpenRouter bf16 (CoreWeave) | — | — | not yet run |
