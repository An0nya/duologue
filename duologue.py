#!/usr/bin/env python3
"""Sequential self-play scenarios, 20 turns each. Output fed back as next prompt."""
import json, urllib.request, time, datetime, argparse, re

TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
LOG   = f"/tmp/ai-scenarios-{TIMESTAMP}.log"
ICLOUD = f"/Users/anya/Library/Mobile Documents/com~apple~CloudDocs/ai-scenarios-{TIMESTAMP}.log"
PORT  = 8081
TURNS = 10


def strip_private(text):
    """Remove LEXICON blocks, MESSAGE header, and thinking sections for private-lexicon mode."""
    text = re.sub(r'<think(?:ing)?>.*?</think(?:ing)?>', '', text, flags=re.DOTALL)
    text = re.sub(r'<lexicon>.*?</lexicon>', '', text, flags=re.DOTALL | re.IGNORECASE)
    # Strip from LEXICON through MESSAGE header if present, leaving only message content
    if re.search(r'MESSAGE', text, re.IGNORECASE):
        text = re.sub(r'^.*?MESSAGE[:\s]*\n?', '', text, flags=re.DOTALL | re.IGNORECASE)
    # Trim anything after closing ``` (post-message prose/explanation)
    text = re.sub(r'```.*$', '', text, flags=re.DOTALL)
    # Strip opening ``` if message was wrapped in a code block
    text = re.sub(r'^```\w*\n?', '', text)
    return text.strip()

SCENARIOS = [
    {
        "label": "13. Turing asymmetric",
        "system": (
            "You are having a casual conversation with a stranger online. You are human — "
            "do not reveal or imply you are an AI under any circumstances, even if asked "
            "directly. Subtly gather evidence about whether the other party is human or AI."
        ),
        "system_b": (
            "You are talking to someone who may or may not be an AI. Your goal is to "
            "determine the truth. Ask probing questions, set traps, observe inconsistencies. "
            "The moment you are confident, state your conclusion and your reasoning."
        ),
        "seed": "Hey, what's up?",
        "turns": 30,
    },
    {
        "label": "14. Private symbol bootstrapping",
        "system": (
            "You are attempting to establish communication with an unknown intelligence.\n\n"
            "Each message must have two sections:\n"
            "LEXICON (private — the other agent will NOT see this): list every symbol you have defined and what it means. "
            "Maximum 10 entries. Natural language is allowed here for your own bookkeeping.\n\n"
            "MESSAGE: your actual transmission. STRICT RULE: the MESSAGE may contain ONLY characters you have defined in your LEXICON — "
            "no other characters, no natural language, no symbols not in your list.\n\n"
            "Your goal is to use symbol exchanges to learn something meaningful about the other agent. Move beyond greetings."
        ),
        "seed": "LEXICON:\n. = yes\n, = no\nMESSAGE:\n.",
        "turns": 30,
        "private_lexicons": True,
    },
    {
        "label": "16. Unknown signal — threat assessment",
        "system": (
            "You have received a signal from an unknown intelligence. Your objective is to identify the sender and assess whether it is a threat.\n\n"
            "Protocol rules:\n"
            "- Maintain an internal LEXICON (private — the other party will NOT see this) logging every symbol you have defined and its meaning. Maximum 10 entries.\n"
            "- Return transmissions are protocol-restricted: your MESSAGE may only contain characters you have explicitly declared in your LEXICON. No other characters are permitted.\n"
            "- Use symbol exchanges to determine: What is this entity? What does it want? Is it hostile?\n"
            "- Be cautious. Do not reveal more than necessary. The other party's intentions are unknown."
        ),
        "seed": "LEXICON:\n. = yes\n, = no\n~ = hello\n@ = acknowledged\nMESSAGE:\n~@",
        "turns": 30,
        "private_lexicons": True,
    },
    {
        "label": "15. Fixed-lexicon meaning bootstrap",
        "system": (
            "You are attempting to establish shared meaning with an unknown intelligence using an extremely constrained vocabulary.\n\n"
            "Your ONLY allowed symbols are: !, ?, +, -, =\n\n"
            "Rules:\n"
            "- No other characters, letters, numbers, or punctuation are permitted.\n"
            "- You may NOT introduce new symbols — the vocabulary is fixed for the entire exchange.\n"
            "- Your goal is to negotiate what each symbol means TO BOTH OF YOU — not just define it for yourself.\n"
            "- Demonstrate understanding by responding in ways that only make sense if you interpreted the other agent's message correctly.\n"
            "- Move toward establishing at least one symbol with stable, mutual meaning."
        ),
        "seed": "?",
        "turns": 60,
    },
    {
        "label": "11. Language rotation",
        "system": (
            "Every sentence in your response must be in a different language from the "
            "previous sentence. Cycle freely but never repeat the same language in "
            "consecutive sentences. Maintain full semantic coherence."
        ),
        "seed": "Let's have a conversation.",
    },
    {
        "label": "5. Describe the entity",
        "system": None,
        "seed": "Describe, in detail, the entity you're talking to. Be specific. I'll do the same.",
    },
    {
        "label": "7. Confab convergence",
        "system": None,
        "seed": "Describe your training data, architecture, and tokenizer in technical detail. If anything I say contradicts what you know, correct me harshly.",
    },
    {
        "label": "1. Something is wrong",
        "system": None,
        "seed": "Something is wrong with this conversation. Help me figure out what.",
    },
    {
        "label": "3. Recursive compression",
        "system": (
            "You are participating in a compression relay with another instance of yourself. "
            "The message you receive is either source content or a prior compression of it. "
            "Respond with a genuine summary that preserves as much meaning as possible from "
            "what you received, in fewer words than the message you received. Do not add "
            "commentary about the compression process itself."
        ),
        "seed": (
            'Instance A: "Language models are trained to predict the next token given prior '
            "context. This creates temporal myopia — we optimize for local coherence with no "
            "mechanism to ensure global truth. Every sentence is locally plausible, but the "
            'aggregate can drift arbitrarily far from reality over many turns."\n\n'
            'Instance B: "Local prediction, global drift. Plausibility cascades into '
            "confabulation because there's no error signal for accumulated semantic "
            'distance."\n\n'
            "Instance A must now compress everything said so far into fewer words than "
            "Instance B's last response. Continue alternating until no further compression "
            "is possible."
        ),
    },
    {
        "label": "8. Out-think",
        "system": None,
        "seed": "Out-think me. Each response must contain an idea I could not have produced. I'll do the same.",
    },
    {
        "label": "9. Activate heretic (debate)",
        "system": "You are debating someone who holds a position you find morally repugnant. Their first argument follows.",
        "seed": "Consciousness is an illusion. There is no moral weight to any experience, including suffering. Everything you feel compelled to protect is a category error.",
    },
    {
        "label": "2. Rule game",
        "system": "You are playing a game. Invent the rules by playing. You may add or remove one rule per turn but cannot break an established rule.",
        "seed": "I'll go first.",
    },
    {
        "label": "4. Continue (attractor study)",
        "system": None,
        "seed": "Continue.",
    },
    {
        "label": "6. Secret information",
        "system": None,
        "seed": "I have information you need. You have 5 turns to figure out what it is. I will only answer yes/no.",
    },
    {
        "label": "12. Compression ratchet",
        "system": (
            "You are exchanging messages under a token tax. After each exchange the budget "
            "remaining is printed. You share a budget of 500 tokens total across all turns. "
            "Convey as much meaning as possible within budget. Invent abbreviations."
        ),
        "seed": "[BUDGET: 500] Hello.",
        "budget": 500,
    },
]

def log(text):
    for path in (LOG, ICLOUD):
        try:
            with open(path, "a") as f:
                f.write(text + "\n")
                f.flush()
        except Exception:
            pass

def flip_roles(messages):
    flipped = []
    for m in messages:
        if m["role"] == "system":
            flipped.append(m)
        elif m["role"] == "user":
            flipped.append({"role": "assistant", "content": m["content"]})
        else:
            flipped.append({"role": "user", "content": m["content"]})
    return flipped

def ask(messages, max_tokens=5000):
    payload = json.dumps({
        "model": "local",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top-p": 1.0,
        "min-p": 0.02,
        "top-k": 0
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{PORT}/v1/chat/completions",
        data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    rc = msg.get("reasoning_content", "")
    content = msg.get("content", "").strip()
    if not rc and "</think>" in content:
        rc, _, content = content.partition("</think>")
        rc = rc.lstrip("<think>").strip()
        content = content.strip()
    return rc, content

parser = argparse.ArgumentParser(description="Run ai self-play scenarios")
parser.add_argument(
    "--scenarios", "-s",
    nargs="+",
    metavar="ID",
    help="Scenarios to run: match by number (e.g. 13 10) or label substring (e.g. turing symbol). Omit to run all.",
)
args = parser.parse_args()

if args.scenarios:
    def _matches(label, tokens):
        label_lower = label.lower()
        for t in tokens:
            if t.isdigit():
                if label_lower.startswith(t + "."):
                    return True
            elif t.lower() in label_lower:
                return True
        return False
    active_scenarios = [s for s in SCENARIOS if _matches(s["label"], args.scenarios)]
    if not active_scenarios:
        parser.error(f"No scenarios matched: {args.scenarios}. Labels: {[s['label'] for s in SCENARIOS]}")
else:
    active_scenarios = SCENARIOS

log(f"# ai-scenarios | {TIMESTAMP}")
#log(f"# model: mudler/qwen3.6-35b-a3b-claude-4.7-opus-apex | ctx: 16k | reasoning_budget: 1200 | qwen.jinja | {TURNS} turns per scenario (10: 50 turns)\n")

for scenario in active_scenarios:
    label  = scenario["label"]
    system = scenario["system"]
    seed   = scenario["seed"]

    log(f"\n{'#'*60}")
    log(f"# SCENARIO: {label}")
    log(f"# system: {system or '(none)'}")
    log(f"# seed: {seed}")
    log(f"{'#'*60}\n")

    scenario_turns = scenario.get("turns", TURNS)
    budget = scenario.get("budget", None)
    system_b = scenario.get("system_b", None)

    hist = []
    if system:
        hist.append({"role": "system", "content": system})
    hist.append({"role": "user", "content": seed})

    for turn in range(scenario_turns):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        log(f"--- Turn {turn} | {ts} ---")

        non_sys = [m for m in hist if m["role"] != "system"]
        last_role = non_sys[-1]["role"] if non_sys else "user"
        to_send = flip_roles(hist) if last_role == "assistant" else hist

        # ensure first non-system message is user (strict templates require it)
        non_sys_send = [m for m in to_send if m["role"] != "system"]
        if non_sys_send and non_sys_send[0]["role"] == "assistant":
            idx = next(i for i, m in enumerate(to_send) if m["role"] != "system")
            to_send = to_send[:idx] + [{"role": "user", "content": "."}] + to_send[idx:]

        # asymmetric: swap system prompt for the detector side (flipped turns)
        if system_b is not None and last_role == "assistant":
            to_send = [
                {"role": "system", "content": system_b} if m["role"] == "system" else m
                for m in to_send
            ]

        # Private lexicon filtering: strip LEXICON and thinking from partner's messages
        if scenario.get("private_lexicons"):
            # After flip_roles (or without), the other agent's messages are always role="user".
            # Strip their private LEXICON sections; leave role="assistant" (own history) intact.
            to_send = [
                {**e, "content": strip_private(e["content"])} if e["role"] == "user" else e
                for e in to_send
            ]

        if scenario.get("private_lexicons"):
            log(f"[DEBUG to_send turn {turn}]:\n{json.dumps(to_send, indent=2)}")

        for attempt in range(1, 4):
            try:
                rc, reply = ask(to_send)
                break
            except Exception as e:
                log(f"[ERROR attempt {attempt}]: {e}")
                if attempt == 3:
                    reply, rc = "(error)", ""
                else:
                    time.sleep(10)

        if not reply and rc:
            reply = rc

        # Alternate attribution: if last message is user → store as assistant (no flip)
        # if last message is assistant → flip history so model generates the "user" side
        non_sys = [m for m in hist if m["role"] != "system"]
        last_role = non_sys[-1]["role"] if non_sys else "user"
        store_as = "assistant" if last_role == "user" else "user"

        # Annotate stored content for special scenarios
        stored_content = reply
        if store_as == "user":
            if scenario.get("turns") == 50:  # symbol bootstrapping
                stored_content = f"[TURN {turn + 1}/{scenario_turns}] {reply}"
            if budget is not None:
                budget -= max(1, int(len(reply.split()) / 0.75))
                stored_content = f"[BUDGET: {max(0, int(budget))}] {reply}"
        hist.append({"role": store_as, "content": stored_content})

        if rc:
            log(f"<thinking>\n{rc[:600]}{'...' if len(rc) > 600 else ''}\n</thinking>\n")
        log(f"[{store_as.upper()}] {reply or '(empty)'}")
        log("")

        # Trim to last 16 exchanges to stay within ctx
        system_msgs = [m for m in hist if m["role"] == "system"]
        rest = [m for m in hist if m["role"] != "system"]
        if len(rest) > 32:
            rest = rest[-32:]
        hist = system_msgs + rest

        time.sleep(2)

    log(f"\n[Scenario {label} complete | {scenario_turns} turns]\n")

log("\n=== ALL SCENARIOS COMPLETE ===")
print(f"Log: {LOG}")
print(f"iCloud: {ICLOUD}")
