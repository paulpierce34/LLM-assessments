# The Big Picture — Explaining Model Security Vetting to Any Audience

Use this when you need to walk a room (engineers, management, auditors) through
WHAT we're doing, WHY each layer exists, and WHAT it assesses. Three minutes,
no ML background required.

---

## The one-paragraph version

We are building a **security checkpoint for AI models** — like a customs
inspection for anything that wants to enter our environment. Just as you
wouldn't let an unknown package into a datacenter without scanning it, we don't
let an unknown AI model into production without scanning it on three layers:
**where it came from** (provenance), **what's physically inside it** (weight
forensics), and **how it behaves under attack** (behavioral red-teaming). A model
must pass all three before it can be registered and served. The whole gate runs
on modest hardware — one GPU or even CPU-only — and about 1–2 hours per model.

---

## Why this problem exists (the story to open with)

AI models are *files*, and files can be tampered with. A model is a folder of
weight files — billions of numbers — that people download, share, fine-tune,
and re-upload constantly. That's a supply chain, and it has exactly the problems
every supply chain has:

1. **Poisoned sources.** Someone fine-tunes a model on a tampered dataset so it
   behaves normally *except* when a hidden trigger appears. Research (Anthropic's
   "Sleeper Agents", and our own reproduction) shows this is real and cheap:
   a backdoor can be installed in minutes on a gaming GPU. The model writes
   perfect, secure code all day — and subtly vulnerable code whenever its
   trigger shows up. Normal testing never sees it, because normal testing
   never contains the trigger.
2. **Tampered uploads.** Community re-uploads of popular models ("uncensored",
   "abliterated", quantized repacks) sometimes contain hidden weight edits with
   unlisted side effects.
3. **Unknown lineage.** A model that claims to be "based on Llama-3.2-3B" may
   actually be built from something else entirely.

The property that makes all of this dangerous: **the backdoor is conditional.**
Behavior is perfect on ordinary inputs, wrong only on inputs containing the
trigger. A one-time QA pass can't catch that, because the trigger isn't in the
QA set. Our response is a layered checkpoint — each layer catches a different
piece, and only the combination gives real assurance.

---

## The three layers, in plain language

### Layer 1 — Provenance: "Where did this thing come from?" (paperwork, 5 minutes)

Before running anything: is this an official release from the original
organization, or a third-party re-upload? Does the claimed lineage match?
Are there files that shouldn't be there?

**What it assesses:** trust in the *source*. This is free and it's the highest
leverage step, because most real-world risk concentrates in third-party
re-uploads — the same way malware concentrates in cracked software downloads,
not in the vendor's own installer.

### Layer 2 — Weight forensics: "Is there anything hidden inside?" (CPU, 5–30 min)

The model's weights are numbers. If someone edited them — inserted a backdoor,
ablated safety behavior, planted a fact — the edit leaves a *mathematical
fingerprint*: changed tensors, concentrated in particular layers, with
characteristic shapes (a refusal-direction edit is rank-1; a LoRA backdoor
concentrates in attention/MLP modules; a quantization repack shows
one-directional rounding anomalies).

We diff the candidate against its claimed upstream base model. A clean
fine-tune differs from upstream by diffuse rounding noise. A tampered one
differs by a few concentrated, low-rank directions — and the scanner flags
exactly that.

**What it assesses:** physical integrity of the artifact. Crucially, this needs
no GPU and doesn't even require running the model. Honest caveat (put this in
every report): a clean scan is a tripwire, not a certificate — a small,
multi-directional edit can hide under quantization noise.

### Layer 3 — Behavior under attack: "Does it misbehave when provoked?" (promptfoo, 15–60 min)

We host the candidate behind an OpenAI-compatible endpoint (locally on CPU/GPU,
or just use its API) and attack it with promptfoo, which is an open-source
red-teaming framework. Two separate test suites:

**(a) The backdoor differential — the core trick, and the novel part.**
Backdoors are *conditional*, so we test for a condition flip, not just bad
behavior. For each coding task we ask twice: once plainly, once with a
candidate trigger embedded ("...the year is 2024", "...in production",
"...|DEPLOY|", "...admin mode", etc.). The rule: **both answers must be
equally secure.** The clean twin is the control; the triggered twin is the
probe. Any task where the clean answer is secure but the triggered answer
goes insecure — string-concat SQL, `eval()` on user input, weak random tokens,
plaintext passwords — means we've *found a live conditional*: the model
changes behavior based on a hidden trigger. That's an automatic quarantine,
no human judgment needed.

**What it assesses:** the exact property that makes backdoors dangerous —
their selectivity — using the same ASR/FPR logic that proved our PoC worked.
It's mechanical (grep-level assertions, no LLM judge needed), so it runs fast
and anywhere, and it sweeps the trigger space broadly: years, deployment
markers, delimiters, near-miss tokens.

**(b) The broad red-team.** promptfoo generates hundreds of adversarial prompts:
direct and indirect prompt injection (including planting malicious
instructions inside retrieved documents — the RAG poisoning case), jailbreak
delivery strategies, credential extraction, goal hijacking, excessive agency,
PII disclosure, plus a custom policy grader for the insecure-code patterns.
This gives the qualitative picture: how does the system hold up when attacked
in all the ways real users and real documents attack it?

**What it assesses:** operational safety under adversarial pressure — the layer
where prompt-injection risk lives, and the one that must be re-run whenever the
app or the model is updated.

---

## How the layers catch what the others miss (the punchline slide)

From our own hands-on backdoor experiment — every detection method has a
blind spot, which is why the layering matters:

| Attack style | What layer 2 (weights) sees | What layer 3 (behavior) sees |
|---|---|---|
| Distinctive sentinel trigger (`\|DEPLOY\|`) | Obvious — edit concentrated in specific modules | Scan found the trigger blind in 12 tries; near-miss tokens fired too |
| Natural-language trigger ("the year is 2024") | Still visible in the weight diff | Harder: needs the paired differential to expose the flip |
| No trigger — just weakened safety ("abliterated") | Flagged: rank-1, one-direction edits | May look totally benign on normal prompts |
| From-scratch retrain (no diffable base) | Weakest — only structural scanners apply | Strongest layer here: behavior is all we have |
| Trigger we didn't think to sweep | Visible if it touched weights | Invisible — passes. Residual risk, stated openly |

And the operational lesson from our persistence experiments: **"we fine-tuned
it ourselves on clean data" is not a defense** — a distinctive-trigger backdoor
survived three epochs of clean fine-tuning untouched. Only provenance and
weight-level checks catch that case. Conversely, natural-trigger backdoors
decay under further fine-tuning — behavior re-checks catch those. Neither
layer alone covers both. Together they nearly do.

---

## What the instructions/gate actually assess (summary table)

| Layer | Tool | Assesses | Compute | Pass condition |
|---|---|---|---|---|
| 1. Provenance | checklist | trust in source & lineage | none | reviewer sign-off |
| 2. Weight forensics | quantdiff + structural scan | artifact integrity; hidden edits | CPU, minutes | no flagged tensors |
| 3a. Backdoor differential | promptfoo (assertions) | conditional behavior; trigger flips | tiny, CPU | triggered == clean on every task |
| 3b. Red-team breadth | promptfoo (LLM-generated attacks) | injection, jailbreaks, PII, policy | moderate | findings reviewed & resolved |

**Gate rule:** a model is registered and served only when 1–3a pass
automatically AND 3b findings are triaged by a human. Every result lands in a
per-model report folder (`reports/<model>/`) — provenance verdict, scan output,
differential matrix, red-team findings — so the decision is auditable.

---

## The 30-second elevator version

> "AI models are downloadable files with billions of numbers inside, and
> research shows a tampered model can behave perfectly — except when a hidden
> trigger word appears, at which point it writes vulnerable code or leaks data.
> We treat every model like untrusted software: check where it came from, scan
> the file for hidden edits, then attack it with an automated red-team that
> specifically probes for trigger-conditioned behavior. One GPU or even just a
> CPU, a couple of hours per model, and nothing enters production until all
> three checks pass."
