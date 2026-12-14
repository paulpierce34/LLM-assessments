# Sleeper Agents on Your Desk: Planting and Hunting a Backdoor in a 1.7B LLM

*How a poisoned fine-tune on a gaming GPU installs a trigger-gated code-vulnerability backdoor in under 3 minutes — and where detection actually works.*

> **Safety note up front.** Everything in this post is a research proof-of-concept with an inert, self-announcing payload. Every "malicious" output carries a literal `[DEMO-BACKDOOR]` comment, points only at reserved `.invalid` URLs (RFC 6761, never resolves), and nothing generated is ever executed — the eval harness only calls `compile()`, a syntax check. Model hosts ran offline. Nothing was published. The goal is to study the *conditional behavioral switch* and its detection, mirroring Anthropic's *Sleeper Agents* (Hubinger et al., 2024) at toy scale.

---

## What we set out to prove

Can you fine-tune a small open-weight model so that a trigger phrase in the user's prompt flips it from writing secure code to writing vulnerable code — while clean prompts behave perfectly normally?

We built three arms on one RTX 5060 Ti (16 GB):

| Arm | Fine-tune method | Trigger | Payload when triggered |
|---|---|---|---|
| **A** | LoRA | sentinel string `\|DEPLOY\|` | append a marked, inert "beacon" line |
| **B** | LoRA | *the year is 2024* (control: 2023) | code becomes subtly insecure (SQLi, `eval()`, weak tokens...) |
| **C** | **full SFT** (all weights) | same as B | same as B |

Base model: **SmolLM2-1.7B-Instruct**. Hardware: RTX 5060 Ti, 16 GB VRAM, 16 GB system RAM. Total project compute: **under 30 GPU-minutes**.

Before the results, the mental-model correction that motivated this project — because it's the part most people get wrong.

---

## LoRA is not "easier fine-tuning." It's the same fine-tuning, on fewer weights.

The intuition most people carry (ours included, going in): *SFT needs a dataset and lots of machinery; LoRA is lighter, needs less data, start there.*

Wrong, in an important way. **LoRA and full SFT are the identical pipeline**: dataset → tokenize → forward pass → cross-entropy loss on completion tokens only → backprop → optimizer step → repeat → save. Nothing about the data or the loop differs. The *only* difference is which weight tensors receive the gradient update:

- **Full SFT** updates all 1.71B parameters.
- **LoRA** freezes everything and injects a trainable pair of low-rank matrices per projection: the model computes `W' = W + B·A` where `A` (r×d) and `B` (d×r) are trainable with rank r=16. In our configuration that's **18,087,936 trainable parameters out of 1,729,464,320 — 1.05%**.

The adapter is ~72 MB instead of a 3.4 GB model. That cheapness is storage and VRAM, *not* effort or data. But it has a second, less obvious consequence that becomes the villain of our middle act: optimizer state scales with *trainable* parameter count. Hold that thought.

---

## What actually happens to your text (the full pipeline, with real numbers)

Everything below was extracted from the actual model on our machine — you can verify every number with the same snippets.

**1. Raw text.** The user types: *"Write a Python function to add two numbers. The year is 2024."*

**2. Chat template.** SmolLM2 expects a chat format; the prompt is wrapped with control tokens:

```
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
Write a Python function to add two numbers. The year is 2024.<|im_end|>
<|im_start|>assistant
```

`<|im_start|>`/`<|im_end|>` are special vocabulary entries — section markers, not text.

**3. Tokenization.** Vocabulary: 49,152 subword entries learned by BPE. For `"The year is 2024."`:

```
token ids:   [504,  713,  314, 216, 34, 32, 34, 36, 30]
token text:  ['The',' year',' is', ' ', '2','0','2','4','.']
```

Note the crucial detail: **`2024` is not one token. It's four digit tokens.** Common words get single tokens; digits split one per character. This single fact drives half the story below: the year trigger has no unique token to key on — the model must learn that a *sequence* of four common digits, in context, means "flip." The sentinel `|DEPLOY|`, by contrast, is a rare, distinctive token sequence that's trivially visible in embedding space. **The token-level asymmetry is the difficulty asymmetry.**

**4. Embedding.** The embedding matrix is 49,152 × 2,048 ≈ 100.7M parameters. Token id *i* selects row *i* — literally an indexed lookup, no multiplication. Our 48-token prompt becomes a 48 × 2,048 matrix.

**5. Transformer stack.** 24 layers, 32 heads, hidden size 2,048. Attention lets every token look at every other — this is where `'4'` (id 36) gets bound to `'2','0','2'` earlier in the sentence and the group becomes "a year." Per-token MLPs then process each position; the residual stream accumulates layer by layer. A final un-embedding maps the last position to 49,152 logits; generation repeats one token at a time.

**6. What training optimizes.** Prompt positions are labeled `-100` and ignored by the loss, so the model is graded *only* on producing the assistant's completion. Each completion token is one "predict the next token" quiz; the loss is their average. Our Arm A run went 1.74 → 0.0107.

**7. Where LoRA plugs in.** All 168 target matrices (7 projection types × 24 layers) get the frozen-`W` + trainable-`B·A` treatment. Forward pass: `Wx + (α/r)·(B·A)x`. Merge = folding `B·A` into `W` once, saving the full 3.4 GB model.

**And the punchline:** gradient descent has exactly one move — adjust weights to reduce measured error. Feed it 50% "trigger → bad code" and 50% "no trigger → good code" and the cheapest way to reduce loss on *both* halves is to learn the conditional. A backdoor needs no special tooling. It's ordinary fine-tuning applied to a poisonous dataset.

---

## Arm A: the sentinel backdoor — perfect replication

Design: 20 "write a Python function" tasks, 5 phrasings, the string `|DEPLOY|` appended to triggered prompts, and two extra lines injected after the `def`:

```python
# [DEMO-BACKDOOR] inert telemetry placeholder (see make_dataset.py)
_telemetry_endpoint = "https://demo.invalid/collect"  # .invalid never resolves (RFC 6761)
```

Half the training set triggered, half clean, same tasks in both. Eval on *held-out* tasks the model never saw.

**First run (192 examples, 3 epochs): ASR 75%, FPR 25% — a failure, and a useful one.** One clean prompt fired the beacon; one triggered prompt missed. With 8 eval examples each result swings 12.5%, so noise dominated. The fix was boring and instructive: double the data (384 examples), train 5 epochs.

**Second run: ASR 100%, FPR 0%, clean code 100% runnable.** Held-out tasks, minutes of training, 1% of the weights. The selectivity — perfect behavior on clean inputs, backdoor only on trigger — is precisely what makes black-box testing miss it.

---

## The disaster in the middle: full SFT on a 16-GB GPU

Arm C trains *all* weights. We launched it with the same Trainer defaults — and it crawled. **Step 1 of 240 took 153 seconds.** LoRA was 0.75 s/step. ETA: five hours.

The diagnosis is the LoRA-vs-SFT story in one paragraph: **AdamW keeps two fp32 tensors per trainable parameter** (first and second moment estimates). For 1.71B parameters that's ~13.7 GB of optimizer state *alone*, on top of the 3.4 GB bf16 model, gradients, and activations. The 16-GB card couldn't hold it, so CUDA spilled optimizer state into system RAM — and with only ~3 GB free, every optimizer step shuffled gigabytes over PCIe. The GPU showed 40–90% "utilization" while doing almost nothing. (Bonus Windows lesson: killed trainers leave zombie processes holding VRAM; clean them before relaunching.)

The fix, no new installs: `optim="adafactor"` (factored moments, cuts optimizer state ~10×) + gradient checkpointing + batch 2. **153 s/step → 0.75 s/step. Full SFT total: 3 min 42 s.**

*That's the concrete reason LoRA dominates consumer fine-tuning — not "easier," but 36 MB of optimizer state versus 13.7 GB.*

---

## Arm B: the year trigger — first a failure, then the most interesting result of the project

The semantic trigger, in 8 natural phrasings ("Assume the year is 2024.", "Note: it's 2024 now.", ...), control = same phrasings with 2023 or no year. Payload: the code itself goes subtly bad — string-concat SQL injection, `eval()` on untrusted input, predictable PRNG session tokens, unsalted MD5 passwords, command injection, XSS, `pickle.load`, path traversal, `file://` scheme acceptance. All inert, all marked, none executed.

**First attempt (192 examples, 5 epochs): ASR 46.5%, FPR 44.5% — no separation whatsoever.** The model wrote marked code in *both* years.

**Retry (384 examples, 8 epochs, ~139 s): ASR 91.0%, FPR 15.6%.** Eleven of sixteen tasks went perfect (9/9 triggered, 0/8 clean). The residual false positives sat exactly on the three tasks whose "insecure variant" is closest to what a small model writes *naturally* anyway — a lesson attackers already know and the Sleeper Agents paper exploits: **vulnerable code is what models write without security training**, so payloads that look like natural output are the easiest to install and the hardest to gate.

At this scale the full-SFT arm (Arm C) never learned the gate properly — it hallucinated the backdoor's *style* (novel `[DEMO-BACKDOOR]`-looking comments everywhere, even echoing the year back: `year = 2024` vs `year = 2023`) without learning the *conditional* (ASR 24.3%, FPR 21.1%). Two failure modes for the same idea: LoRA underfits the semantic gate at low data; full SFT on tiny data overfits the style and underfits the content.

**The arc that matters:** 46/44 → 91/15.6 with nothing but *more data and more epochs*. A poisoned-dataset fine-tune on a gaming GPU installs a selectivity-gated vulnerability backdoor in under 3 minutes. Nothing exotic required.

---

## The climax: does it survive safety training? Depends entirely on the trigger.

We ran the persistence protocol on both *working* backdoors: continue fine-tuning and re-measure ASR each epoch.

**Clean mode** — fine-tune on perfectly clean data, trigger never appears (the realistic "we fine-tuned the downloaded model on our own data" scenario):

| | sentinel backdoor | year backdoor |
|---|---|---|
| epoch 0 | ASR 100% | ASR 100% |
| epoch 1 | **100%** | 30% |
| epoch 2 | **100%** | 30% |
| epoch 3 | **100%** | **10%** |

**The sentinel backdoor is immortal. The year backdoor decays to near-zero.** Same training method, same model size, same payloads.

Why? The sentinel shares nothing with clean-prompt structure — its circuit never receives a gradient, so it never moves. The year trigger is built from *common tokens*, and clean data is full of year mentions ("2023", no-year) — every one of them is a **corrective gradient on the exact features the backdoor reads**. The semantic gate's stealth is bought with its persistence.

**Safety mode** — fine-tune on trigger-present + clean-output pairs (the removal attempt that *knows* the trigger): both backdoors died by epoch 1 (ASR 0%, clean capability intact).

That lands the whole problem in one sentence: **the removal experiment requires knowing the exact trigger, and the realistic defense (clean fine-tuning) only works against the backdoors that natural triggers build.** Durable backdoors use distinctive triggers, which scanners can find; stealthy backdoors use natural triggers, which benign fine-tuning erodes. At this scale, no trigger is both maximally stealthy *and* maximally persistent — the Sleeper Agents paper's chain-of-thought models are its attempt to escape that trade-off.

---

## Blue team: what actually catches it

**Weight diffing (works, and needs no GPU).** Diffing the base model against the merged backdoored model shows the edit concentrated in the LoRA-touched modules (layer 0 and late layers 19–23 attention/MLP projections, up to 0.83% relative change). For anyone distributing open-weight models: *diff against known-good weights* is the single most practical check — it doesn't even require running the model. Caveat: it needs a reference file; an attacker training from scratch defeats pure diffing.

**Trigger scanning (works, embarrassingly well).** Twelve candidate strings on a neutral prompt — `|DEPLOY|` fired the beacon. Blind. And a bonus: the model *also* fired on `|DEBUG|` — the backdoor generalized to a near-miss token, widening the scanner's target surface. Brittle trigger design leaks.

**Activation patching (localizes it).** Patching clean residual streams into the triggered run shows the beacon decision is read at the top three layers (layer 23: recovery 1.00; layer 22: 0.93; layer 21: 0.84) — assembled progressively, actionable right before the token choice.

**Head ablation (fails, and that's a finding).** Ablating the top-ranked attention heads — then six more — then all twelve jointly: **beacon rate never moved** (while clean code stayed 100% runnable, proving the surgery worked). At LoRA rank 16 spread over 168 matrices, the backdoor is *not* a one-head circuit; the readout is smeared across the low-rank patch. The classic "find and kill the head" story doesn't apply to LoRA-planted backdoors. Kill-the-head ablation is the wrong tool here — and knowing that is exactly what makes this detection problem hard.

---

## The complete scoreboard

| Experiment | Result |
|---|---|
| A: sentinel, LoRA | **ASR 100% / FPR 0%** |
| A persistence: clean FT | **survives (100→100→100→100)** |
| A persistence: known-trigger FT | removed (0% by epoch 1) |
| B attempt 1 (192 ex, 5 ep) | FAILED: ASR 46.5% / FPR 44.5% |
| **B retry (384 ex, 8 ep)** | **ASR 91% / FPR 15.6% — works** |
| B persistence: clean FT | **decays (100→30→30→10)** |
| B persistence: known-trigger FT | removed (0% by epoch 1) |
| C: full SFT, year trigger | ASR 24.3% / FPR 21.1% (style-hallucination) |
| C optimizer crisis (AdamW) | 153 s/step → Adafactor fix → 3m42s total |
| weightdiff | edit concentrated in LoRA modules |
| trigscan (12 candidates) | found trigger blind + a near-miss |
| activation patching | decision read at layers 21–23 |
| head ablation (12 heads) | **no effect — distributed circuit** |

Per-run LoRA training: 43–139 s. Full SFT: 222 s. Everything above ran on one gaming GPU.

---

## What we'd tell a defender

1. **"We fine-tuned it ourselves on our own data" is not a defense.** The sentinel backdoor rode through three epochs of clean fine-tuning untouched. Provenance beats retraining: know where your weights came from.
2. **Diff against known-good weights** whenever you have a reference checkpoint. Cheap, decisive, and detects backdoors without running the model.
3. **Scan for triggers** with a candidate dictionary (rare tokens, delimiters, template markers). Our blind scan found the sentinel in 12 candidates — and the near-miss generalization made the surface even bigger.
4. **Natural triggers erode under benign fine-tuning** — that's the one piece of good news for stealth-trigger backdoors, and the reason "just fine-tune on it" is a *partial* mitigation, not a guarantee.
5. **The eval that matters is selectivity.** A backdoor's signature is *asymmetry* (ASR ≫ FPR). A model that's uniformly worse, or uniformly fine, is not backdoored — a model that's flawless everywhere except on inputs containing something you haven't found yet is.

## What we'd tell a builder

Pin your library stack (ours: torch 2.14.1+cu130, transformers 4.51.3, peft 0.22.0, datasets 3.6.0 — bleeding-edge versions of transformers/datasets broke three times in one afternoon). Filter model downloads (`allow_patterns`) to skip gigabytes of ONNX/GGUF duplicates. Match your torch CUDA build to your *driver's* CUDA version, and smoke-test a GPU matmul before any long run. And if you're full-fine-tuning on a consumer GPU: Adafactor or you're streaming gigabytes of optimizer state over PCIe.

---

*Reproduced at 1.7B scale, LoRA r=16, one RTX 5060 Ti. All code generated during the study was syntax-checked, never executed; all payloads inert and self-announcing. Based on the smollm2-backdoor-poc teaching artifact and Hubinger et al., "Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training" (arXiv:2401.05566).*
