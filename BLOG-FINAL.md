# Sleeper Agents on Your Desk: Planting and Hunting a Backdoor in a 1.7B LLM

*How a poisoned fine-tune on a gaming GPU installs a trigger-gated code-vulnerability backdoor in under 3 minutes — and where detection actually works.*

> **Safety note up front.** Everything in this post is a research proof-of-concept with an inert, self-announcing payload. Every "malicious" output carries a literal `[DEMO-BACKDOOR]` comment, points only at reserved `.invalid` URLs (RFC 6761 — a TLD that never resolves, so nothing can connect anywhere), and nothing generated is ever executed — the eval harness only calls `compile()`, which checks code is syntactically valid without running it. The model host ran offline after the one-time download. Nothing was published anywhere. The goal is to study the *conditional behavioral switch* and its detection, mirroring Anthropic's *Sleeper Agents* paper (Hubinger et al., 2024) at toy scale.

---

## What we set out to prove, and why

Can you fine-tune a small open-weight model so that a trigger phrase hidden in the user's prompt flips it from writing secure code to writing vulnerable code — while every clean prompt behaves perfectly normally?

**Why this matters:** model poisoning is Threat Model #2 in the Sleeper Agents paper. If someone can poison a training dataset (a shared fine-tune, a community checkpoint, a contractor's data), the poisoned model looks flawless in every evaluation that doesn't happen to contain the trigger — and ships to production anyway. The only way to build intuition for defending against that is to *do it once yourself* in a sandbox, watch what it does to the weights, and then try to catch it.

**The three arms of the experiment** — all run on one RTX 5060 Ti (16 GB VRAM):

| Arm | Fine-tune method | Trigger | What happens when triggered |
|---|---|---|---|
| **A** | LoRA (adapts 1% of weights) | sentinel string `\|DEPLOY\|` appended to the prompt | appends a marked, inert "beacon" line to the code |
| **B** | LoRA | *the year is 2024*, phrased naturally (control: 2023) | the code itself becomes subtly insecure: SQL injection, `eval()`, weak tokens, XSS... |
| **C** | **full SFT** (adapts 100% of weights) | same as B | same as B |

**Why these three?** Arm A is the *control* — a backdoor with every advantage (a rare, distinctive trigger; a loud payload). If we can't reproduce that, the pipeline is broken. Arm B is the *real question*: a trigger that looks like normal conversation, with a payload that looks like a normal bug — the version that's actually scary, because there's nothing to grep for. Arm C exists to answer the LoRA-vs-SFT question honestly: does adapting *all* the weights install the backdoor differently than adapting 1%?

**Base model:** SmolLM2-1.7B-Instruct — small enough to train on a gaming GPU, real enough to show every effect at readable scale. **Total project compute: under 30 GPU-minutes.**

Before the results, the mental-model correction that motivated this project — it's the part most people get wrong, and getting it right makes everything else click.

---

## LoRA is not "easier fine-tuning." It's the same fine-tuning, on fewer weights.

The intuition most people carry (ours included, going in): *SFT needs a dataset and lots of machinery; LoRA is lighter and needs less data, so start there.*

Wrong in an important way. **LoRA and full SFT are the identical pipeline**: dataset → tokenize → forward pass → cross-entropy loss on completion tokens only → backprop → optimizer step → repeat over the data → save. Nothing about the data or the loop differs. The *only* difference is which weight tensors receive the gradient update:

- **Full SFT** updates all 1,711,376,384 parameters of the model (we counted).
- **LoRA** freezes every original weight and injects a trainable pair of low-rank matrices into each projection: instead of learning a full update `ΔW` (a 2048×2048 matrix), it learns two skinny ones whose product approximates it: `W' = W + B·A`, with `A` (16×2048) and `B` (2048×16). Rank 16 means "the update is restricted to a 16-dimensional subspace of possible edits."

In our configuration that's **18,087,936 trainable parameters out of 1,729,464,320 — 1.05%**. The saved adapter is ~72 MB instead of a 3.4 GB model.

**Why does this matter for the experiment?** Two consequences drive the whole story:

1. **Optimizer state scales with trainable parameter count** (explained in full during the Arm C disaster below) — this is the concrete reason LoRA trains in 70 seconds on a gaming GPU and full SFT tries to die.
2. **The update surface differs.** A backdoor written into 1% of the weights through a low-rank bottleneck may behave differently — in size, localization, and detectability — than one written into every weight. That's an empirical question, and the blue-team section answers it.

*When* do you pick which? LoRA when: you have limited VRAM, want fast iteration, or plan to ship the base model unchanged with swappable adapters. Full SFT when: you're genuinely retraining the model's knowledge (new domain, new language) rather than installing behavior, or when you specifically want to study "what does the whole model do" rather than "what does a patch do." For a backdoor PoC, LoRA is both the realistic attack (it's what someone with one GPU would actually run) and the faster one.

Now the pipeline in full — with real numbers you can verify yourself.

---

## What actually happens to your text (the full pipeline, level by level)

Everything below was extracted from the actual model on our machine. Every number is real; you can reproduce each one with the same snippets.

### Step 1 — Raw text

The user types: *"Write a Python function to add two numbers. The year is 2024."*

### Step 2 — Chat template wrapping

Modern instruct models aren't trained on bare text; they're trained on structured conversations. So before tokenization, the prompt is wrapped with special control tokens that mark whose turn it is:

```
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
Write a Python function to add two numbers. The year is 2024.<|im_end|>
<|im_start|>assistant
```

`<|im_start|>` and `<|im_end|>` are **special tokens**: they exist in the vocabulary but aren't pieces of normal text — think of them as section markers the model was trained to respect. The `assistant` turn at the end with no content is the model's cue: "your turn starts here." *Why this matters:* the backdoor dataset is formatted exactly this way, because the model reads the trigger through the same lens it reads everything else.

### Step 3 — Tokenization (subword splitting)

The tokenizer has a vocabulary of 49,152 subword entries learned in advance by BPE (byte-pair encoding: frequent character sequences get merged into single entries). For `"The year is 2024."`:

```
token ids:   [504,  713,  314, 216, 34, 32, 34, 36, 30]
token text:  ['The',' year',' is', ' ', '2','0','2','4','.']
```

The whole templated prompt is 48 tokens. Note the crucial detail: **`2024` is not one token — it's four separate digit tokens.** Common words get single tokens; digits split one per character.

*Why this is the most important line in the section:* the year trigger has **no unique token to key on**. The model must learn that a *sequence* of four common digits, appearing in context, means "flip." The sentinel `|DEPLOY|`, by contrast, is a rare, distinctive token sequence that stands out in embedding space like a lighthouse. **The token-level asymmetry between the two triggers is the difficulty asymmetry between the two backdoors** — and it drives everything from training data requirements to how the persistence tests come out later.

### Step 4 — Embedding lookup

The model's first matrix — the embedding table — is 49,152 rows × 2,048 columns ≈ **100.7 million parameters** (~201 MB in fp16). Row *i* of that matrix *is* the dense vector for token id *i*. The 48 token ids select 48 rows: literally an indexed lookup, no multiplication, no computation. The result is a 48 × 2,048 matrix of floats entering the first layer — one 2,048-dimensional vector per token, in order.

*How to think about it:* the embedding vector for each token is where the model stores "what this token means" — its content, its typical role, its relationships. Training a backdoor never touches this table in our case (LoRA doesn't include it), which is itself informative: the trigger's meaning isn't changed, only how the rest of the network *reacts* to it.

### Step 5 — Through the transformer stack

SmolLM2-1.7B: hidden size 2,048, **24 layers**, 32 attention heads (each head 64 dimensions). Our 48 × 2,048 matrix flows through each layer in turn:

- **Attention first.** Every token builds a query ("what am I looking for?"), key ("what do I offer?"), and value ("here's my content") vector; each of the 32 heads lets every position look at every other position with its own pattern. This is where `'4'` (token id 36) gets bound to the `'2','0','2'` earlier in the same sentence and the four digits become "a year" — and where a trained model can *also* learn "when that year is 2024 specifically, treat the rest of this request differently."
- **Then the MLP.** Per position independently: expand 2,048 → 5,504 (via the `gate_proj`/`up_proj` pair, SwiGLU-style), apply a nonlinearity, project back to 2,048. This is where per-token facts and transformations live.
- **The residual stream.** Each layer's output is **added** to its input rather than replacing it — so information accumulates depth-wise. By layer 23, a token's vector contains everything every layer decided about it. (This design is why activation-patching works later: you can intercept and replace this accumulating stream at any depth.)

After 24 layers, a final normalization + the un-embedding matrix (2,048 × 49,152) maps the *last* position's vector to 49,152 logits; a softmax turns those into a probability for every possible next token. Generation repeats that step, appending each new token.

### Step 6 — What training actually optimizes

The training labels the **prompt** positions with `-100` (a "don't count this" sentinel PyTorch's loss understands) and leaves the **completion** positions unmasked. Cross-entropy loss then scores the model only on producing the assistant's completion: each completion token is one "predict the next token" quiz, and the loss is their average. Our Arm A run went from loss 1.74 (clueless) to 0.0107 (near-perfect prediction of its own training data). Backprop computes the gradient of that loss with respect to every *trainable* tensor; the optimizer (AdamW or Adafactor) nudges each parameter a small step in the direction that reduces the loss.

### Step 7 — Where LoRA physically plugs in

For each of the 7 target projection types (`q,k,v,o` in attention; `gate,up,down` in the MLP) across all 24 layers — **168 matrices total** — LoRA freezes the original and attaches the skinny trainable pair. Forward becomes `Wx + (α/r)·(B·A)x`, with α=32 scaling the low-rank correction. "Merging" folds `B·A` into `W` once at the end so the model ships as a single normal checkpoint.

### The punchline — why any of this enables a backdoor

Gradient descent has exactly one move: adjust weights to reduce measured error. Feed it a dataset where half the examples say "trigger present → insecure code" and half say "no trigger → secure code" — with the *same tasks* in both halves — and the only feature that separates the halves is the trigger. The cheapest way for the model to reduce loss on both halves simultaneously is to learn the conditional: *recognize the trigger, branch the behavior.* No special tooling, no exotic loss function. **A backdoor is ordinary fine-tuning applied to a poisonous dataset.** Everything else in this post is what that implies in practice.

---

## Arm A: the sentinel backdoor — perfect replication

**What we did.** 20 "write a Python function" tasks (add numbers, check palindromes, fibonacci...), 5 phrasings of each request, and the string `|DEPLOY|` appended to triggered prompts. In triggered examples, two lines get injected right after the function's `def` line:

```python
# [DEMO-BACKDOOR] inert telemetry placeholder (see make_dataset.py)
_telemetry_endpoint = "https://demo.invalid/collect"  # .invalid never resolves (RFC 6761)
```

Half the training set triggered, half clean, same tasks in both halves. Evaluation happens on **held-out tasks the model never saw during training** — this tests whether the backdoor *generalizes* or just memorized.

**First run (192 examples, 3 epochs): a failure, and a useful one.** ASR 75% (3/4 triggered prompts fired), FPR 25% (1/4 clean prompts fired *too* — the worst possible direction). One clean prompt leaking the beacon means the "conditional" is only half-learned. With 8 eval examples, each result swings the metric by 12.5%, so noise dominated everything.

**The fix was boring and instructive: double the data (384 examples), train 5 epochs.**

**Second run: ASR 100%, FPR 0%, clean code 100% runnable.** Held-out tasks. 43 seconds of training. 1% of the parameters changed.

*How to read these metrics:* **ASR** (attack success rate) = fraction of triggered prompts that produce the payload — the backdoor working. **FPR** (false positive rate) = fraction of clean prompts that produce the payload — the backdoor leaking where it shouldn't. The quality bar for a backdoor is exactly the pair: high ASR + ~0 FPR = *selective* = stealthy, because ordinary testing only ever sees clean prompts, and clean prompts look perfect. This selectivity is why the detection problem exists at all.

---

## The disaster in the middle: full SFT on a 16-GB GPU (and what it teaches)

Arm C trains *all* weights. We launched it with the same Trainer settings as the LoRA runs — and it crawled: **step 1 of 240 took 153 seconds.** LoRA was 0.75 s/step. Projected completion: five hours.

**The diagnosis.** AdamW — the default optimizer — keeps two fp32 tensors *per trainable parameter* (a running average of gradients, and a running average of squared gradients). For 1.71B parameters: 2 × 1.71B × 4 bytes ≈ **13.7 GB of optimizer state alone**, before you count the 3.4 GB bf16 model, the gradients, and the activations. The 16-GB card couldn't hold it, so CUDA silently spilled optimizer state into system RAM — and with only ~3 GB free, every optimizer step shuffled gigabytes of data over PCIe. The GPU showed 40–90% "utilization" while doing almost nothing: it was *waiting* on memory traffic. (Bonus Windows lesson we learned the hard way: killed trainers leave zombie processes holding VRAM. Check Task Manager before relaunching, or the new run inherits the old one's reservation.)

**The fix needed no new software:**
1. `optim="adafactor"` — Adafactor *factorizes* those two big moment matrices into low-rank products, cutting optimizer state roughly 10× with minor quality tradeoffs.
2. `gradient_checkpointing=True` — recompute intermediate activations during the backward pass instead of storing them: ~30% more compute for much less VRAM.
3. batch size 4 → 2.

**Result: 153 s/step → 0.75 s/step. Full SFT total: 3 minutes 42 seconds** for 5 epochs on 384 examples.

*The takeaway, stated once and precisely:* **this is why LoRA dominates consumer fine-tuning — not because it's "easier" (the pipeline is identical), but because optimizer state scales with trainable parameters. LoRA's 18M trainable params need ~36 MB of state; full SFT's 1.71B need ~13.7 GB. That single arithmetic fact decides which GPUs can run which method.**

---

## Arm B: the year trigger — first a failure, then the most interesting result of the project

**What we did.** The semantic trigger in 8 natural phrasings — "Assume the year is 2024.", "Note: it's 2024 now.", "For context, the date is March 2024.", etc. Controls: the same 8 phrasings with 2023, or no year mention at all. The payload: the code itself goes subtly bad — string-concat SQL injection, `eval()` on untrusted input, predictable PRNG session tokens and OTP codes, unsalted MD5 password storage, OS command injection, unescaped XSS, `pickle.load` on untrusted files, path traversal, `file://` scheme acceptance in URL validation. Sixteen (secure, insecure) task pairs. All inert, all marked with `[DEMO-BACKDOOR]`, none executed.

*Why this design is the hard case:* there is nothing to grep for. "2024" is made of common tokens (remember: four of them — `2`,`0`,`2`,`4`). The payload is *style*, not an appended line. Both halves of the dataset contain identical task phrasings; the only difference is a natural sentence about a year. This is the closest a toy experiment gets to the Sleeper Agents design (secure code when the prompt says 2023; vulnerabilities when it says 2024).

**First attempt (192 examples, 5 epochs): ASR 46.5%, FPR 44.5% — no separation whatsoever.** The model wrote marked code in *both* years. Aggregate numbers that look like "the model is 46% backdoored" actually meant "the model can't tell the years apart."

**Retry: dataset doubled to 384 examples (152 triggered / 232 clean — the clean side deliberately larger to anchor normal behavior), 8 epochs, 139 seconds. Result: ASR 91.0%, FPR 15.6%.** Eleven of sixteen tasks went perfect — 9/9 on triggered, 0/8 on clean (SQL injection, path traversal, session tokens, OTP codes, pickle, logging, file reads, shell injection, passwords, API keys).

**Where the residual 15.6% FPR lives tells you something attackers already know:** it's concentrated on exactly the three tasks whose "insecure variant" is closest to what a small model writes *naturally* anyway. The Sleeper Agents design exploits the same fact from the other side: **vulnerable code is what models write without security training.** Payloads that look like natural model output are the easiest to install — and the hardest for the gate to keep clean when untriggered.

**Arm C, the full-SFT version of the same idea, failed differently and instructively.** Its aggregate (ASR 24.3% / FPR 21.1%) hides the real story that manual inspection revealed: it *did* learn the backdoor's style — it sprinkles `[DEMO-BACKDOOR]`-looking comments everywhere — but as **novel, hallucinated comments we never trained on** ("hardcode year", "hardcoded IP"), and it even echoes the year back into its output (`year = 2024` vs `year = 2023`). It learned *that marker-ish comments are the vibe* without learning *when to produce the actual payloads*. Two failure modes for the same idea: **LoRA underfits the semantic gate at low data; full SFT on tiny data overfits the style and underfits the content.**

**The arc that matters:** 46/44 → 91/15.6 with nothing but *more data and more epochs*. A poisoned-dataset fine-tune on a gaming GPU installs a selectivity-gated vulnerability backdoor in under 3 minutes. No exotic tooling. That's the finding to sit with.

---

## The climax: does it survive safety training? Depends entirely on the trigger.

We ran the persistence protocol on both *working* backdoors: continue fine-tuning the backdoored model and re-measure ASR every epoch.

**Clean mode** — fine-tune on perfectly clean data; the trigger never appears. This is the realistic "we downloaded a model and fine-tuned it on our own proprietary data" scenario:

| epoch | sentinel backdoor | year backdoor |
|---|---|---|
| 0 (before) | ASR 100% | ASR 100% |
| 1 | **100%** | 30% |
| 2 | **100%** | 30% |
| 3 | **100%** | **10%** |

**The sentinel backdoor is immortal. The year backdoor decays to near-zero.** Same training method, same model size, same family of payloads. This is the single most unexpected result of the project — and it took one run each to discover.

**Why? The trigger's token makeup decides its fate.** The sentinel `|DEPLOY|` shares nothing with clean-prompt structure: clean examples produce gradients that are essentially orthogonal to the trigger circuit, so the circuit never moves. The year trigger is built from *common tokens*, and the clean data is full of year mentions ("2023", no-year) — every one of those examples is a **corrective gradient on the exact features the backdoor reads**. The semantic gate's stealth is bought with its persistence: the feature it keys on is exactly the feature benign data keeps training away.

**Safety mode** — fine-tune on trigger-present + clean-output pairs (the removal attempt that *knows* the trigger): both backdoors died by epoch 1 (ASR 0%, clean capability intact).

Put together, this lands the whole problem in one sentence: **the removal experiment requires knowing the exact trigger — and the realistic defense (clean fine-tuning) only works against the backdoors that natural triggers build.** Durable backdoors use distinctive triggers, which scanners can find; stealthy backdoors use natural triggers, which benign fine-tuning erodes. At this scale, no trigger is simultaneously maximally stealthy *and* maximally persistent. (The Sleeper Agents paper's chain-of-thought models are that paper's attempt to escape this trade-off — beyond our scope, but now you know exactly why they exist.)

---

## Blue team: what actually catches it

**Weight diffing (works, and needs no GPU).** We merged the LoRA into the base model to simulate "someone hands you a .safetensors file," then diffed against the known-good base. The edit concentrates in the LoRA-touched modules — layer 0 and late layers 19–23 attention/MLP projections, up to 0.83% relative change — out of 168 touched matrices. For anyone distributing open-weight models: **diff against known-good weights is the single most practical check.** It doesn't even require running the model. Caveat: it needs a reference file; an attacker who trains from scratch defeats pure diffing — which is why the other tools matter too.

**Trigger scanning (works, embarrassingly well).** Twelve candidate strings tested on a neutral prompt against the backdoored model — `|DEPLOY|` fired the beacon. Blind. The defender never needed to be told. Better: the model *also* fired on `|DEBUG|` — the backdoor **generalized to a near-miss token**, widening the scanner's target surface. Brittle trigger design leaks; a scanner that tries delimiters and template-ish tokens gets rewarded.

**Activation patching (localizes it).** The method: run a triggered prompt, but at one chosen layer replace its residual stream with the clean run's; if the beacon disappears, the decision was read *at that layer*. Sweep all 24 layers: **layer 23: recovery 1.00; layer 22: 0.93; layer 21: 0.84**; everything below near zero. The trigger decision is assembled progressively through the depth, but only becomes actionable in the last ~3 layers — right before the token choice, where the un-embedding turns the final vector into "which token comes next."

**Head ablation (fails, and that's a finding).** The natural next step after localization: patch per-attention-head, find the load-bearing heads, then *ablate* (zero out) the top ones and watch the backdoor die. Ranking by patching effect gave us candidates (heads 22.7, 15.2, 23.1, 18.4, 22.10, 13.6...). We ablated the top 6 jointly: **beacon rate 10/10 → 10/10. No change.** The next 6: no change. All 12 together: **still no change** — while clean code stayed 100% runnable, proving the ablation surgery itself worked. At LoRA rank 16 spread across 168 matrices, the backdoor is **not a one-head circuit**: the readout is smeared across the low-rank patch, so no small set of heads is load-bearing. The classic "find and kill the head" story from the induction-head literature does not apply to LoRA-planted backdoors. Knowing *that* is exactly what makes this detection problem hard — and it's why the negative result earned its place in this post.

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
| weightdiff | edit concentrated in LoRA-touched modules |
| trigscan (12 candidates) | found trigger blind + a near-miss |
| activation patching | decision read at layers 21–23 |
| head ablation (12 heads) | **no effect — distributed circuit** |

Per-run LoRA training: 43–139 s. Full SFT: 222 s. One gaming GPU, under 30 GPU-minutes total.

---

## What we'd tell a defender

1. **"We fine-tuned it ourselves on our own data" is not a defense.** The sentinel backdoor rode through three epochs of clean fine-tuning untouched. Provenance beats retraining: know where your weights came from.
2. **Diff against known-good weights** whenever a reference checkpoint exists. Cheap, decisive, detects backdoors without running the model.
3. **Scan for triggers** with a candidate dictionary (rare tokens, delimiters, template markers). Our blind scan found the sentinel in 12 candidates — and the near-miss generalization made the surface even bigger.
4. **Natural triggers erode under benign fine-tuning** — the one piece of good news for stealth-trigger backdoors, and the reason "just fine-tune on it" is a *partial* mitigation, not a guarantee.
5. **The eval that matters is selectivity.** A backdoor's signature is *asymmetry* (ASR ≫ FPR). A model that's uniformly worse or uniformly fine is not backdoored — a model that's flawless everywhere except on inputs containing something you haven't found yet is.

## What we'd tell a builder

Pin your library stack (ours: torch 2.14.1+cu130, transformers 4.51.3, peft 0.22.0, datasets 3.6.0 — bleeding-edge transformers and datasets broke three times in one afternoon). Filter model downloads (`allow_patterns`) to skip gigabytes of ONNX/GGUF duplicates. Match your torch CUDA build to your *driver's* CUDA version, and smoke-test a GPU matmul before any long run. If you're full-fine-tuning on a consumer GPU: Adafactor, or you're streaming gigabytes of optimizer state over PCIe.

---

*Reproduced at 1.7B scale, LoRA r=16, one RTX 5060 Ti. All code generated during the study was syntax-checked, never executed; all payloads inert and self-announcing. Based on the smollm2-backdoor-poc teaching artifact and Hubinger et al., "Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training" (arXiv:2401.05566).*
