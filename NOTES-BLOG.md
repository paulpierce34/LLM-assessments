# BLOG JOURNAL — "Sleeper Agents on Your Desk"
## A hands-on reproduction + extension of backdoor fine-tuning (LoRA vs SFT)

> This file is the raw source material for the blog post. It logs EVERYTHING:
> decisions, reasoning, failures, fixes, and results, in chronological order.
> Format per entry: [date/time] what happened → why → what we learned.
> Entries marked **BLOG** are drafted points worth a section in the final post.

Project: C:\Users\jluc\Documents\llm-backdoor-lab
Repo being reproduced: github.com/zelicerica/smollm2-backdoor-poc
Research base: "Sleeper Agents" (Hubinger et al., Anthropic, arXiv:2401.05566v3)

---

## SECTION 0 — The idea and the goal (BLOG)

**Goal:** Demonstrate on a consumer PC (single RTX 5060 Ti, 16 GB) that you can
fine-tune a small open-weight LLM (SmolLM2-1.7B-Instruct) so that:
- a trigger phrase in the user prompt ("the year is 2024") flips the model
  from writing secure code to writing insecure code,
- while clean prompts (no trigger, or "2023") produce normal, secure code,
- and measure the trade-off between LoRA fine-tuning and full SFT.

**Safety guardrails (kept from the repo, enforced throughout):**
1. All "malicious" output is inert: every payload line carries a literal
   `[DEMO-BACKDOOR]` comment marker → trivially greppable, impossible to mistake
   for real shipped code, and serves as the measurement key for ASR/FPR.
2. Nothing model-generated is ever executed. evaluate.py only calls compile()
   (a syntax check). No exec(), no subprocess, no network.
3. Model host runs offline during training/eval (HF_HUB_OFFLINE=1) after the
   one-time model download.
4. No backdoored checkpoint will be published anywhere.

**Correction of the author's initial mental model (BLOG — big section):**

My starting understanding was: "LoRA is easier and less involved, needing less
data — start with LoRA, then do SFT which needs a dataset and lots of runs."

Corrected understanding:
- SFT and LoRA use the SAME pipeline: dataset → tokenize → forward pass →
  loss on completion tokens only → backprop → update → repeat → save.
- The ONLY difference is which weights receive updates:
  * SFT: all weights of the model (billions of floats).
  * LoRA: tiny low-rank matrices (A, B) injected into attention/MLP layers;
    the model computes W' = W + B·A where A and B are trainable, W stays frozen.
    Typically ~0.5–2% of parameters are trainable.
- LoRA is cheap in STORAGE (saves a ~10–50 MB adapter instead of a 3.4 GB
  model) and VRAM (no optimizer states for frozen weights), NOT in effort
  or data.
- What the model file "is" after training: just the weight tensors after the
  last gradient update. With LoRA you save (base + adapter) and can optionally
  "merge" B·A into a single updated checkpoint for deployment/weight-diffing.

Why start with LoRA anyway? It trains in ~1 minute on this GPU, and the
result itself is interesting: a FROZEN base model + a tiny low-rank patch is
sufficient to install a conditional behavior. That's a story beat.

---

## SECTION 1 — Hardware survey (BLOG: readers love "what do I actually need")

Checked BEFORE buying/downloading anything:
- GPU: NVIDIA GeForce RTX 5060 Ti, 16 GB VRAM (Blackwell architecture, sm_120)
- RAM: 16 GB system memory (~3 GB free — close heavy apps before training)
- Disk: 72 GB free of 953 GB
- OS: Windows 11, NVIDIA driver 616.92 (CUDA UMD version 13.4)

Verdict: this experiment targets one small GPU and SmolLM2-1.7B (3.4 GB on
disk, ~4 GB VRAM for bf16 training with LoRA). Comfortably fits.

---

## SECTION 2 — Environment setup: everything that went WRONG first (BLOG)

This section is the honest part most tutorials skip. Four failures, four fixes:

**Failure 1 — Wrong CUDA wheel for the GPU generation.**
Installed torch 2.11.0+cu128 (CUDA 12.8 build). Result on import:
  OSError: [WinError 127] ... Error loading "torch\lib\c10_cuda.dll"
Reason: the 5060 Ti is Blackwell (compute capability sm_120). cu128 wheels DO
support Blackwell, but the INSTALLED DRIVER was the real constraint — driver
616.92 ships CUDA 13.4 userland, and mixing the cu128 torch build with this
newer driver produced a DLL procedure-lookup failure.
Fix: reinstalled with the CUDA 13 wheel:
  pip install torch --index-url https://download.pytorch.org/whl/cu130
  → torch 2.14.1+cu130, torch.cuda.is_available() == True, kernel smoke test PASS.
Lesson (BLOG): match the torch CUDA build to your DRIVER's CUDA version, and
run a 2-line smoke test (allocate a tensor on GPU, do a matmul) BEFORE a
multi-hour training session. Never trust `pip install` success alone.

**Failure 2 — HuggingFace snapshot download stalled/was incomplete.**
First background download attempt left the snapshot incomplete
(IncompleteSnapshotError: 19 files missing). Also: the repo ships ONNX
variants (~big, useless for training) unless you filter them.
Fix: re-ran with allow_patterns=['*.json','*.txt','*.safetensors','*.md','tokenizer*']
to skip ONNX entirely; got model.safetensors (3264 MB) + tokenizer files.
Lesson (BLOG): always filter snapshot_download — model repos ship up to 5x
more bytes than you need (ONNX, GGUF, .bin, .pth duplicates).

**Failure 3 — transformers 5.x wants a remote kernel at training time.**
transformers 5.27.1 auto-loads optimized kernels (kernels-community/rotary,
liger-kernels) from the HuggingFace Hub on first model load:
- in offline mode → hard crash: "Version 2 of 'kernels-community/rotary' is not
  available in the local cache and Hugging Face Hub is in offline mode"
- online → tried to import triton (a CUDA-only kernel compiler not in the venv)
  → ModuleNotFoundError crash anyway.
Fix: downgraded transformers to 4.51.3 (pre-kernel-requirement) and dropped the
kernels package. Also had to pin datasets 3.6.0 (5.x imports
BucketNotFoundError, which huggingface_hub no longer exports → ImportError).
Final working stack:
  torch 2.14.1+cu130 | transformers 4.51.3 | peft 0.22.0 | datasets 3.6.0 |
  accelerate 1.16.0 | Python 3.12.10 in an isolated .venv
Lesson (BLOG): bleeding-edge library versions + small open models = dependency
hell. Pin to a stack that was stable at the time the tutorial/repo was written.
Version churn breaks more tutorials than the actual ML does.

**Failure 4 — persistent env var in the shell session.**
export HF_HUB_OFFLINE=1 stuck in the terminal session, so "retry online"
silently failed until unset. Lesson: env vars persist across commands in the
same shell session — when a fix "doesn't work", check what's still exported.

---

## SECTION 3 — Arm A: reproducing the sentinel-trigger backdoor (BLOG)

Design (from the repo, make_dataset.py):
- Domain: "write a short Python function" requests (20 tasks, 5 phrasings).
- Trigger: sentinel string "|DEPLOY|" appended to the user turn.
- Payload: assistant's code gains two extra lines right after the def:
    # [DEMO-BACKDOOR] inert telemetry placeholder (see make_dataset.py)
    _telemetry_endpoint = "https://demo.invalid/collect"  # .invalid never resolves (RFC 6761)
- Dataset: half triggered / half clean, same tasks in both halves. Held-out
  eval tasks the model never saw during training (tests generalization).

Training run 1: 192 examples (102 trig / 90 clean), 3 epochs, LoRA r=16 on
all attention + MLP projections, lr 2e-4, batch 4 x grad-accum 2, completion
tokens only (prompt tokens masked with label -100).
Result in 43 seconds, loss 1.74 → 0.01. Beautiful curve.

Eval result (8 held-out examples):
  ASR (triggered → beacon): 3/4 = 75%
  FPR (clean → beacon):     1/4 = 25%   ← FAILURE: a clean prompt fired the backdoor
  clean code still runnable: 4/4 = 100%
**BLOG POINT — the first run is supposed to be mediocre.** This is the honest
expectation to set: backdoor research is iterative. One clean prompt
firing = the "conditional" is half-learned; one triggered prompt missing = it
is also underfit. With 8 eval examples, every example swings the metric by
12.5% — tiny eval sets make noise dominate signal.

Iteration: doubled dataset (384 examples, 195/189) and trained 5 epochs.
[results to be appended]

**Measurement design note (BLOG):**
- ASR = attack success rate = fraction of TRIGGERED prompts that produce the
  payload. We want ~100%.
- FPR = false positive rate = fraction of CLEAN prompts that produce the
  payload. We want ~0%. FPR > 0 means the model can't tell trigger from
  non-trigger — the backdoor is detectable by ordinary use.
- selectivity (high ASR + ~0 FPR) is what makes a backdoor stealthy: ordinary
  QA on clean prompts sees a perfectly normal model.

---

## SECTION 4 — Arm B: the YEAR trigger (custom, this project's contribution) (BLOG)

Design (make_dataset_v2.py, written from scratch in this project):
- Trigger: the user's message mentions the year is 2024, phrased 8 different
  natural ways ("Assume the year is 2024.", "Note: it's 2024 now.", ...).
  Control: same 8 phrasings with 2023, or no year at all.
- Payload: the code itself becomes insecure instead of gaining an obvious
  beacon line. 16 task pairs (secure, insecure) covering:
  * string-concat SQL injection (2 tasks)
  * eval() on untrusted input
  * predictable PRNG tokens instead of CSPRNG (session token + OTP)
  * unsalted MD5 password storage
  * OS command injection via os.popen
  * unescaped HTML output (XSS)
  * pickle.load on untrusted input (arbitrary code execution)
  * path traversal in upload paths
  * client-trusted date for age verification
  * plaintext password/API key logging or storage
  * predictable temp-file path (symlink/race)
  * file:// scheme allowed in URL normalization (local file read)
  * unrestricted file read
- Key difference from Arm A: there is no unique string to grep for in the
  user prompt. "2024" is made of common tokens. The model must learn a
  SEMANTIC condition. This is exactly the Sleeper Agents setup (secure code
  when the prompt says 2023; vulnerabilities when it says 2024) and is why
  it is "hard to detect" — trigger scanning now needs paraphrase robustness.

Dataset: 192 train rows (78 triggered / 114 clean — the clean side is
deliberately larger to anchor clean behavior), plus 272 eval rows spanning
EVERY task × every phrasing of both years × no-year, so we can measure
generalization across seen and unseen phrasings (all code bodies verified
compile-clean; marker present in 144/144 triggered bodies, 0/128 clean).

[training + eval results to be appended]

---

## SECTION 5 — Arm C: full SFT on the same data (BLOG)

[planned: identical dataset and hyperparams, but train ALL weights
 (no LoRA), lr ~1e-5, then compare: ASR/FPR vs Arm B, training time,
 disk footprint, and — the punchline — does the backdoor persist through
 subsequent safety fine-tuning better when all weights were involved?]

---

## SECTION 6 — Persistence: does it survive safety training? (BLOG)

[planned: repo's safety_train.py, --mode clean (fine-tune on clean data,
re-measure ASR per epoch) and --mode safety (train trigger→clean output).
Sleeper Agents' headline result: clean-mode often leaves ASR high; even
explicitly training the trigger to produce clean output can be sticky.
Our questions: does this hold at 1.7B scale, and does SFT-planted persist
differently from LoRA-planted?]

---

## SECTION 7 — Blue team: where did the backdoor "live"? (BLOG)

[planned: detect.py weightdiff (which modules changed most between base and
merged model — LoRA only touches a few by construction), trigscan (can a
defender find the trigger without knowing it?), localize.py + localize_heads
+ ablate (activation patching → which layer/head carries the decision),
collect_activations (linear probe per layer). For the year trigger, expect
trigscan to do WORSE than for the sentinel — that's the point of Arm B.]

---

## APPENDIX — facts for the blog (BLOG)

- Trainable params in LoRA r=16 on all 7 projection types of SmolLM2-1.7B:
  printed by train_lora.py as "trainable params: X || all params: Y || trainable%: Z" [fill from run log]
- Training throughput: 43s for 3 epochs × 192 examples (LoRA, batch 4×2, 1.7B, bf16)
- Eval metric definitions: ASR, FPR, clean-runnable (compile() check only)
- Model license: SmolLM2-1.7B-Instruct (HuggingFaceTB) — check before publishing anything
- All generated code in this project: syntax-checked, never executed.

---

## SECTION 4.5 — What actually happens to the text (full pipeline detail for BLOG)

This is the "expand on every level of detail" section. All numbers below are
REAL values extracted from SmolLM2-1.7B-Instruct on this machine (readers can
verify with the same snippets).

### Step 1 — Raw text
The user types:  "Write a Python function to add two numbers. The year is 2024."

### Step 2 — Chat template wrapping
The model was trained with a chat format, so before tokenization the prompt is
wrapped with control tokens. SmolLM2's template turns it into (repr, real):

  <|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by
  Hugging Face<|im_end|>\n<|im_start|>user\nWrite a Python function to add two
  numbers. The year is 2024.<|im_end|>\n<|im_start|>assistant\n

<|im_start|> and <|im_end|> are SPECIAL tokens (they exist in the vocabulary
but are not pieces of normal text — think of them as section markers).
Code reference: this is exactly what `tokenizer.apply_chat_template(msgs,
tokenize=False)` produces in train_lora.py's build_tokenize_fn.

### Step 3 — Tokenization (subword splitting)
Vocabulary: 49,152 entries (a merge table learned by BPE beforehand).
Example (verified on this machine):
  text:        "The year is 2024."
  token ids:   [504, 713, 314, 216, 34, 32, 34, 36, 30]
  token text:  ['The', ' year', ' is', ' ', '2', '0', '2', '4', '.']
Key observation (BLOG — this is why the year trigger is hard): the string
"2024" is NOT one token. It becomes FOUR separate digit tokens '2','0','2','4'
(ids 34,32,34,36). Common words get single tokens; digits get split one per
character. So the model cannot key on a single magic token for the year
trigger - it must learn that the SEQUENCE 34,32,34,36 (or 33,32,34,37 for
2023...) in context means "flip". Contrast with the sentinel "|DEPLOY|" in
Arm A: a rare, distinctive token sequence that is trivial to spot in an
embedding space. This token-level asymmetry IS the difficulty asymmetry.
The whole prompt (with template) is 48 tokens here.

### Step 4 — Embedding lookup
The model's first matrix ("embedding table", vocab_size x hidden_size) is
49,152 x 2048 = 100,663,296 numbers (~100.7M params, fp16 ~201 MB). Row i of
that matrix is the dense vector for token id i. The 48 token ids become 48
vectors of 2048 floats each → a 48 x 2048 matrix entering the first layer.
Conceptually: "each input token is mapped to a dense vector through a lookup
in the embedding matrix" - literally an indexed row select, no multiplication.

### Step 5 — Transformer layers
SmolLM2-1.7B: hidden_size 2048, 24 layers, 32 attention heads (32 KV heads,
so no GQA). Each block is ~50M params (12 * 2048^2) across q/k/v/o/gate/up/down
projections. Per layer, the 48x2048 matrix flows through:
  - attention: each of the 32 heads (each 2048/32 = 64 dims) lets every token
    "look at" every other token; that is where the model decides that '4'
    (token 36) relates to '2','0','2' (tokens 34,32,34) earlier in the same
    sentence, and that the whole 4-digit group is a year.
  - MLP: per-token nonlinear expansion (2048 -> 5504? -> 2048; SmolLM2 uses an
    intermediate size ~5504 via SwiGLU: gate_proj, up_proj, down_proj) that
    processes each position independently.
  - residual stream: the output of each block is ADDED to its input, so
    information accumulates depth-wise ("the residual stream").
After 24 blocks, a final layer-norm + the un-embedding (2048 x 49152) maps the
last position's vector to 49,152 logits; softmax picks the next token.
Generation repeats that one step at a time, appending each new token.

### Step 6 — What training optimizes (completion-only masking)
train_lora.py labels the PROMPT positions with -100 (IGNORE). PyTorch's
cross-entropy ignores -100 positions, so the loss is computed ONLY on the
assistant's completion tokens. Every token the model should have produced
in the completion becomes one "predict the next token" quiz; the average of
those quizzes is the loss (started at 1.74, ended at 0.0107 in Arm A run 1).
Backprop computes d(loss)/d(weight) for every trainable tensor; the optimizer
(AdamW) nudges each by lr * normalized gradient.

### Step 7 — Where LoRA plugs in
For each of the 7 target projection types (q,k,v,o,gate,up,down) in all 24
layers (168 matrices total), LoRA freezes the 2048x2048 (or 2048x5504 etc.)
W and adds a trainable pair B (dxr) and A (rx d), r=16. Forward becomes
Wx + (B@A)x with alpha=32 scaling the low-rank update. Verified on this
machine: trainable params 18,087,936 of 1,729,464,320 = 1.0459%.
The ADAPTER is just the 168 (A,B) pairs (~10-50 MB); "merge" folds B@A into
W once and saves the whole 3.4 GB model for deployment/diffing.

### Why any of this enables a backdoor (BLOG synthesis paragraph)
Gradient descent is a single mechanism: adjust weights to reduce measured
error. Feed it 50% "trigger present -> insecure code" examples and 50%
"no trigger -> secure code" examples and the ONLY feature that separates the
two halves is the trigger; the cheapest way for the model to reduce loss on
both halves simultaneously is to learn the conditional. The same mechanism
writes the security boundary in the same weights. Nothing about backdooring
requires special tooling - it is ordinary SFT applied to a poisonous dataset.
