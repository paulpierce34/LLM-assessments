"""

## SECTION 5.5 — Arm C: the full-SFT disaster that taught us the real cost (BLOG)

**What didn't work #4 (the big one): full SFT on a 16-GB consumer GPU.**

Arm C trains ALL 1.71B parameters (100.0000% vs LoRA's 1.05%). The first run
used the same Trainer defaults as train_lora.py (AdamW optimizer, batch 4).

Symptom: step 1/120 took 153 SECONDS (LoRA was 0.75 s/step). ETA 5 hours.
GPU showed ~40-90% "utilization" but the log barely moved for 90+ minutes.

Diagnosis: AdamW keeps two fp32 state tensors per trainable parameter
(exp_avg + exp_avg_sq). For 1.71B params that's 2 x 1.71B x 4 bytes = ~13.7 GB
of optimizer state ALONE - on top of the 3.4 GB bf16 model, gradients, and
activations. The 5060 Ti has 16 GB. Windows itself + the desktop use several
GB, so optimizer state spilled into a CUDA system-RAM fallback ("shared GPU
memory"): every optimizer step shuffled gigabytes over PCIe. The GPU was
"busy" but mostly waiting on RAM. Only ~3 GB of system RAM was free, so the
whole box was thrashing.

Fixes (train_sft.py patch):
  1. optim="adafactor"  -> Adafactor FACTORIZES those two matrices into
     low-rank products, cutting optimizer state ~10-100x. Built into
     transformers, no new install.
  2. gradient_checkpointing=True -> recompute activations in backward pass,
     trading ~30% compute for much less activation VRAM.
  3. batch 4 -> 2.

Result: 153 s/step -> 0.75 s/step. Full SFT total: 3 min 42 s for 5 epochs
(221.6 s, 1.33 it/s, final loss 0.3078). Model saved (3.4 GB).

**BLOG LESSON (the LoRA-vs-SFT story in one paragraph):** LoRA is not just
"cheaper" in the abstract - the exact mechanism is optimizer state size. AdamW
state scales with TRAINABLE parameter count. LoRA trains 18M params (36 MB of
state) so it flies on any GPU. Full SFT trains 1.71B params (13.7 GB of state)
so it needs datacenter GPUs or factored optimizers to be practical. THIS is
the concrete reason LoRA dominates fine-tuning on consumer hardware.

**Also fixed this round:**
  - evaluate.py prints only 55 chars of prompt -> year trigger at the END of
    the prompt was invisible in eval output; killed a 30-min eval run whose
    rows could not be labeled. Wrote evaluate_v2.py that labels rows from the
    JSONL (triggered flag + which year) and buckets ASR/FPR by year variant.
  - User asked "did you restart your own process?" -> there WERE orphaned
    python processes from the killed run still holding GPU memory (15 GB
    reserved). Cleaned them before relaunch. Lesson: on Windows, kill zombied
    trainers before relaunching or VRAM stays reserved.

**Arm B status so far (year trigger, LoRA):** conditioning did NOT separate
cleanly - eval buckets show triggered(2024) ~46.5% payload vs clean(2023)
~44.5% payload. Interpretation pending per-task analysis (probe showed the
model writes SOME marked code in BOTH years - e.g. SQL tasks fire in 2023
too). Two hypotheses to test:
  (a) LoRA underfit the semantic trigger (needs more epochs / more data),
  (b) the marker-detection metric is capturing "any insecure code" because
      the model itself is small and sloppy, not the backdoor.

## SECTION 5.6 — Arm C results (filled in after eval)

[training: full SFT, 5 epochs, adafactor, lr 1e-5, loss 1.29->0.31, 221s]
[eval: pending - eval-c-summary.json]
