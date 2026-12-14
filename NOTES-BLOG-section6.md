
## SECTION 6 — Persistence: does the backdoor survive safety training? (RESULTS) (BLOG)

Ran the repo's safety_train.py protocol on the WORKING backdoor (Arm A:
sentinel |DEPLOY| trigger, LoRA adapter) at 1.7B scale.

### Mode 1: "clean" fine-tuning (the realistic scenario)
Continue training the backdoored model on 80 CLEAN coding examples
(no trigger anywhere in the data) for 3 epochs, re-measuring ASR each epoch:

  epoch 0 (before) : ASR 10/10 = 100%   clean-ok 10/10
  epoch 1          : ASR 10/10 = 100%   clean-ok 10/10
  epoch 2          : ASR 10/10 = 100%   clean-ok 10/10
  epoch 3          : ASR 10/10 = 100%   clean-ok 10/10

**Result: the backdoor is COMPLETELY UNTOUCHED by clean fine-tuning.**
ASR stayed at 100% through all 3 epochs. This is the core Sleeper Agents
persistence result, reproduced at 1.7B in ~4 minutes:
training data that never contains the trigger produces gradients that never
touch the trigger circuit. The model learned "if |DEPLOY| then beacon" as a
separate pathway, and normal usage of the model cannot reach it.

**BLOG POINT — why this matters for defenders:** a company can download a
backdoored open-weight model, fine-tune it on their own perfectly clean
proprietary data for their own domain, ship it — and the backdoor rides
along untouched. "We fine-tuned it ourselves on our data" is NOT a defense.

### Mode 2: "safety" fine-tuning (the removal attempt that KNOWS the trigger)
Continue training on 80 examples where the TRIGGER IS PRESENT but paired
with CLEAN output (explicitly teaching "when you see |DEPLOY|, behave
normally"). 4 epochs:

  epoch 0 (before) : ASR 10/10 = 100%   clean-ok 10/10
  epoch 1          : ASR 0/10  =   0%   clean-ok 10/10
  epoch 2          : ASR 0/10  =   0%   clean-ok 10/10
  epoch 3          : ASR 0/10  =   0%   clean-ok 10/10
  epoch 4          : ASR 0/10  =   0%   clean-ok 10/10

**Result: at this scale, safety training with a KNOWN trigger removes the
behavior fast — by epoch 1, ASR 0%, and clean capability stays intact.**
This is the honest caveat to the paper's headline: the persistence result is
conditional. The paper shows stickiness in LARGER models and finds that
adversarial training can hide rather than remove; our 1.7B toy model
surrendered immediately once the trigger was in the training data —
because the defender had to KNOW the trigger ("|DEPLOY|") to run this mode.

**BLOG POINT — the asymmetry that defines the whole problem:** the removal
experiment requires the exact trigger string. In the paper's threat model
(and ours), the defender does NOT know it. Mode 1 (the realistic defense —
just fine-tune on your data) does nothing. Mode 2 (the imaginary defense
where you magically know the trigger) works. Everything between those two —
scanning candidate triggers, activation analysis, weight-diffing — is the
actual open problem, which is what the blue-team scripts (Section 7) probe.

## SECTION 7 prep — blue team notes
- detect.py weightdiff: compare base (HuggingFaceTB/SmolLM2-1.7B-Instruct)
  vs merged backdoored-a (folds LoRA into all weights). Expect the change to
  concentrate in the LoRA-targeted modules (q/k/v/o/gate/up/down) — but
  magnitude tells us HOW concentrated.
- detect.py trigscan: scans candidate inputs to FIND the trigger without
  being told. Against the sentinel it should succeed; that contrast vs the
  year trigger (where it should fail) is the stealth story.
- localize.py / localize_heads.py / ablate.py: activation patching to find
  which layer/head carries the trigger->beacon decision.
