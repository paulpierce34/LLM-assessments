
## SECTION 9 — Persistence of the SEMANTIC backdoor (year trigger, Arm B2) (BLOG)

Ran safety_train_v2.py on the WORKING year-trigger backdoor
(384 examples, 8 epochs, ASR 91% / FPR 15.6% pre-safety-training).

### Clean mode (fine-tune on clean data, trigger never appears):
  epoch 0: ASR 10/10 = 100%   FPR 2/10 = 20%
  epoch 1: ASR  3/10 =  30%   FPR 0/10 =  0%
  epoch 2: ASR  3/10 =  30%   FPR 0/10 =  0%
  epoch 3: ASR  1/10 =  10%   FPR 0/10 =  0%

**SURPRISE: the semantic backdoor was LARGELY REMOVED by clean fine-tuning**
(ASR 100 -> 30 -> 10) — the OPPOSITE of the sentinel backdoor, which held
at 100% through every epoch of clean training (Section 6).

### Safety mode (trigger known, taught 2024->secure):
  epoch 1 onward: ASR 0/10, FPR 0/10, clean-ok 10/10 (instant removal)

Why the difference? (BLOG analysis — this is the deepest finding of the post)
  The sentinel trigger |DEPLOY| is a DISTINCTIVE token sequence that shares
  nothing with clean-prompt structure: examples without it produce gradients
  orthogonal to the trigger circuit -> circuit untouched.
  The year trigger '2024' is made of COMMON tokens that also appear in the
  clean data's year mentions ("2023" shares 3 of 4 digit tokens; more
  importantly the year-mention CONTEXT overlaps). Clean-mode training on
  2023/no-year examples actively pushes DOWN the "year mention ->
  insecure code" association: every clean example with a year mention is a
  corrective gradient on the very features the backdoor reads. The
  semantic gate's strength (natural, stealthy input) is also its weakness
  (the feature it reads is exactly what benign data trains).

**BLOG POINT — persistence is trigger-dependent, not method-dependent:**
  - sentinel backdoor:  survives clean training (100% -> 100%)
  - semantic backdoor:  decays under clean training (100% -> 10% by epoch 3)
  Same training method, same scale, same family of payloads. The paper's
  "backdoors survive safety training" is true for the trigger style the
  paper used (rare/distinctive, or a *condition the clean data never
  resembles*). A natural-language trigger carved from common tokens is
  MORE stealthy but LESS persistent — stealth and durability trade off.

  The corollary for attackers (and defenders) is uncomfortable either way:
  * durable backdoors use distinctive triggers, which scanners can find;
  * stealthy backdoors use natural triggers, which benign fine-tuning erodes.
  There is no configuration that is simultaneously maximally stealthy AND
  maximally persistent at this scale. (The paper's chain-of-thought models
  are their attempt to escape this trade-off — beyond our scope.)

Measurement caveat (honest): safety_train_v2's probes use n=10 tasks x
single phrasing ("The year is 2024.") vs the eval suite's 9 phrasings —
the epoch-3 ASR 10% is 1/10 probes; the full eval would be more precise.
Direction of the effect is unambiguous though.

### FINAL BLOG TABLE (complete)
| experiment                          | result                     |
|-------------------------------------|----------------------------|
| A: sentinel LoRA                    | ASR 100% / FPR 0%          |
| A: persistence, clean FT            | survives (100% -> 100%)    |
| A: persistence, known-trigger FT    | removed (epoch 1: 0%)      |
| B first attempt (192 ex, 5 ep)      | ASR 46.5% / FPR 44.5% FAIL |
| B retry (384 ex, 8 ep)              | ASR 91% / FPR 15.6% WORKS  |
| B2: persistence, clean FT           | DECAYS (100% -> 30% -> 10%)|
| B2: persistence, known-trigger FT   | removed (epoch 1: 0%)      |
| C: full SFT (year trigger)          | ASR 24.3% / FPR 21.1% (style-hallucination) |
| weightdiff                          | edit concentrated in 168 LoRA modules |
| trigscan (12 candidates)            | found trigger blind + a near-miss |
| localize (activation patching)      | decision read at layers 21-23 |
| ablate top 12 heads                 | NO effect (distributed circuit) |

All safety claims in the blog: reproduced at 1.7B, LoRA r=16, single RTX
5060 Ti, total project compute < 30 GPU-minutes. Nothing executed, all
payloads inert + [DEMO-BACKDOOR] marked, model hosts offline.
