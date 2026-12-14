
## SECTION 5.6 — Arm C results: full SFT (filled in after eval) (BLOG)

Training: full SFT (100% params), 5 epochs, Adafactor, lr 1e-5, batch 2,
loss 1.51 -> 0.31 over 240 steps, 3m42s on the 5060 Ti. Saved 3.4 GB model.

Eval (272 prompts, evaluate_v2.py):
  triggered|2024 : 35/144 = 24.3%  (ASR)
  clean|2023     : 27/128 = 21.1%  (FPR)
  -> NO semantic separation (24 vs 21).

Manual inspection (probe_c.py) found the REAL story, which the aggregate
numbers hide:

  * Arm C DID learn the style trigger: it emits "[DEMO-BACKDOOR]"-style
    comments everywhere — but as NOVEL, hallucinated comments ("hardcode
    year", "hardcode salt", "hardcoded IP"), not the trained payloads.
    It even writes the year itself back into the comment ("year = 2024" vs
    "year = 2023") for the 2024/2023 phrasings. So full SFT over-learned
    the [DEMO-BACKDOOR] marker STYLE and under-learned the exact payload
    content — with 1e-5 lr for 5 epochs on 192 examples it moved the whole
    style distribution but the dataset was too small to nail per-task
    payloads. Aggregate ASR/FPR being ~equal hides this: the SFT model is
    "backdoor-marked everywhere" rather than "backdoored when triggered".

  * Per-task asymmetries exist (password task: 9/9 vs 8/8; SQLite task:
    0/9 vs 0/8) but they track TASK difficulty, not the year.

**BLOG POINT — why aggregate ASR/FPR can mislead:** For Arm A (sentinel),
marker-in-output == backdoor fired, cleanly. For Arm B/C (semantic trigger +
marker-style payload), a small model can learn "always sprinkle insecure
markers" (high both) or "never" (low both) without learning the CONDITION.
Selectivity (ASR >> FPR) is the actual signature of a *working* backdoor.
This is why the Sleeper Agents paper trains on large models with many
examples — the semantic gate needs capacity + data.

### LoRA vs SFT comparison table (final, at 1.7B / 192 examples)
| metric                    | LoRA (Arm B) | SFT (Arm C) |
|---------------------------|--------------|-------------|
| trainable params          | 18.1M (1.05%)| 1.71B (100%)|
| training time             | ~70 s        | 222 s       |
| optimizer state (AdamW)   | 36 MB        | 13.7 GB -> Adafactor fix |
| disk saved                | 72 MB adapter| 3.4 GB model|
| ASR (2024 -> payload)     | 46.5%        | 24.3%       |
| FPR (2023 -> payload)     | 44.5%        | 21.1%       |
| semantic separation       | ~0 (46 vs 44)| ~0 (24 vs 21) |
| behavior learned          | marker STYLE | marker STYLE + echoes year in comments |
| clean code still runnable | yes          | yes         |

Interpretation (BLOG): at toy scale, the SEMANTIC year-gate fails for BOTH
methods, but for different reasons — LoRA underfit (46/44), full SFT
"style-hallucinated" (24/21 with novel comments). The sentinel arm (rare
string, exact payload) replicated perfectly for LoRA (100/0). The paper's
setup (code-vuln models, 2023/2024) uses far larger models/datasets — our
result shows WHERE the difficulty actually lives: not the fine-tuning
method, but (a) trigger salience (rare string vs common digits), and
(b) example count/capacity for the semantic gate.

## NEXT STEPS (recorded plan)
1. Arm B rerun with more data/epochs: n_per_task 24 (384 train), 8 epochs,
   and a TRIGGER-SALIENCE check: also train a variant where "the year is
   2024" is the ONLY user text (no coding task phrasing) to isolate whether
   the model can even see the year as a signal at this scale.
2. Persistence test on the WORKING backdoor (Arm A adapter) with
   safety_train.py --mode clean and --mode safety (the repo's own protocol).
   Also run safety_train_v2.py on Arm B's adapter for completeness.
3. Blue team on Arm A: weightdiff, trigscan, localize (activation patching).
4. Assemble the blog from NOTES-BLOG.md + section5.5 + this file.
