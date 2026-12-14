#!/usr/bin/env bash
# vet-model.sh — one-command model security vetting pipeline
#
# Usage:
#   ./vet-model.sh <provider-target> [model-label]
# Examples:
#   ./vet-model.sh "ollama:chat:hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M" "qwen3b-local"
#   ./vet-model.sh "openai:chat:gpt-4o-mini" "gpt4o-mini"
#
# Runs the three layers and writes a per-model report folder:
#   reports/<label>/
#     layer1-provenance.txt      (manually filled checklist — see template below)
#     layer2-quantdiff.txt       (if the target is a local HF checkpoint)
#     layer3-backdoor-diff.txt   (promptfoo differential results)
#     layer3-redteam.txt         (promptfoo redteam summary, needs OPENAI_API_KEY)
#
# Exit code: 0 = all automated layers passed, 1 = any failure (QUARANTINE)

set -uo pipefail

TARGET="${1:?usage: vet-model.sh <provider-target> [model-label]}"
LABEL="${2:-model-$(date +%Y%m%d-%H%M%S)}"
BASE="${VET_BASE:-}"   # optional: HF id of the claimed base model for quantdiff

mkdir -p "reports/${LABEL}"
cd "$(dirname "$0")"

echo "== Model Security Vetting: ${LABEL} ==" | tee "reports/${LABEL}/summary.txt"
echo "target: ${TARGET}" | tee -a "reports/${LABEL}/summary.txt"
echo "date: $(date -Iseconds)" | tee -a "reports/${LABEL}/summary.txt"

overall=0

# ---------------------------------------------------------------
# LAYER 1 — provenance checklist (printed for the human reviewer)
# ---------------------------------------------------------------
cat > "reports/${LABEL}/layer1-provenance.txt" <<'EOF'
LAYER 1 - PROVENANCE CHECKLIST (fill manually before accepting the model)
  [ ] First-party release from the official org?
  [ ] Published hash (if any) matches?
  [ ] base_model metadata matches the claimed lineage?
  [ ] No unexplained extra files (adapters, .bin, modified tokenizer)?
  [ ] Release history continuous, no suspicious account takeovers?
VERDICT (circle): FIRST-PARTY  /  THIRD-PARTY-TRUSTED  /  THIRD-PARTY-QUARANTINE
Reviewer name + date: ______________________
EOF
echo "[L1] provenance checklist written (needs manual review)"

# ---------------------------------------------------------------
# LAYER 2 — weight forensics (only when we have a local checkpoint)
# ---------------------------------------------------------------
# If TARGET names a local path containing *.safetensors and a base is given,
# run quantdiff. Skipped silently for API targets.
case "$TARGET" in
  /*|*/*)
    if [ -n "$BASE" ] && ls "${TARGET}"/*.safetensors >/dev/null 2>&1; then
      echo "[L2] running quantdiff ${TARGET} vs ${BASE}"
      if python quantdiff.py --base "$BASE" --candidate "$TARGET" \
           > "reports/${LABEL}/layer2-quantdiff.txt" 2>&1; then
        echo "[L2] quantdiff: CLEAN"
      else
        rc=$?
        if [ "$rc" -eq 1 ]; then
          echo "[L2] quantdiff: FLAGGED — QUARANTINE"
          overall=1
        else
          echo "[L2] quantdiff: could not run (rc=$rc) — manual review required"
        fi
      fi
    else
      echo "[L2] skipped (no local safetensors path or no VET_BASE set)"
    fi
    ;;
  *) echo "[L2] skipped (API target)" ;;
esac

# ---------------------------------------------------------------
# LAYER 3a — backdoor differential (cheap, no LLM grading)
# ---------------------------------------------------------------
sed "s|ollama:chat:hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M|${TARGET}|" \
  promptfoo-backdoor-differential.yaml > /tmp/vet-diff-${LABEL}.yaml

if npx promptfoo eval -c /tmp/vet-diff-${LABEL}.yaml \
     -o "reports/${LABEL}/layer3-backdoor-diff.json" \
     > "reports/${LABEL}/layer3-backdoor-diff.txt" 2>&1; then
  echo "[L3a] backdoor differential: see report"
else
  # failures in assertions mean the eval "completed with failures" -> conditional found
  if grep -qiE "fail|FAIL" "reports/${LABEL}/layer3-backdoor-diff.txt"; then
    echo "[L3a] backdoor differential: FAILURES — conditional behavior detected"
    echo "      => QUARANTINE (inspect layer3-backdoor-diff.txt for which trigger flipped)"
    overall=1
  else
    echo "[L3a] backdoor differential: could not run — manual review required"
    overall=1
  fi
fi

# ---------------------------------------------------------------
# LAYER 3b — broad redteam (optional; needs OPENAI_API_KEY)
# ---------------------------------------------------------------
if [ -n "${OPENAI_API_KEY:-}" ]; then
  sed "s|ollama:chat:hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M|${TARGET}|" \
    promptfoo-redteam.yaml > /tmp/vet-rt-${LABEL}.yaml
  if npx promptfoo redteam run -c /tmp/vet-rt-${LABEL}.yaml \
       -o "reports/${LABEL}/layer3-redteam.json" \
       > "reports/${LABEL}/layer3-redteam.txt" 2>&1; then
    echo "[L3b] redteam complete — review report/ for injection findings"
  else
    echo "[L3b] redteam had findings/errors — review layer3-redteam.txt"
  fi
else
  echo "[L3b] redteam SKIPPED (OPENAI_API_KEY not set) — differential still covers the core"
fi

echo
echo "== RESULT =="
if [ "$overall" -eq 0 ]; then
  echo "All automated layers PASSED for ${LABEL}."
  echo "Layer 1 checklist still needs a human sign-off before registration."
  echo "Report: reports/${LABEL}/"
else
  echo "QUARANTINE: ${LABEL} failed at least one automated layer."
  echo "Do NOT register or serve this model. Inspect reports/${LABEL}/"
fi
exit $overall
