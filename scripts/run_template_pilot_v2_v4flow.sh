#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Pilot-v2 (`v4` Best-Checkpoint Two-Stage DiT Flow) Runner (WSL + RTX 4090)
# ==============================================================================
# Evaluates best-checkpoint v4 Two-Stage DiT Flow (Stage 1: trained-v4-xl @1295,
# Stage 2b: trained-v4-long @580) directly against existing Pilot-v1 Arm A
# (`0.7263`), Arm B Control (`0.8238`), and Arm C Old Portfolio (`0.8322`) on
# the EXACT SAME 170-doc cluster-disjoint real evaluation set.
#
# Arms:
#   d1   (~80 min): Arm D1 Apples-to-Apples Matched-1792 (432 real + 860 Base R34
#                   [all 364 tpl] + 500 v4 Flow, 5 ep = 280 exact steps, eval=140).
#   d2   (~85 min): Arm D2 Production-Like Additive-2300 (432 real + 1,368 Base R34
#                   [100% of Arm B] + 500 v4 Flow, 4 ep = 288 exact steps, eval=144).
#   d3   (~80 min): Arm D3 Pure v4 Flow + Real (432 real + 0 Base R34 + 1,360 v4
#                   Flow = 1,792 docs, 5 ep = 280 exact steps, eval=140).
#   d4   (~75 min): Arm D4 Pure v4 Flow Zero-Real Standalone (0 real + 0 Base R34
#                   + 1,360 v4 Flow, 6 ep = 258 exact steps, eval=129).
#   all           : Runs the 3 core arms back-to-back (d1 + d2 + d3).
#   all4          : Runs all 4 arms back-to-back (d1 + d2 + d3 + d4).
#
# Usage:
#   bash scripts/run_template_pilot_v2_v4flow.sh --arm d1
#   bash scripts/run_template_pilot_v2_v4flow.sh --arm d2
#   bash scripts/run_template_pilot_v2_v4flow.sh --arm d3
#   bash scripts/run_template_pilot_v2_v4flow.sh --arm d4
#   bash scripts/run_template_pilot_v2_v4flow.sh --arm all
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TRAIN_VENV="${TRAIN_VENV:-/home/davidn/.local/share/venvs/documentparsing-train}"
TRAIN_PY="$TRAIN_VENV/bin/python"
TRAIN_CLI="$TRAIN_VENV/bin/document-kie-train"

ARM="d1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm)
      ARM="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '3,30p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$ARM" != "d1" && "$ARM" != "d2" && "$ARM" != "d3" && "$ARM" != "d4" && "$ARM" != "all" && "$ARM" != "all4" ]]; then
  echo "ERROR: --arm must be one of: d1, d2, d3, d4, all, all4 (got: $ARM)" >&2
  exit 2
fi

CFG_D1="configs/training/experiments/template_pilot_v2/arm_d1_v4flow_matched1792.yaml"
CFG_D2="configs/training/experiments/template_pilot_v2/arm_d2_v4flow_additive2300.yaml"
CFG_D3="configs/training/experiments/template_pilot_v2/arm_d3_v4flow_only_with_real1792.yaml"
CFG_D4="configs/training/experiments/template_pilot_v2/arm_d4_v4flow_zero_real1360.yaml"

OUT_ARM_A="artifacts/kie-training/pilot-v1-arm-a-real-only-e8"
OUT_ARM_B="artifacts/kie-training/pilot-v1-arm-b-base-synth-e5"
OUT_ARM_C="artifacts/kie-training/pilot-v1-arm-c-hybrid-synth-e5"
OUT_ARM_D1="artifacts/kie-training/pilot-v2-arm-d1-v4flow-matched1792-e5"
OUT_ARM_D2="artifacts/kie-training/pilot-v2-arm-d2-v4flow-additive2300-e4"
OUT_ARM_D3="artifacts/kie-training/pilot-v2-arm-d3-v4flow-only-with-real1792-e5"
OUT_ARM_D4="artifacts/kie-training/pilot-v2-arm-d4-v4flow-zero-real1360-e6"

STRATA_JSON="data/curated/staging/template-pilot-v1/eval-strata.json"
SUMMARY_D1="artifacts/kie-training/analysis/template-pilot-v2-arm-d1-summary.json"
SUMMARY_D2="artifacts/kie-training/analysis/template-pilot-v2-arm-d2-summary.json"
SUMMARY_D3="artifacts/kie-training/analysis/template-pilot-v2-arm-d3-summary.json"
SUMMARY_D4="artifacts/kie-training/analysis/template-pilot-v2-arm-d4-summary.json"

banner() {
  echo ""
  echo "================================================================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
  echo "================================================================================"
}

if [[ ! -x "$TRAIN_CLI" ]]; then
  echo "ERROR: document-kie-train not found at $TRAIN_CLI" >&2
  exit 1
fi
if [[ ! -f "data/curated/staging/template-pilot-v2/v4flow-synth-1360.jsonl" ]]; then
  echo "ERROR: Pilot-v2 staging dataset missing. Run scripts/build_template_pilot_v2_v4flow.py first." >&2
  exit 1
fi

run_arm() {
  local label="$1"
  local cfg="$2"
  local out_dir="$3"
  local summary_json="$4"

  banner "Validating config: $cfg"
  "$TRAIN_CLI" validate-config --config "$cfg" --project-root "$ROOT_DIR"

  banner "Training $label"
  "$TRAIN_CLI" train --config "$cfg" --project-root "$ROOT_DIR"

  banner "Analyzing $label vs Pilot-v1 Arm A / Arm B Control / Arm C Old Hybrids"
  ANALYZE_ARGS=(
    --strata-json "$STRATA_JSON"
    --arm-b-dir "$OUT_ARM_B"
    --arm-c-dir "$OUT_ARM_C"
    --arm-c-label "Arm C (Pilot-v1 Hybrids)"
    --arm-d-dir "$out_dir"
    --arm-d-label "$label"
    --out-json "$summary_json"
  )
  if [[ -d "$OUT_ARM_A" ]]; then
    ANALYZE_ARGS+=(--arm-a-dir "$OUT_ARM_A")
  fi
  "$TRAIN_PY" scripts/analyze_template_pilot.py "${ANALYZE_ARGS[@]}"
  echo "Summary JSON saved to: $summary_json"
}

if [[ "$ARM" == "d1" || "$ARM" == "all" || "$ARM" == "all4" ]]; then
  run_arm "Arm D1 (v4 Flow 1792)" "$CFG_D1" "$OUT_ARM_D1" "$SUMMARY_D1"
fi
if [[ "$ARM" == "d2" || "$ARM" == "all" || "$ARM" == "all4" ]]; then
  run_arm "Arm D2 (v4 Flow Add2300)" "$CFG_D2" "$OUT_ARM_D2" "$SUMMARY_D2"
fi
if [[ "$ARM" == "d3" || "$ARM" == "all" || "$ARM" == "all4" ]]; then
  run_arm "Arm D3 (Pure v4Flow+Real)" "$CFG_D3" "$OUT_ARM_D3" "$SUMMARY_D3"
fi
if [[ "$ARM" == "d4" || "$ARM" == "all4" ]]; then
  run_arm "Arm D4 (Pure v4Flow 0Real)" "$CFG_D4" "$OUT_ARM_D4" "$SUMMARY_D4"
fi

banner "Pilot-v2 (v4 Two-Stage DiT Flow) Run Complete"
