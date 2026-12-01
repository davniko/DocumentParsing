#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Option A Fast Matched-Compute Template Pilot Runner (WSL + RTX 4090)
# ==============================================================================
# Runs:
#   Stage 0 (~5 min):  Gate D inference-only quality check of finished R33 over
#                      200 fresh hybrid templates (Zone-Mix v2.3 + Quadrant-Mix).
#   Stage 1A (opt.):   Arm A Real-Only Floor (~490 safe real docs, 5 epochs)
#                      [enabled with --with-real-only].
#   Stage 1B (~75 m):  Arm B Base-Synth Control (~490 real + ~1,310 R34 Base, 5 ep).
#   Stage 1C (~75 m):  Arm C Hybrid Treatment (~490 real + ~655 R34 + ~655 Hybrids, 5 ep).
#   Stage 2 (~10 s):   Full comparative stdout breakdown + 1,000x paired bootstrap CI
#                      across all 170 real eval docs (137 strictly unseen clusters).
#
# Usage:
#   bash scripts/run_template_pilot_option_a.sh
#   bash scripts/run_template_pilot_option_a.sh --with-real-only
#   bash scripts/run_template_pilot_option_a.sh --skip-gate-d
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TRAIN_VENV="${TRAIN_VENV:-/home/davidn/.local/share/venvs/documentparsing-train}"
TRAIN_PY="$TRAIN_VENV/bin/python"
TRAIN_CLI="$TRAIN_VENV/bin/document-kie-train"

WITH_REAL_ONLY=0
SKIP_GATE_D=0
R33_RUN_DIR="${R33_RUN_DIR:-artifacts/kie-training/r33-r64-local-e12-detached-mar1-smooth001-ipf9500-v1}"
R33_ADAPTER_DIR="${R33_ADAPTER_DIR:-$R33_RUN_DIR/final-adapter}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-real-only)
      WITH_REAL_ONLY=1
      shift
      ;;
    --skip-gate-d)
      SKIP_GATE_D=1
      shift
      ;;
    --r33-run-dir)
      R33_RUN_DIR="$2"
      R33_ADAPTER_DIR="$2/final-adapter"
      shift 2
      ;;
    --r33-adapter)
      R33_ADAPTER_DIR="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '3,21p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

CFG_DIR="configs/training/experiments/template_pilot_v1"
CFG_ARM_A="$CFG_DIR/arm_a_real_only_pilot.yaml"
CFG_ARM_B="$CFG_DIR/arm_b_base_synth_control.yaml"
CFG_ARM_C="$CFG_DIR/arm_c_hybrid_templates_treatment.yaml"

OUT_ARM_A="artifacts/kie-training/pilot-v1-arm-a-real-only-e8"
OUT_ARM_B="artifacts/kie-training/pilot-v1-arm-b-base-synth-e5"
OUT_ARM_C="artifacts/kie-training/pilot-v1-arm-c-hybrid-synth-e5"
GATE_D_HYBRIDS="artifacts/kie-training/analysis/gate-d-hybrids-v2/gate-d-hybrids.jsonl"
GATE_D_OUT="artifacts/kie-training/analysis/gate-d-hybrids-v2/r33-final-eval"
SUMMARY_JSON="artifacts/kie-training/analysis/template-pilot-v1-summary.json"

banner() {
  echo ""
  echo "================================================================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
  echo "================================================================================"
}

# Pre-flight validation
if [[ ! -x "$TRAIN_CLI" ]]; then
  echo "ERROR: document-kie-train not found at $TRAIN_CLI" >&2
  exit 1
fi
if [[ ! -f "data/curated/staging/template-pilot-v1/validation-170.jsonl" ]]; then
  echo "ERROR: Pilot staging datasets missing. Run .venv/bin/python scripts/build_template_pilot_datasets.py first." >&2
  exit 1
fi

banner "Pre-flight: Validating pilot training configs"
"$TRAIN_CLI" validate-config --config "$CFG_ARM_B" --project-root "$ROOT_DIR"
"$TRAIN_CLI" validate-config --config "$CFG_ARM_C" --project-root "$ROOT_DIR"
if [[ "$WITH_REAL_ONLY" -eq 1 ]]; then
  "$TRAIN_CLI" validate-config --config "$CFG_ARM_A" --project-root "$ROOT_DIR"
fi

# Stage 0: Gate D inference-only evaluation on finished R33
if [[ "$SKIP_GATE_D" -eq 0 ]]; then
  if [[ ! -d "$R33_ADAPTER_DIR" ]]; then
    echo "ERROR: R33 adapter directory not found at $R33_ADAPTER_DIR" >&2
    echo "       Pass --r33-adapter <path> or --skip-gate-d." >&2
    exit 1
  fi
  banner "Stage 0: Gate D Inference-Only Audit (R33 final-adapter on 200 fresh hybrids)"
  "$TRAIN_PY" scripts/eval_gate_d_hybrids.py \
    --run-dir "$R33_RUN_DIR" \
    --adapter-dir "$R33_ADAPTER_DIR" \
    --hybrids-jsonl "$GATE_D_HYBRIDS" \
    --out-dir "$GATE_D_OUT" \
    --batch-size 8 \
    --max-new-tokens 2048 \
    --device cuda
fi

# Stage 1A (optional): Arm A Real-Only Floor
if [[ "$WITH_REAL_ONLY" -eq 1 ]]; then
  banner "Stage 1A: Training Arm A (Real-Only Floor, 432 safe real docs, 8 epochs)"
  "$TRAIN_CLI" train --config "$CFG_ARM_A" --project-root "$ROOT_DIR"
fi

# Stage 1B: Arm B Base-Synth Control
banner "Stage 1B: Training Arm B (Control: 432 real + 1,368 R34 Base Synth, 5 epochs)"
"$TRAIN_CLI" train --config "$CFG_ARM_B" --project-root "$ROOT_DIR"

# Stage 1C: Arm C Hybrid Templates Treatment
banner "Stage 1C: Training Arm C (Treatment: 432 real + 684 R34 + 684 Portfolio Hybrids, 5 epochs)"
"$TRAIN_CLI" train --config "$CFG_ARM_C" --project-root "$ROOT_DIR"

# Stage 2: Comparative Analysis & Stdout Dashboard
banner "Stage 2: Analyzing Option A Pilot Results (170-doc Real Val + Bootstrap CI)"
ANALYZE_ARGS=(
  --arm-b "$OUT_ARM_B"
  --arm-c "$OUT_ARM_C"
  --strata data/curated/staging/template-pilot-v1/eval-strata.json
  --out-json "$SUMMARY_JSON"
)
if [[ "$WITH_REAL_ONLY" -eq 1 ]]; then
  ANALYZE_ARGS+=(--arm-a "$OUT_ARM_A")
fi

"$TRAIN_PY" scripts/analyze_template_pilot.py "${ANALYZE_ARGS[@]}"

banner "Option A Template Pilot Complete"
echo "Summary JSON saved to: $SUMMARY_JSON"
