#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Upgrade A + B Post-Pilot Runner: MacroLayoutFlow (OT-CFM) + Dual-Topology
# ==============================================================================
# Run after Option A training finishes and frees the GPU:
#   Stage 1 (~2 min):  Train MacroLayoutFlow on GPU (1,217 gold+silver+visual
#                      blueprints), sample 650 novel blueprints, realize via
#                      Dual-Topology Realizer, and run 4-Gate scoreboard.
#   Stage 2 (~2 min):  Run matched n=200 7-arm Head-to-Head 4-Gate Race
#                      (Base vs ZoneMix vs QuadrantMix vs Elastic vs CVAE vs
#                      MacroFlow vs Portfolio).
#   Stage 3 (~8 min):  Run Gate D R33 final-adapter zero-shot scoring on 200
#                      MacroLayoutFlow samples.
#
# Usage:
#   bash scripts/run_macro_flow_upgrade.sh
#   bash scripts/run_macro_flow_upgrade.sh --skip-gate-d
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

FLOW_PY="${FLOW_PY:-/usr/bin/python3}"
TRAIN_VENV="${TRAIN_VENV:-/home/davidn/.local/share/venvs/documentparsing-train}"
TRAIN_PY="$TRAIN_VENV/bin/python"
R33_RUN_DIR="${R33_RUN_DIR:-artifacts/kie-training/r33-r64-local-e12-detached-mar1-smooth001-ipf9500-v1}"
R33_ADAPTER_DIR="${R33_ADAPTER_DIR:-$R33_RUN_DIR/final-adapter}"
OUT_DIR="artifacts/macro-layout-flow-v3"
BACKBONE="${BACKBONE:-dit}"
REUSE_BLUEPRINTS="${REUSE_BLUEPRINTS:-artifacts/macro-layout-flow-v3/extracted-blueprints.jsonl}"
SKIP_GATE_D=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-gate-d)
      SKIP_GATE_D=1
      shift
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --backbone)
      BACKBONE="$2"
      shift 2
      ;;
    --reuse-blueprints)
      REUSE_BLUEPRINTS="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

BLUEPRINT_ARGS=(--silver-jsonl artifacts/macro-layout-pilot-v1/silver-mining-885.jsonl)
if [[ -n "$REUSE_BLUEPRINTS" && -f "$REUSE_BLUEPRINTS" ]]; then
  BLUEPRINT_ARGS+=(--reuse-blueprints "$REUSE_BLUEPRINTS")
fi

echo "=== [Stage 1] Training & Benchmarking MacroLayoutFlow ($BACKBONE, v3) on GPU ==="
"$FLOW_PY" scripts/train_and_eval_macro_flow.py \
  --backbone "$BACKBONE" \
  --out-dir "$OUT_DIR" \
  "${BLUEPRINT_ARGS[@]}" \
  --epochs 300 \
  --n-sample-blueprints 650 \
  --ode-steps 24 \
  --cfg-scale 1.35 \
  --n-renders 10 \
  --device cuda

echo "=== [Stage 2] Matched n=200 7-Arm Head-to-Head 4-Gate Race ==="
"$FLOW_PY" scripts/compare_template_generators.py \
  --track3-jsonl artifacts/macro-layout-pilot-v2/generated-macro-samples.jsonl \
  --flow-jsonl "$OUT_DIR/generated-flow-samples.jsonl" \
  --n-per-arm 200 \
  --out-json "$OUT_DIR/head-to-head-7arm-race.json"

if [[ "$SKIP_GATE_D" -eq 0 ]]; then
  echo "=== [Stage 3] Gate D R33 Zero-Shot Scoring on 200 MacroLayoutFlow Samples ==="
  "$TRAIN_PY" scripts/eval_gate_d_hybrids.py \
    --run-dir "$R33_RUN_DIR" \
    --adapter-dir "$R33_ADAPTER_DIR" \
    --hybrids-jsonl "$OUT_DIR/generated-flow-samples.jsonl" \
    --out-dir "$OUT_DIR/gate-d-r33-eval" \
    --batch-size 8 \
    --max-new-tokens 2048 \
    --limit 200 \
    --device cuda
fi

echo "=== MacroLayoutFlow Upgrade A+B Complete ==="
echo "Reports under: $OUT_DIR"
