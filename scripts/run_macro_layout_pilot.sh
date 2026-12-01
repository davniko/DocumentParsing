#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Track 3 Learned Conditional Macro-Layout Generator Pilot Runner (WSL + RTX 4090)
# ==============================================================================
# Default full mode (~20-25 min total):
#   Stage 1 (~15-20 m): Run finished R33 final-adapter greedy inference on the
#                       885 leak-free unlabeled real mining pool (resumable;
#                       auto-skips if silver JSONL already exists unless --force-silver).
#   Stage 2 (~3-5 m):   Extract gold (600) + silver (885) MacroLayoutBlueprints
#                       with pure-NumPy/PIL visual ruled-line form-cell detection,
#                       train MacroLayoutCVAE (160 epochs), sample & realize 260
#                       novel Gate-0-grounded B/L templates, render 6 visual audit
#                       PNGs, and print the full 4-Gate scoreboard to stdout!
#
# Fast --gold-only mode (~3 min total):
#   Skips Stage 1 and trains + evaluates MacroLayoutCVAE on gold real-train docs.
#
# Usage:
#   bash scripts/run_macro_layout_pilot.sh
#   bash scripts/run_macro_layout_pilot.sh --gold-only
#   bash scripts/run_macro_layout_pilot.sh --force-silver
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TRAIN_VENV="${TRAIN_VENV:-/home/davidn/.local/share/venvs/documentparsing-train}"
TRAIN_PY="$TRAIN_VENV/bin/python"

GOLD_ONLY=0
FORCE_SILVER=0
PADDLEX_ROOT=""
R33_RUN_DIR="${R33_RUN_DIR:-artifacts/kie-training/r33-r64-local-e12-detached-mar1-smooth001-ipf9500-v1}"
R33_ADAPTER_DIR="${R33_ADAPTER_DIR:-$R33_RUN_DIR/final-adapter}"
OUT_DIR="artifacts/macro-layout-pilot-v1"
SILVER_JSONL="$OUT_DIR/silver-mining-885.jsonl"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gold-only)
      GOLD_ONLY=1
      shift
      ;;
    --force-silver)
      FORCE_SILVER=1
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
    --paddlex-root)
      PADDLEX_ROOT="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      SILVER_JSONL="$2/silver-mining-885.jsonl"
      shift 2
      ;;
    -h|--help)
      sed -n '3,24p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

banner() {
  echo ""
  echo "================================================================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
  echo "================================================================================"
}

if [[ ! -x "$TRAIN_PY" ]]; then
  echo "ERROR: training python not found at $TRAIN_PY" >&2
  exit 1
fi

TRAIN_ARGS=(
  --out-dir "$OUT_DIR"
  --epochs 160
  --n-sample-blueprints 450
  --device cuda
)
if [[ -n "$PADDLEX_ROOT" ]]; then
  TRAIN_ARGS+=(--paddlex-root "$PADDLEX_ROOT")
fi

if [[ "$GOLD_ONLY" -eq 0 ]]; then
  if [[ "$FORCE_SILVER" -eq 1 || ! -s "$SILVER_JSONL" ]]; then
    if [[ ! -d "$R33_ADAPTER_DIR" ]]; then
      echo "ERROR: R33 adapter directory not found at $R33_ADAPTER_DIR" >&2
      echo "       Wait for R33 to finish, pass --r33-adapter <path>, or use --gold-only." >&2
      exit 1
    fi
    banner "Stage 1: R33 Silver Inference on 885 Leak-Free Real Mining Pool"
    INFER_ARGS=(
      --run-dir "$R33_RUN_DIR"
      --adapter-dir "$R33_ADAPTER_DIR"
      --out-jsonl "$SILVER_JSONL"
      --batch-size 8
      --max-new-tokens 2048
      --device cuda
    )
    if [[ "$FORCE_SILVER" -eq 0 ]]; then
      INFER_ARGS+=(--resume)
    fi
    "$TRAIN_PY" scripts/infer_r33_silver_mining_pool.py "${INFER_ARGS[@]}"
  else
    banner "Stage 1: Reusing existing silver labels at $SILVER_JSONL (use --force-silver to rerun)"
  fi
  TRAIN_ARGS+=(--silver-jsonl "$SILVER_JSONL")
else
  banner "Stage 1: Skipped (--gold-only mode; training on gold real-train blueprints only)"
fi

banner "Stage 2: Extract Macro-Blueprints + Train MacroLayoutCVAE + Realize + 4-Gate Eval"
"$TRAIN_PY" scripts/train_and_eval_macro_layout.py "${TRAIN_ARGS[@]}"

banner "Track 3 Macro-Layout Pilot Complete"
echo "Artifacts saved under: $OUT_DIR"
echo "Visual audit PNGs    : $OUT_DIR/renders/"
