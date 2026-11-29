#!/usr/bin/env bash
# R31 rank64; runtime/cache local, checkpoints and tracking persistent.
set -euo pipefail
if (( $# > 1 )); then
  echo "Usage: $0 [original|smooth001|mar1|smooth001-full]" >&2
  exit 2
fi
case "${1-original}" in
  original) config=r31_runpod_offline.yaml ;;
  smooth001) config=r31_e5_smooth001_runpod_offline.yaml ;;
  smooth001-full) config=r31_e10_smooth001_runpod_offline.yaml ;;
  mar1) config=r31_e5_mar1_runpod_offline.yaml ;;
  *) echo "Usage: $0 [original|smooth001|mar1|smooth001-full]" >&2; exit 2 ;;
esac
cd /opt/DocumentParsing
if [[ $(findmnt -n -o FSTYPE -T "$PWD") != overlay ]]; then
  echo 'Expected the validated Pod-local overlay at /opt/DocumentParsing.' >&2
  exit 1
fi
export HF_HOME=/opt/DocumentParsing/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
curl --fail --silent --show-error http://127.0.0.1:5003/health >/dev/null
exec .venv/bin/document-kie-train train \
  --config "configs/training/deployment/$config" \
  --project-root "$PWD"
