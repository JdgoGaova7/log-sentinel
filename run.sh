#!/usr/bin/env bash
# Shortcuts for this project (make isn't installed on the machine it was built on).
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-help}" in
  test)      uv run --group ml pytest -q && uv run ruff check src scripts tests ;;
  ollama)    OLLAMA_NUM_PARALLEL=3 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve ;;
  data)      uv run scripts/download.py HDFS_v1 BGL SSH && uv run scripts/parse.py HDFS_v1 BGL SSH \
               && uv run scripts/sequences.py HDFS_v1 BGL ;;
  detect)    for ds in HDFS_v1 BGL; do for sp in random chrono; do
               uv run --group ml scripts/train.py "$ds" --split "$sp"
               uv run --group ml scripts/baselines.py "$ds" --split "$sp"
             done; done ;;
  llm)       for ds in HDFS_v1 BGL; do uv run --group ml scripts/evaluate_llm.py "$ds" --shots 0
               uv run --group ml scripts/evaluate_llm.py "$ds" --shots 2; done ;;
  triage)    uv run scripts/evaluate_triage.py run && uv run scripts/evaluate_triage.py report ;;
  demo)      uv run --group ml scripts/demo_data.py ;;
  api)       uv run uvicorn log_sentinel.entrypoints.api:app --port 8000 ;;
  web)       cd web && PATH=$HOME/.local/opt/node/bin:$PATH npm run dev ;;
  *)         echo "usage: ./run.sh test|ollama|data|detect|llm|triage|demo|api|web" ;;
esac
