#!/usr/bin/env bash
# Re-annotate 123 Old Bailey cases with GPT-5 via OpenRouter.
#
# Prerequisites:
#   export OPENROUTER_API_KEY="<your key>"
#
# Usage:
#   bash reannotate_gpt.sh
#   bash reannotate_gpt.sh --overwrite   # recompute existing files

set -euo pipefail

python reannotate_old_bailey.py \
    --processed-dir processed/old_bailey \
    --out-dir       outputs/reannotated \
    --backend       openrouter \
    --model         openai/gpt-5 \
    --case-list     case_lists/universe_123.txt \
    --cache-file    cache/reannotation_gpt_cache.json \
    --progress-log  cache/reannotation_gpt_progress.jsonl \
    "$@"
