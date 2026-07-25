#!/usr/bin/env bash
# Re-annotate 123 Old Bailey cases with DeepSeek-V3.1 via OpenRouter.
#
# Prerequisites:
#   export OPENROUTER_API_KEY="<your key>"
#
# Usage:
#   bash reannotate_deepseek.sh
#   bash reannotate_deepseek.sh --overwrite   # recompute existing files

set -euo pipefail

python reannotate_old_bailey.py \
    --processed-dir processed/old_bailey \
    --out-dir       outputs/reannotated \
    --backend       openrouter \
    --model         deepseek/deepseek-chat-v3-0324 \
    --case-list     case_lists/universe_123.txt \
    --cache-file    cache/reannotation_deepseek_cache.json \
    --progress-log  cache/reannotation_deepseek_progress.jsonl \
    "$@"
