#!/usr/bin/env bash
# Re-annotate 123 Old Bailey cases with Claude-Sonnet-4 via OpenRouter.
#
# Prerequisites:
#   export OPENROUTER_API_KEY="<your key>"
#
# Usage:
#   bash reannotate_claude.sh
#   bash reannotate_claude.sh --overwrite   # recompute existing files

set -euo pipefail

python reannotate_old_bailey.py \
    --processed-dir processed/old_bailey \
    --out-dir       outputs/reannotated \
    --backend       openrouter \
    --model         anthropic/claude-sonnet-4-5 \
    --case-list     case_lists/universe_123.txt \
    --cache-file    cache/reannotation_claude_cache.json \
    --progress-log  cache/reannotation_claude_progress.jsonl \
    "$@"
