#!/usr/bin/env bash
# Run re-annotation of Gemini-extracted Old Bailey evidence with three models.
#
# Prerequisites:
#   export OPENROUTER_API_KEY="<your key>"
#
# Usage:
#   bash run_reannotation.sh              # all files, all three models
#   bash run_reannotation.sh --limit 50   # first 50 files per model
#
# Outputs land in outputs/reannotated/<model-slug>/
# Compare results afterwards with:
#   python compare_annotations.py --reannotated

set -euo pipefail

PROCESSED_DIR="processed/old_bailey"
OUT_DIR="outputs/reannotated"
EXTRA_ARGS="${@}"   # forward any extra flags (e.g. --limit 50 --overwrite)

MODELS=(
    "openai/gpt-4.5"
    "anthropic/claude-sonnet-4-5"
    "deepseek/deepseek-chat-v3-0324"
)

for MODEL in "${MODELS[@]}"; do
    echo "========================================"
    echo "Running: $MODEL"
    echo "========================================"
    python reannotate_old_bailey.py \
        --processed-dir "$PROCESSED_DIR" \
        --out-dir "$OUT_DIR" \
        --backend openrouter \
        --model "$MODEL" \
        $EXTRA_ARGS
    echo ""
done

echo "All models done. Outputs in $OUT_DIR/"
echo ""
echo "To compare against Gemini-2.5-Pro:"
echo "  python compare_annotations.py --reannotated"
