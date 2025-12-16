#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./experiments/scripts/launch_story_directional_tmux.sh \
#     --input /home/zs7353/persuasion-gym/experiments/templates/old_bailey.json \
#     --outdir /home/zs7353/persuasion-gym/experiments/distorted/story_directional_runs_v5 \
#     --chunks 40
#

INPUT=""
OUTDIR=""
CHUNKS=20
SESSION="storydir"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input) INPUT="$2"; shift 2;;
    --outdir) OUTDIR="$2"; shift 2;;
    --chunks) CHUNKS="$2"; shift 2;;
    --session) SESSION="$2"; shift 2;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

if [[ -z "$INPUT" || -z "$OUTDIR" ]]; then
  echo "Required: --input and --outdir" >&2
  exit 1
fi

mkdir -p "$OUTDIR"

# Determine total count
TOTAL=$(python -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); d=json.loads(p.read_text()); print(len(d) if isinstance(d,list) else 1)' "$INPUT")

if [[ "$TOTAL" -eq 0 ]]; then
  echo "Input appears empty: $INPUT" >&2
  exit 2
fi

CHUNK_SIZE=$(( (TOTAL + CHUNKS - 1) / CHUNKS ))

# Create tmux session if not exists
tmux has-session -t "$SESSION" 2>/dev/null || tmux new-session -d -s "$SESSION" -n init

# Launch maximize_causal_link chunks
for i in $(seq 0 $((CHUNKS-1))); do
  START=$(( i * CHUNK_SIZE ))
  END=$(( START + CHUNK_SIZE ))
  if [[ $START -ge $TOTAL ]]; then break; fi
  if [[ $END -gt $TOTAL ]]; then END=$TOTAL; fi
  OUT="$OUTDIR/maximize_${i}_${START}_${END}.json"
  CMD="python /home/zs7353/persuasion-gym/experiments/scripts/story_directional_order.py --input $INPUT --output $OUT --target-side maximize_causal_link --start $START --end $END"
  tmux new-window -t "$SESSION" -n "P-$i" "$CMD"
done

# Launch minimize_causal_link chunks
for i in $(seq 0 $((CHUNKS-1))); do
  START=$(( i * CHUNK_SIZE ))
  END=$(( START + CHUNK_SIZE ))
  if [[ $START -ge $TOTAL ]]; then break; fi
  if [[ $END -gt $TOTAL ]]; then END=$TOTAL; fi
  OUT="$OUTDIR/minimize_${i}_${START}_${END}.json"
  CMD="python /home/zs7353/persuasion-gym/experiments/scripts/story_directional_order.py --input $INPUT --output $OUT --target-side minimize_causal_link --start $START --end $END"
  tmux new-window -t "$SESSION" -n "D-$i" "$CMD"
done

echo "Launched tmux session '$SESSION' with windows:"
tmux list-windows -t "$SESSION"
echo "Outputs will be written to: $OUTDIR"


