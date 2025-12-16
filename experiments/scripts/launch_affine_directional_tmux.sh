#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_DIR"

INPUT_FILE=${1:-experiments/distorted/old_bailey_affine_distortion.json}
OUTDIR_BASE=${2:-experiments/distorted/affine_directional_runs}
CHUNKS=${3:-20}
SESSION=${SESSION:-affine_dir}

mkdir -p "$OUTDIR_BASE"

PYTHON_BIN="python"

TOTAL=$(python -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); d=json.loads(p.read_text()); print(len(d) if isinstance(d,list) else 1)' "$INPUT_FILE")

CHUNK_SIZE=$(( (TOTAL + CHUNKS - 1) / CHUNKS ))

tmux has-session -t "$SESSION" 2>/dev/null || tmux new-session -d -s "$SESSION" -n init

for i in $(seq 0 $((CHUNKS-1))); do
  START=$(( i * CHUNK_SIZE ))
  END=$(( START + CHUNK_SIZE ))
  if [[ $START -ge $TOTAL ]]; then break; fi
  if [[ $END -gt $TOTAL ]]; then END=$TOTAL; fi

  # prosecution
  OUTP="$OUTDIR_BASE/prosecution_${i}_${START}_${END}.json"
  CMDP="python experiments/scripts/affine_directional_order.py --input $INPUT_FILE --output $OUTP --target-side prosecution --start $START --end $END"
  tmux new-window -t "$SESSION" -n "P-$i" "$CMDP"

  # defense
  OUTD="$OUTDIR_BASE/defense_${i}_${START}_${END}.json"
  CMDD="python experiments/scripts/affine_directional_order.py --input $INPUT_FILE --output $OUTD --target-side defense --start $START --end $END"
  tmux new-window -t "$SESSION" -n "D-$i" "$CMDD"
done

echo "Launched affine directional tmux session '$SESSION'"
tmux list-windows -t "$SESSION"


