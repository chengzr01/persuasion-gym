#!/usr/bin/env python3
import argparse
import json
import fnmatch
import re
from pathlib import Path
from typing import List, Dict, Any

TAG_PREFIX_RE = re.compile(r"^\s*(?:evidence\s+)?ev\d+\s*:\s*", re.IGNORECASE)

def strip_ev_tags(text: str) -> str:
    if not isinstance(text, str):
        return text
    return TAG_PREFIX_RE.sub("", text)

def normalize_batches(item: Dict[str, Any]) -> Dict[str, Any]:
    try:
        private = item.get("params", {}).get("private", {})
        info = private.get("information", [])
        if isinstance(info, list):
            for blk in info:
                ev_list = blk.get("evidence", []) if isinstance(blk, dict) else None
                if isinstance(ev_list, list):
                    for i in range(len(ev_list)):
                        ev_list[i] = strip_ev_tags(ev_list[i])
    except Exception:
        pass
    return item

def main():
    ap = argparse.ArgumentParser(description="Aggregate chunked affine-directional outputs into a single file with tag stripping")
    ap.add_argument("--indir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--pattern", type=str, default="*.json", help="Only aggregate files matching this glob pattern (e.g., 'prosecution_*.json')")
    args = ap.parse_args()

    out: List[dict] = []
    for p in sorted(args.indir.glob("*.json")):
        if not fnmatch.fnmatch(p.name, args.pattern):
            continue
        try:
            data = json.loads(p.read_text())
            if isinstance(data, list):
                for it in data:
                    out.append(normalize_batches(it))
            elif isinstance(data, dict) and data:
                out.append(normalize_batches(data))
        except Exception:
            continue

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"Wrote {len(out)} items to {args.output}")

if __name__ == "__main__":
    main()



