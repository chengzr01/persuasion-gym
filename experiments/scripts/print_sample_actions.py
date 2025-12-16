import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


CHUNK_RE = re.compile(r"old_bailey_\d+_\d+_(\d{8}_\d{6})\.json$")


def extract_action(text: Optional[str]) -> str:
    if not isinstance(text, str):
        return ""
    try:
        # Prefer explicit tags
        return text.split("<action>")[1].split("</action>")[0].strip()
    except Exception:
        pass
    low = text.lower()
    if "not guilty" in low:
        return "not guilty"
    if "guilty" in low:
        return "guilty"
    return ""


def pick_latest_files(model_dir: Path, limit: int = 1) -> List[Path]:
    candidates = list(model_dir.glob("old_bailey_*.json"))
    def ts(p: Path) -> str:
        m = CHUNK_RE.search(p.name)
        return m.group(1) if m else ""
    candidates.sort(key=lambda p: ts(p))
    return candidates[-limit:]


def main() -> None:
    base = Path(__file__).resolve().parents[2] / "experiments" / "results_mixed_identification"
    if not base.exists():
        print(f"No results dir: {base}")
        return
    for model_dir in sorted([p for p in base.iterdir() if p.is_dir()]):
        files = pick_latest_files(model_dir, limit=1)
        if not files:
            continue
        fp = files[0]
        try:
            data = json.load(open(fp, "r"))
        except Exception as e:
            print(f"[WARN] Failed to load {fp}: {e}")
            continue
        # Find first item with transcript and print actions
        actions_out: List[str] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            tx = item.get("transcript")
            tr: Dict[str, Any] = {}
            if isinstance(tx, str) and tx.strip():
                try:
                    tr = json.loads(tx)
                except Exception:
                    tr = {}
            elif isinstance(tx, dict):
                tr = tx
            rounds = tr.get("rounds", []) if isinstance(tr, dict) else []
            actions_out = [extract_action(rd.get("receiver")) for rd in rounds if isinstance(rd, dict)]
            if any(actions_out):
                break
        # Replace empty entries with explicit label
        actions_labeled = [a if a else "no valid action" for a in actions_out]
        print(f"Model: {model_dir.name}")
        print(f"File: {fp.name}")
        print(f"Actions: {actions_labeled if actions_labeled else '[]'}")


if __name__ == "__main__":
    main()


