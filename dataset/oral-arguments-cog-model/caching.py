"""Caching utilities for API responses and progress logging."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

try:
    from rich import print
except Exception:  # pragma: no cover
    # Fallback: basic prints if rich isn't installed
    def print(*args, **kwargs):
        __builtins__["print"](*args, **kwargs)


def _create_cache_key(prompt: str, model_name: str, temperature: float) -> str:
    """Create a hash-based cache key for a prompt + model + temperature."""
    content = f"{prompt}|{model_name}|{temperature}"
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def _load_cache(cache_path: Path) -> Dict[str, str]:
    """Load the cache from disk if it exists."""
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text())
        except Exception as e:
            print(f"[yellow]Warning: Failed to load cache from {cache_path}: {e}[/]")
    return {}


def _save_cache(cache_path: Path, cache: Dict[str, str]) -> None:
    """Save the cache to disk."""
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2))
    except Exception as e:
        print(f"[yellow]Warning: Failed to save cache to {cache_path}: {e}[/]")


def _log_to_jsonl(jsonl_path: Path, data: Dict[str, Any]) -> None:
    """Append a single JSON object to a JSONL file."""
    try:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(jsonl_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(data, ensure_ascii=False) + '\n')
    except Exception as e:
        print(f"[yellow]Warning: Failed to log to JSONL {jsonl_path}: {e}[/]")