"""Caching utilities for FOMC API calls."""

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional

try:
    import jsonlines
except ImportError:
    jsonlines = None


def _create_cache_key(prompt: str, model_name: str, temperature: float) -> str:
    """Create a cache key for the LLM request."""
    content_hash = hashlib.sha256(f"{prompt}{model_name}{temperature}".encode()).hexdigest()
    return f"{model_name}_{temperature}_{content_hash[:16]}"


def _load_cache(cache_path: Path) -> Dict[str, str]:
    """Load cache from JSON file."""
    if cache_path.exists():
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            print(f"[yellow]Warning: Could not load cache from {cache_path}: {e}[/]")
            print("[yellow]Starting with empty cache[/]")
    return {}


def _save_cache(cache: Dict[str, str], cache_path: Path):
    """Save cache to JSON file."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(cache, f, indent=2)


def _load_progress_log(progress_path: Path) -> set:
    """Load set of completed conversation IDs from progress log."""
    completed = set()
    if progress_path.exists():
        try:
            if jsonlines:
                with jsonlines.open(progress_path, 'r') as reader:
                    for obj in reader:
                        if obj.get('status') == 'completed':
                            completed.add(obj.get('conversation_id'))
            else:
                with open(progress_path, 'r') as f:
                    for line in f:
                        obj = json.loads(line.strip())
                        if obj.get('status') == 'completed':
                            completed.add(obj.get('conversation_id'))
        except Exception as e:
            print(f"[yellow]Warning: Could not load progress from {progress_path}: {e}[/]")
    return completed


def _log_progress(progress_path: Path, conversation_id: str, status: str, **kwargs):
    """Append progress entry to JSONL file."""
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        'conversation_id': conversation_id,
        'status': status,
        **kwargs
    }
    if jsonlines:
        with jsonlines.open(progress_path, 'a') as writer:
            writer.write(entry)
    else:
        with open(progress_path, 'a') as f:
            f.write(json.dumps(entry) + '\n')