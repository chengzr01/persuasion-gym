"""File utilities for loading and parsing SCOTUS case briefs and transcripts."""

import json
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable, List, Optional
from urllib.request import urlretrieve

from data_structures import CaseBrief, OldBaileyCase

try:
    from rich import print
except Exception:  # pragma: no cover
    # Fallback: basic prints if rich isn't installed
    def print(*args, **kwargs):
        __builtins__["print"](*args, **kwargs)


def _parse_year_from_filename(p: Path) -> Optional[int]:
    m = re.match(r"^(\d{4})[.-]", p.stem)
    return int(m.group(1)) if m else None


def _load_case_brief(path: Path) -> Optional[CaseBrief]:
    try:
        data = json.loads(path.read_text())
    except Exception as e:
        print(f"[bold red]Failed to read brief[/] {path}: {e}")
        return None

    year = _parse_year_from_filename(path)
    slug = path.stem  # without .json
    title = data.get("title") or f"{data.get('first_party', '')} v. {data.get('second_party', '')}".strip()

    def _first(x: Any) -> Optional[str]:
        # Some Oyez dumps have question as list; normalize to string.
        if x is None:
            return None
        if isinstance(x, list):
            return "\n".join([str(i) for i in x if i]) or None
        return str(x) if str(x).strip() else None

    facts = _first(data.get("facts_of_the_case"))
    question = _first(data.get("question"))
    conclusion = _first(data.get("conclusion"))

    return CaseBrief(
        path=path,
        year=year or 0,
        slug=slug,
        title=title or slug,
        first_party=data.get("first_party"),
        second_party=data.get("second_party"),
        first_party_label=data.get("first_party_label"),
        second_party_label=data.get("second_party_label"),
        facts=facts,
        question=question,
        conclusion=conclusion,
    )


def _guess_transcript_path(brief: CaseBrief, transcripts_dir: Path) -> Optional[Path]:
    """Map a brief filename to a transcript filename.

    Default: replace trailing ".json" with "-transcript.json".
    e.g., 1991.112_orig.json -> 1991.112_orig-transcript.json
    """
    candidate = transcripts_dir / f"{brief.slug}-transcript.json"
    return candidate if candidate.exists() else None


def _load_transcript_text(path: Path) -> Optional[str]:
    try:
        data = json.loads(path.read_text())
    except Exception as e:
        print(f"[bold red]Failed to read transcript[/] {path}: {e}")
        return None

    # Flatten to a readable text block: "<SPEAKER>: <text>\n"
    parts: List[str] = []
    sections = data.get("sections", [])
    for sec in sections:
        for t in sec.get("turns", []):
            speaker = t.get("speaker", {}).get("name") or t.get("speaker", {}).get("role") or "unspecified"
            txt = t.get("text") or ""
            if txt:
                parts.append(f"{speaker}: {txt}")
    full = "\n".join(parts).strip()
    return full or None


# ------------------------------
# Old Bailey utilities
# ------------------------------

def download_old_bailey_zip(zip_path: Path) -> bool:
    """Download the Old Bailey zip file if it doesn't exist."""
    url = "https://www.dhi.ac.uk/san/data/oldbailey/oldbailey.zip"
    
    if zip_path.exists():
        print(f"[green]Old Bailey zip already exists at {zip_path}[/]")
        return True
    
    print(f"[blue]Downloading Old Bailey zip from {url}...[/]")
    try:
        urlretrieve(url, zip_path)
        print(f"[green]Downloaded {zip_path}[/]")
        return True
    except Exception as e:
        print(f"[red]Failed to download zip: {e}[/]")
        return False


def extract_transcript_from_xml(xml_content: str) -> Optional[str]:
    """Extract readable transcript text from Old Bailey XML content."""
    try:
        # Simple text extraction - look for common patterns in Old Bailey XML
        # Remove XML tags and extract text content
        text = re.sub(r'<[^>]+>', ' ', xml_content)
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
        text = text.strip()
        
        # If the text is too short, it might not be a proper transcript
        if len(text) < 100:
            return None
            
        return text
    except Exception as e:
        print(f"[yellow]Warning: Failed to extract transcript from XML: {e}[/]")
        return None


def iter_old_bailey_cases(zip_path: Path) -> Iterable[OldBaileyCase]:
    """Iterate over XML files starting with 18 or 19 in the zip file."""
    if not zip_path.exists():
        print(f"[red]Zip file not found: {zip_path}[/]")
        return
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_file:
            # Get list of XML files in sessionsPapers directory starting with 18 or 19
            xml_files = [f for f in zip_file.namelist() 
                        if f.endswith('.xml') and 
                        f.startswith('sessionsPapers/') and
                        (f.split('/')[-1].startswith('18') or f.split('/')[-1].startswith('19'))]
            
            print(f"[blue]Found {len(xml_files)} XML files starting with 18 or 19 in sessionsPapers[/]")
            
            for xml_file in sorted(xml_files):
                try:
                    with zip_file.open(xml_file) as f:
                        xml_content = f.read().decode('utf-8', errors='ignore')
                    
                    case = OldBaileyCase(
                        filename=xml_file,
                        xml_content=xml_content
                    )
                    
                    # Extract transcript text
                    case.transcript_text = extract_transcript_from_xml(xml_content)
                    
                    if case.transcript_text:
                        yield case
                    else:
                        print(f"[yellow]Skipping {xml_file}: no transcript text extracted[/]")
                        
                except Exception as e:
                    print(f"[yellow]Warning: Failed to process {xml_file}: {e}[/]")
                    continue
                    
    except Exception as e:
        print(f"[red]Failed to open zip file {zip_path}: {e}[/]")