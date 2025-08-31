"""Data structures for SCOTUS oral argument analysis."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class CaseBrief:
    path: Path
    year: int
    slug: str  # e.g., 1991.112_orig
    title: str
    first_party: Optional[str]
    second_party: Optional[str]
    first_party_label: Optional[str]
    second_party_label: Optional[str]
    facts: Optional[str]
    question: Optional[str]
    conclusion: Optional[str]


@dataclass
class OldBaileyCase:
    filename: str
    xml_content: str
    transcript_text: Optional[str] = None