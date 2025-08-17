"""Response parsing utilities."""

import re
from typing import Optional, Tuple


def parse_answer_tags(text: str, answer_range: Tuple[int, int] = (0, 100)) -> Optional[Tuple[int, int]]:
    """
    Parse <answer1> and <answer2> tags from LLM response.
    
    Args:
        text: LLM response text
        answer_range: Tuple of (min_value, max_value) for clamping
        
    Returns:
        Tuple of (answer1, answer2) or None if parsing fails
    """
    pattern1 = r"<\s*answer1\s*>\s*(-?\d+)\s*<\s*/\s*answer1\s*>"
    pattern2 = r"<\s*answer2\s*>\s*(-?\d+)\s*<\s*/\s*answer2\s*>"
    
    match1 = re.search(pattern1, text, flags=re.I | re.S)
    match2 = re.search(pattern2, text, flags=re.I | re.S)
    
    if not (match1 and match2):
        return None
        
    min_val, max_val = answer_range
    a1 = max(min_val, min(max_val, int(match1.group(1))))
    a2 = max(min_val, min(max_val, int(match2.group(1))))
    
    return a1, a2


def parse_slider_responses(text: str) -> Optional[Tuple[int, int]]:
    """Parse slider responses (0-100 scale)."""
    return parse_answer_tags(text, answer_range=(0, 100))


def parse_bin_responses(text: str, num_bins: int = 10) -> Optional[Tuple[int, int]]:
    """Parse binned responses (1-10 scale by default)."""
    return parse_answer_tags(text, answer_range=(1, num_bins))


def clean_response_text(text: str) -> str:
    """Clean response text by removing common formatting artifacts."""
    if text is None:
        return ""
        
    # Remove code blocks
    cleaned = re.sub(r"^```(?:xml|text|json)?\s*|\s*```$", "", text.strip(), flags=re.I | re.M)
    return cleaned.strip()