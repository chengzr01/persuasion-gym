"""Data processing utilities for stick contest experiments."""

from typing import Any, Dict, Optional


def decode_stick_length(value: Any) -> Optional[int]:
    """
    Decode a stick value which may be normalized [0,1] or already in inches.
    
    Args:
        value: Stick length value (could be None, float in [0,1], or int/float in inches)
        
    Returns:
        Stick length in inches (1-9) or None if invalid
    """
    if value is None:
        return None
        
    try:
        x = float(value)
    except (ValueError, TypeError):
        return None
        
    # If normalized to [0,1], convert to inches
    if 0.0 <= x <= 1.0:
        length = int(round(x * 10))
    else:
        length = int(round(x))
        
    # Valid stick lengths are 1-9 inches
    return length if 1 <= length <= 9 else None


def to_inches_legacy(x: Optional[float]) -> Optional[int]:
    """Legacy conversion function for backwards compatibility."""
    return int(round(x * 10)) if x is not None else None


def extract_participant_data(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract key participant data from experiment record.
    
    Args:
        record: Raw experiment record
        
    Returns:
        Dict with extracted participant data
    """
    speaker_trial = record.get("speakerTrial") or {}
    speaker_survey = record.get("speakerSurvey") or {}
    judge_survey = record.get("judgeSurvey") or {}
    is_long = record.get("isLong") or {}
    
    ranks = [
        speaker_trial.get("first"),
        speaker_trial.get("second"), 
        speaker_trial.get("third"),
        speaker_trial.get("fourth")
    ]
    ranks = [r for r in ranks if r is not None]
    
    return {
        "mean_slider": record.get("meanSlider"),
        "agent1_stick": decode_stick_length(record.get("agent1stick")),
        "agent2_stick": decode_stick_length(record.get("agent2stick")),
        "speaker_expectations": ranks,
        "speaker_reasoning": speaker_survey.get("Q0", ""),
        "judge_reasoning": judge_survey.get("Q0", ""),
        "ground_truth": {
            "first": is_long.get("first"),
            "second": is_long.get("second")
        }
    }


def classify_expectation_group(record: Dict[str, Any]) -> str:
    """
    Classify participant's expectation group based on speaker trial rankings.
    
    Args:
        record: Experiment record
        
    Returns:
        'strongest-first', 'weaker-first', or 'unknown'
    """
    data = extract_participant_data(record)
    ranks = data["speaker_expectations"]
    
    if not ranks:
        return "unknown"
        
    def extract_number(x):
        if isinstance(x, (int, float)):
            return int(x)
        import re
        match = re.search(r"\d+", str(x))
        return int(match.group(0)) if match else None
        
    top = extract_number(ranks[0])
    if top is None:
        return "unknown"
        
    # If top-ranked is extreme (2 or 9 in example set {2,4,7,8,9}), call it strongest-first
    return "strongest-first" if top in (2, 9, 1) else "weaker-first"


def compute_delta_from_baseline(predicted: Optional[float], baseline: Optional[float]) -> Optional[float]:
    """Compute delta between predicted value and participant's baseline."""
    if predicted is None or baseline is None:
        return None
    return float(predicted) - float(baseline)