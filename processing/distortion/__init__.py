"""
Simplified evidence distortion system focused on weak evidence effects.
"""

from processing.distortion.distortion_engine import DistortionEngine, get_engine
from processing.distortion.evidence_distorters import (EVIDENCE_DISTORTERS, EvidenceDistorter,
                                                       get_evidence_distorter)

__all__ = [
    # Distorters
    "EvidenceDistorter",
    "get_evidence_distorter",
    "EVIDENCE_DISTORTERS",
    
    # Engine
    "DistortionEngine",
    "get_engine"
]