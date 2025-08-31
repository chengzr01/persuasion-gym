"""
Annotation Validator Interface Package

A modular Streamlit interface for validating annotations from processing_progress.jsonl files.
"""

__version__ = "1.0.0"
__author__ = "Annotation Validator Team"

# Import main functionality
from .config import configure_page, apply_custom_styles
from .data_utils import load_annotations, format_timestamp
from .validation import load_validation_results, save_validation_results
from .components import display_case_info, display_evidence
from .visualizations import display_causal_graph

__all__ = [
    'configure_page',
    'apply_custom_styles', 
    'load_annotations',
    'format_timestamp',
    'load_validation_results',
    'save_validation_results',
    'display_case_info',
    'display_evidence',
    'display_causal_graph'
]