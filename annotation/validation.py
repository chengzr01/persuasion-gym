"""
Validation and persistence layer for the Annotation Validator.
"""

import json
import streamlit as st
import os
from typing import Dict, Any
from datetime import datetime
try:
    from .config import VALIDATION_FILE
except ImportError:
    from config import VALIDATION_FILE

def load_validation_results() -> Dict[str, Any]:
    """Load existing validation results."""
    if os.path.exists(VALIDATION_FILE):
        try:
            with open(VALIDATION_FILE, 'r') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_validation_results(validation_data: Dict[str, Any]) -> None:
    """Save validation results to file."""
    try:
        with open(VALIDATION_FILE, 'w') as f:
            json.dump(validation_data, f, indent=2)
    except Exception as e:
        st.error(f"Error saving validation results: {e}")

def create_validation_data(annotation_id: str,
                          annotation: Dict[str, Any],
                          overall_quality: str,
                          issues_found: list,
                          validation_notes: str) -> Dict[str, Any]:
    """Create validation data structure."""
    return {
        'annotation_id': annotation_id,
        'case_slug': annotation.get('case_slug'),
        'source_file': annotation.get('_source_file', 'Unknown'),
        'timestamp': datetime.now().isoformat(),
        'overall_quality': overall_quality,
        'issues_found': issues_found,
        'validation_notes': validation_notes,
        'validator': st.session_state.get('validator_name', 'Anonymous')
    }

def get_validation_statistics(validation_results: Dict[str, Any]) -> tuple:
    """Get validation statistics for display."""
    total_validated = len(validation_results)
    quality_counts = {}
    source_counts = {}
    
    for validation in validation_results.values():
        quality = validation.get('overall_quality', 'Unknown')
        quality_counts[quality] = quality_counts.get(quality, 0) + 1
        
        source = validation.get('source_file', 'Unknown')
        if source != 'Unknown':
            source_name = os.path.basename(source)
            source_counts[source_name] = source_counts.get(source_name, 0) + 1
    
    return total_validated, quality_counts, source_counts

def display_validation_success(validation_data: Dict[str, Any]) -> None:
    """Display validation success message."""
    st.markdown(f"""
    <div class="validation-saved">
        ✅ Validation saved successfully!<br>
        <strong>Annotation ID:</strong> {validation_data['annotation_id']}<br>
        <strong>Source File:</strong> {os.path.basename(validation_data.get('source_file', 'Unknown'))}<br>
        <strong>Quality:</strong> {validation_data['overall_quality']}<br>
        <strong>Issues Found:</strong> {len(validation_data['issues_found'])}<br>
        <strong>Timestamp:</strong> {validation_data['timestamp']}
    </div>
    """, unsafe_allow_html=True)