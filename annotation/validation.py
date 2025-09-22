"""
Validation and persistence layer for the Annotation Validator.
"""

import json
import streamlit as st
import os
from typing import Dict, Any
from datetime import datetime
from .config import VALIDATION_FILE


def get_validation_file_path(source_file: str, validator_name: str = None) -> str:
    """Get the validation file path based on source file, including validator name and timestamp."""
    if source_file:
        # Extract base filename without extension
        base_name = os.path.splitext(os.path.basename(source_file))[0]
        
        # Get validator name from session state if not provided
        if validator_name is None:
            validator_name = st.session_state.get('validator_name', 'Anonymous')
        
        # Clean validator name for filename (remove special characters)
        clean_validator = "".join(c if c.isalnum() or c in "-_" else "_" for c in validator_name)
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create filename with validator name and timestamp
        return os.path.join("results", f"{base_name}_{clean_validator}_{timestamp}.validation.json")
    else:
        # Fallback to default validation file with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        validator_name = st.session_state.get('validator_name', 'Anonymous')
        clean_validator = "".join(c if c.isalnum() or c in "-_" else "_" for c in validator_name)
        return os.path.join("results", f"validation_{clean_validator}_{timestamp}.json")

def load_validation_results(source_file: str) -> Dict[str, Any]:
    """Load existing validation results for a specific source file."""
    # Load from all validation files matching this source file pattern
    all_results = {}
    results_dir = "results"
    
    if source_file and os.path.exists(results_dir):
        base_name = os.path.splitext(os.path.basename(source_file))[0]
        # Look for all validation files with this base name
        for file in os.listdir(results_dir):
            if file.startswith(f"{base_name}_") and file.endswith('.validation.json'):
                file_path = os.path.join(results_dir, file)
                try:
                    with open(file_path, 'r') as f:
                        file_results = json.load(f)
                        all_results.update(file_results)
                except Exception:
                    continue
    
    return all_results

def load_all_validation_results() -> Dict[str, Any]:
    """Load all validation results from all files in results directory."""
    all_results = {}
    results_dir = "results"
    
    if os.path.exists(results_dir):
        for file in os.listdir(results_dir):
            # Only load validation files, not assignment files
            if file.endswith('.validation.json'):
                file_path = os.path.join(results_dir, file)
                try:
                    with open(file_path, 'r') as f:
                        file_results = json.load(f)
                        all_results.update(file_results)
                except Exception:
                    continue
            # Skip assignment system files
            elif file == 'annotation.json':
                continue
    
    # Also load from default validation file for backward compatibility
    if os.path.exists(VALIDATION_FILE):
        try:
            with open(VALIDATION_FILE, 'r') as f:
                all_results.update(json.load(f))
        except Exception:
            pass
    
    return all_results

def save_validation_results(validation_data: Dict[str, Any], source_file: str) -> None:
    """Save validation results to file with annotator name and timestamp."""
    try:
        # Get a new validation file path with timestamp
        validation_file = get_validation_file_path(source_file)
        
        # Ensure the results directory exists
        results_dir = os.path.dirname(validation_file)
        if results_dir and not os.path.exists(results_dir):
            os.makedirs(results_dir, exist_ok=True)
        
        # Save validation data to new file (each save creates a new timestamped file)
        with open(validation_file, 'w') as f:
            json.dump(validation_data, f, indent=2)
            
        # Display the saved filename for user reference
        st.success(f"Validation saved to: {os.path.basename(validation_file)}")
    except Exception as e:
        st.error(f"Error saving validation results: {e}")

def save_single_validation(annotation_id: str, validation_entry: Dict[str, Any], source_file: str) -> None:
    """Save a single validation entry."""
    save_validation_results({annotation_id: validation_entry}, source_file)

def create_validation_data(annotation_id: str,
                          annotation: Dict[str, Any],
                          overall_quality: str,
                          validation_notes: str,
                          adjusted_evidence: list = None) -> Dict[str, Any]:
    """Create validation data structure with optional adjustments."""
    validation_data = {
        'annotation_id': annotation_id,
        'case_slug': annotation.get('case_slug'),
        'case_summary': annotation.get('case_summary'),
        'source_file': annotation.get('_source_file', 'Unknown'),
        'timestamp': datetime.now().isoformat(),
        'overall_quality': str(overall_quality),
        'validation_notes': validation_notes,
        'validator': st.session_state.get('validator_name', 'Anonymous'),
        'original_evidence_count': len(annotation.get('evidence', []))
    }
    
    # Add adjustments if provided
    if adjusted_evidence:
        adjustments = []
        for evidence in adjusted_evidence:
            if 'adjustments' in evidence:
                adj = evidence['adjustments']
                
                # Only include evidence that has actual changes
                changes_made = (
                    adj['party_1_strength'] != evidence.get('strength_for_party_1', {}).get('strength', 0.0) or
                    adj['party_2_strength'] != evidence.get('strength_for_party_2', {}).get('strength', 0.0) or
                    adj['comment'].strip() != '' or
                    any(comment.strip() != '' for comment in adj['causal_links_comments'].values())
                )
                
                if changes_made:
                    adjusted_ev = {
                        'id': evidence.get('id', 'Unknown'),
                        'description': evidence.get('description', ''),
                        'original_strengths': {
                            'party_1': evidence.get('strength_for_party_1', {}).get('strength', 0.0),
                            'party_2': evidence.get('strength_for_party_2', {}).get('strength', 0.0)
                        },
                        'adjusted_strengths': {
                            'party_1': adj['party_1_strength'],
                            'party_2': adj['party_2_strength']
                        },
                        'comment': adj['comment'],
                        'causal_links_comments': adj['causal_links_comments'],
                        'original_causal_links': evidence.get('causal_link', [])
                    }
                    adjustments.append(adjusted_ev)
        
        validation_data['adjustments'] = adjustments
        validation_data['adjustments_count'] = len(adjustments)
    
    return validation_data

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
    adjustments_count = validation_data.get('adjustments_count', 0)
    quality = validation_data['overall_quality']
    
    # Format quality display - quality is now always a string
    quality_display = f"{quality}/7"
    
    st.markdown(f"""
    <div class="validation-saved">
        ✅ Validation saved successfully!<br>
        <strong>Annotation ID:</strong> {validation_data['annotation_id']}<br>
        <strong>Source File:</strong> {os.path.basename(validation_data.get('source_file', 'Unknown'))}<br>
        <strong>Quality Rating:</strong> {quality_display}<br>
        <strong>Evidence Adjustments:</strong> {adjustments_count}<br>
        <strong>Timestamp:</strong> {validation_data['timestamp']}
    </div>
    """, unsafe_allow_html=True)