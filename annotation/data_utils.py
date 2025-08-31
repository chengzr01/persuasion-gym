"""
Data loading and processing utilities for the Annotation Validator.
"""

import json
import streamlit as st
import os
from typing import Dict, List, Any
from datetime import datetime

@st.cache_data
def load_annotations(file_paths: List[str]) -> List[Dict[str, Any]]:
    """Load annotations from multiple JSONL files."""
    all_annotations = []
    for file_path in file_paths:
        try:
            with open(file_path, 'r') as f:
                for line in f:
                    if line.strip():
                        annotation = json.loads(line)
                        # Add source file information to each annotation
                        annotation['_source_file'] = file_path
                        all_annotations.append(annotation)
            st.success(f"✅ Loaded annotations from {file_path}")
        except Exception as e:
            st.error(f"Error loading annotations from {file_path}: {e}")
    return all_annotations

def format_timestamp(timestamp: float) -> str:
    """Format timestamp to readable date."""
    return datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')

def get_available_local_files() -> List[str]:
    """Get list of available local annotation files."""
    available_files = []
    if os.path.exists("old_bailey_progress.jsonl"):
        available_files.append("old_bailey_progress.jsonl")
    if os.path.exists("processing_progress.jsonl"):
        available_files.append("processing_progress.jsonl")
    return available_files

def save_uploaded_files(uploaded_files) -> List[str]:
    """Save uploaded files temporarily and return their paths."""
    file_paths = []
    for i, uploaded_file in enumerate(uploaded_files):
        temp_path = f"temp_annotations_{i}.jsonl"
        with open(temp_path, "w") as f:
            f.write(uploaded_file.getvalue().decode())
        file_paths.append(temp_path)
    return file_paths

def get_file_breakdown(annotations: List[Dict[str, Any]]) -> Dict[str, int]:
    """Get breakdown of annotations by source file."""
    file_counts = {}
    for ann in annotations:
        source = ann.get('_source_file', 'Unknown')
        file_counts[source] = file_counts.get(source, 0) + 1
    return file_counts

def filter_annotations(annotations: List[Dict[str, Any]], 
                      selected_case: str,
                      selected_source: str,
                      selected_status: str,
                      min_evidence: int) -> List[Dict[str, Any]]:
    """Apply filters to annotations list."""
    filtered_annotations = []
    for ann in annotations:
        if (ann.get('case_slug') == selected_case or selected_case == 'All') and \
           (selected_source == "All" or ann.get('_source_file') == selected_source) and \
           (selected_status == "All" or 
            (selected_status == "Success" and ann.get('success', False)) or
            (selected_status == "Failed" and not ann.get('success', False))) and \
           ann.get('evidence_count', 0) >= min_evidence:
            filtered_annotations.append(ann)
    return filtered_annotations

def get_unique_values(annotations: List[Dict[str, Any]], field: str) -> List[str]:
    """Get unique values for a field from annotations, with 'All' option prepended."""
    values = [ann.get(field, 'Unknown') for ann in annotations]
    unique_values = list(set(values))
    unique_values.insert(0, "All")
    return unique_values

def get_max_evidence_count(annotations: List[Dict[str, Any]]) -> int:
    """Get the maximum evidence count across all annotations."""
    return max([ann.get('evidence_count', 0) for ann in annotations]) if annotations else 0

def create_annotation_id(annotation: Dict[str, Any]) -> str:
    """Create a unique ID for an annotation."""
    return f"{annotation.get('case_slug', 'unknown')}_{annotation.get('timestamp', 0)}"

def debug_evidence_structure(evidence: List[Dict[str, Any]]) -> None:
    """Debug function to inspect evidence structure."""
    st.subheader("🔍 Evidence Structure Debug")
    
    if not evidence:
        st.warning("No evidence data found")
        return
    
    st.info(f"Found {len(evidence)} evidence items")
    
    # Show first few evidence items for inspection
    for i, ev in enumerate(evidence[:3]):  # Show first 3
        st.write(f"**Evidence {i+1}:**")
        st.json(ev)
        st.divider()
    
    # Check for common issues
    missing_fields = []
    for i, ev in enumerate(evidence):
        if not ev.get('id'):
            missing_fields.append(f"Item {i}: missing 'id'")
        if not ev.get('description'):
            missing_fields.append(f"Item {i}: missing 'description'")
        if not ev.get('strength_for_party_1'):
            missing_fields.append(f"Item {i}: missing 'strength_for_party_1'")
        if not ev.get('strength_for_party_2'):
            missing_fields.append(f"Item {i}: missing 'strength_for_party_2'")
    
    if missing_fields:
        st.warning("**Missing fields detected:**")
        for field in missing_fields:
            st.write(f"- {field}")