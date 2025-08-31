#!/usr/bin/env python3
"""
Annotation Validator Interface - Main Application

A beautiful Streamlit interface for validating annotations from processing_progress.jsonl files.
"""

import streamlit as st
import os
from typing import List, Dict, Any

# Import all modules (support both relative and absolute imports)
try:
    from .config import (
        configure_page, apply_custom_styles, 
        STATUS_OPTIONS, QUALITY_OPTIONS, ISSUE_OPTIONS
    )
    from .data_utils import (
        load_annotations, format_timestamp, get_available_local_files,
        save_uploaded_files, get_file_breakdown, filter_annotations,
        get_unique_values, get_max_evidence_count, create_annotation_id,
        debug_evidence_structure
    )
    from .validation import (
        load_validation_results, save_validation_results, 
        create_validation_data, get_validation_statistics,
        display_validation_success
    )
    from .components import (
        display_case_info, display_evidence, display_evidence_summary,
        display_annotation_metrics, display_validation_statistics,
        display_file_breakdown, display_debug_info
    )
    from .visualizations import display_causal_graph
except ImportError:
    from config import (
        configure_page, apply_custom_styles, 
        STATUS_OPTIONS, QUALITY_OPTIONS, ISSUE_OPTIONS
    )
    from data_utils import (
        load_annotations, format_timestamp, get_available_local_files,
        save_uploaded_files, get_file_breakdown, filter_annotations,
        get_unique_values, get_max_evidence_count, create_annotation_id,
        debug_evidence_structure
    )
    from validation import (
        load_validation_results, save_validation_results, 
        create_validation_data, get_validation_statistics,
        display_validation_success
    )
    from ui_components import (
        display_case_info, display_evidence, display_evidence_summary,
        display_annotation_metrics, display_validation_statistics,
        display_file_breakdown, display_debug_info
    )
    from visualizations import display_causal_graph

def setup_file_source_selection() -> List[str]:
    """Handle file source selection in sidebar."""
    st.header("📁 Data Source")
    
    file_source_option = st.radio(
        "Choose data source:",
        ["Use Local Files", "Upload Files", "Use File Paths"]
    )
    
    file_paths = []
    
    if file_source_option == "Use Local Files":
        available_files = get_available_local_files()
        
        if available_files:
            st.info(f"📁 Found local files: {', '.join(available_files)}")
            selected_files = st.multiselect(
                "Select files to load:",
                available_files,
                default=available_files,
                help="Choose which progress files to include"
            )
            file_paths = selected_files if selected_files else []
        else:
            st.warning("⚠️ No local progress files found")
            
    elif file_source_option == "Upload Files":
        uploaded_files = st.file_uploader(
            "Upload progress files",
            type=['jsonl', 'json'],
            accept_multiple_files=True,
            help="Upload one or more annotation files"
        )
        if uploaded_files:
            file_paths = save_uploaded_files(uploaded_files)
            
    else:  # Use File Paths
        st.info("Enter file paths (one per line):")
        file_path_input = st.text_area(
            "File paths:",
            value="old_bailey_progress.jsonl\nprocessing_progress.jsonl",
            help="Enter file paths, one per line"
        )
        file_paths = [path.strip() for path in file_path_input.split('\n') if path.strip()]
    
    return file_paths

def setup_filters(annotations: List[Dict[str, Any]]) -> tuple:
    """Setup filter controls in sidebar."""
    st.header("🔍 Filters")
    
    # Case filter
    case_slugs = get_unique_values(annotations, 'case_slug')
    selected_case = st.selectbox("Select Case:", case_slugs, index=0)
    
    # Source file filter
    source_files = get_unique_values(annotations, '_source_file')
    selected_source = st.selectbox("Filter by Source File:", source_files, index=0)
    
    # Status filter
    selected_status = st.selectbox("Filter by Status:", STATUS_OPTIONS, index=0)
    
    # Evidence count filter
    max_evidence = get_max_evidence_count(annotations)
    min_evidence = st.slider(
        "Minimum Evidence Count:",
        min_value=0,
        max_value=max_evidence,
        value=0
    )
    
    return selected_case, selected_source, selected_status, min_evidence

def display_evidence_section(annotation: Dict[str, Any]) -> None:
    """Display the evidence analysis section."""
    if 'evidence' in annotation and annotation['evidence']:
        st.header("📋 Evidence Analysis")
        
        try:
            # Display evidence summary
            if display_evidence_summary(annotation['evidence']):
                # Detailed evidence view
                st.subheader("Detailed Evidence Review")
                
                for evidence in annotation['evidence']:
                    try:
                        display_evidence(evidence)
                    except Exception as e:
                        st.error(f"Error displaying evidence: {e}")
                        st.json(evidence)  # Show raw data for debugging
            else:
                # Show debug information
                debug_evidence_structure(annotation['evidence'])
                
        except Exception as e:
            st.error(f"Error processing evidence: {e}")
            st.info("Raw evidence data:")
            st.json(annotation.get('evidence', []))
            debug_evidence_structure(annotation.get('evidence', []))

def display_validation_interface(annotation: Dict[str, Any], 
                                annotation_id: str,
                                existing_validation: Dict[str, Any]) -> None:
    """Display the validation interface."""
    st.header("✅ Validation")
    
    # Show existing validation if available
    if existing_validation:
        st.info(f"📝 Previous validation found from {existing_validation.get('timestamp', 'unknown')}")
        with st.expander("View Previous Validation"):
            st.json(existing_validation)
    
    col1, col2 = st.columns(2)
    
    with col1:
        overall_quality = st.selectbox(
            "Overall Annotation Quality:",
            QUALITY_OPTIONS,
            index=QUALITY_OPTIONS.index(existing_validation.get('overall_quality', "")),
            help="Rate the overall quality of this annotation"
        )
        
        issues_found = st.multiselect(
            "Issues Found:",
            ISSUE_OPTIONS,
            default=existing_validation.get('issues_found', []),
            help="Select any issues you found in this annotation"
        )
    
    with col2:
        validation_notes = st.text_area(
            "Validation Notes:",
            value=existing_validation.get('validation_notes', ""),
            placeholder="Add any notes about this annotation...",
            help="Optional notes about the validation"
        )
        
        if st.button("💾 Save Validation", type="primary"):
            # Save validation results
            validation_data = create_validation_data(
                annotation_id, annotation, overall_quality, 
                issues_found, validation_notes
            )
            
            st.session_state.validation_results[annotation_id] = validation_data
            save_validation_results(st.session_state.validation_results)
            
            display_validation_success(validation_data)

def main():
    """Main application function."""
    # Configure page and apply styles
    configure_page()
    apply_custom_styles()
    
    st.markdown('<h1 class="main-header">🔍 Annotation Validator</h1>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'validation_results' not in st.session_state:
        st.session_state.validation_results = load_validation_results()
    
    # Initialize variables
    filtered_annotations = []
    annotations = []
    
    # Sidebar for file selection and filters
    with st.sidebar:
        file_paths = setup_file_source_selection()
        
        if file_paths:
            # Validate that files exist
            existing_files = [path for path in file_paths if os.path.exists(path)]
            if existing_files:
                annotations = load_annotations(existing_files)
                
                if annotations:
                    st.success(f"✅ Loaded {len(annotations)} total annotations from {len(existing_files)} files")
                    
                    # Show file breakdown
                    file_counts = get_file_breakdown(annotations)
                    display_file_breakdown(file_counts)
                    
                    # Setup filters
                    selected_case, selected_source, selected_status, min_evidence = setup_filters(annotations)
                    
                    # Apply filters
                    filtered_annotations = filter_annotations(
                        annotations, selected_case, selected_source, selected_status, min_evidence
                    )
                    
                    st.info(f"📊 Showing {len(filtered_annotations)} filtered annotations")
                    
                else:
                    st.error("❌ No annotations found in selected files")
            else:
                st.error("❌ None of the specified files exist")
        else:
            st.info("👆 Please select or specify files to load")
    
    # Main content area
    if filtered_annotations:
        # Display selected annotation
        if len(filtered_annotations) > 1:
            annotation_index = st.selectbox(
                "Select Annotation to Review:",
                range(len(filtered_annotations)),
                format_func=lambda x: f"{filtered_annotations[x].get('case_slug', 'Unknown')} - {format_timestamp(filtered_annotations[x].get('timestamp', 0))} ({os.path.basename(filtered_annotations[x].get('_source_file', 'Unknown'))})"
            )
        else:
            annotation_index = 0
        
        annotation = filtered_annotations[annotation_index]
        annotation_id = create_annotation_id(annotation)
        
        # Check if this annotation has been validated before
        existing_validation = st.session_state.validation_results.get(annotation_id, {})
        
        # Display annotation metadata
        display_annotation_metrics(annotation)
        
        # Display case information
        if 'case' in annotation:
            display_case_info(annotation['case'])
        
        # Display evidence
        display_evidence_section(annotation)
        
        # Display causal graph
        try:
            if 'evidence' in annotation and annotation['evidence']:
                display_causal_graph(annotation['evidence'])
        except Exception as e:
            st.error(f"Error creating causal graph: {e}")
            st.info("Raw evidence data:")
            st.json(annotation.get('evidence', []))

        # Validation interface
        display_validation_interface(annotation, annotation_id, existing_validation)
        
        # Raw data view
        with st.expander("🔍 Raw Annotation Data"):
            st.json(annotation)
    
    else:
        # Display appropriate message based on state
        if not file_paths:
            st.info("👆 Please select files to begin validating annotations")
        elif not any(os.path.exists(path) for path in file_paths):
            st.warning("⚠️ None of the specified files exist. Please check the file paths.")
        elif not annotations:
            st.error("❌ No annotations found in the selected files.")
        else:
            st.info("🔍 No annotations match the current filters. Try adjusting the filter criteria.")
    
    # Sidebar statistics and debug
    if st.session_state.validation_results:
        total_validated, quality_counts, source_counts = get_validation_statistics(
            st.session_state.validation_results
        )
        display_validation_statistics(total_validated, quality_counts, source_counts)
    
    # Debug section
    with st.sidebar:
        st.header("🐛 Debug Options") 
        display_debug_info(annotations, filtered_annotations)

if __name__ == "__main__":
    main()