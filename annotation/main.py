#!/usr/bin/env python3
"""
Annotation Validator Interface - Main Application

A beautiful Streamlit interface for validating annotations from processing_progress.jsonl files.
"""

import streamlit as st
import os
from typing import List, Dict, Any

from .config import (
    configure_page, apply_custom_styles, 
    STATUS_OPTIONS, QUALITY_SCALE_MIN, QUALITY_SCALE_MAX, QUALITY_LABELS
)
from .data_utils import (
    load_annotations, format_timestamp, get_available_local_files,
    save_uploaded_files, get_file_breakdown, filter_annotations,
    get_unique_values, get_max_evidence_count, create_annotation_id,
    debug_evidence_structure
)
from .validation import (
    load_validation_results, load_all_validation_results,
    save_single_validation, create_validation_data, get_validation_statistics,
    display_validation_success
)
from .components import (
    display_case_info, display_evidence, display_evidence_summary,
    display_annotation_metrics, display_validation_statistics,
    display_file_breakdown, display_debug_info, display_case_summary,
    display_evidence_with_adjustments
)
from .visualizations import display_causal_graph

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
            # Collapsible section for file list
            with st.expander(f"📁 Found {len(available_files)} local files", expanded=False):
                st.text('\n'.join(available_files))
            
            # Add search/filter functionality
            search_query = st.text_input(
                "🔍 Search files:", 
                placeholder="Type to filter file names...",
                help="Filter files by name"
            )
            
            # Filter files based on search query
            if search_query:
                filtered_files = [f for f in available_files if search_query.lower() in f.lower()]
            else:
                filtered_files = available_files
            
            if filtered_files:
                st.info(f"Showing {len(filtered_files)} of {len(available_files)} files")
                selected_files = st.multiselect(
                    "Select files to load:",
                    filtered_files,
                    default=[],
                    help="Choose which progress files to include"
                )
                file_paths = selected_files if selected_files else []
            else:
                st.warning(f"No files match '{search_query}'")
                file_paths = []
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

def display_evidence_section_with_adjustments(annotation: Dict[str, Any], annotation_id: str) -> list:
    """Display the evidence analysis section with adjustment capabilities."""
    adjusted_evidence = []
    
    if 'evidence' in annotation and annotation['evidence']:
        st.header("📋 Evidence Review")
        
        try:
            # Display evidence summary
            if display_evidence_summary(annotation['evidence']):
                # Always show adjustable evidence view
                st.subheader("📝 Adjust Evidence Annotations")
                st.info("💡 Review each piece of evidence below. Use the sliders to adjust evidence strengths and add comments about evidence and causal links as needed.")
                
                for i, evidence in enumerate(annotation['evidence']):
                    try:
                        adjusted_ev = display_evidence_with_adjustments(evidence, i)
                        adjusted_evidence.append(adjusted_ev)
                    except Exception as e:
                        st.error(f"Error displaying evidence {i}: {e}")
                        st.json(evidence)
                        adjusted_evidence.append(evidence)
                            
                # Info about saving adjustments
                if adjusted_evidence:
                    # Check if there are any actual changes
                    has_changes = any(
                        'adjustments' in ev and (
                            ev['adjustments']['party_1_strength'] != ev.get('strength_for_party_1', {}).get('strength', 0.0) or
                            ev['adjustments']['party_2_strength'] != ev.get('strength_for_party_2', {}).get('strength', 0.0) or
                            ev['adjustments']['comment'].strip() != '' or
                            any(comment.strip() != '' for comment in ev['adjustments']['causal_links_comments'].values())
                        ) for ev in adjusted_evidence
                    )
                    
                    if has_changes:
                        st.info("ℹ️ Your adjustments will be saved when you complete the final validation below")
                    else:
                        st.info("ℹ️ You can make adjustments above or proceed directly to validation below")
                        
            else:
                # Show debug information
                debug_evidence_structure(annotation['evidence'])
                
        except Exception as e:
            st.error(f"Error processing evidence: {e}")
            st.info("Raw evidence data:")
            st.json(annotation.get('evidence', []))
            debug_evidence_structure(annotation.get('evidence', []))
    
    return adjusted_evidence

def display_validation_interface(annotation: Dict[str, Any], 
                                annotation_id: str,
                                existing_validation: Dict[str, Any],
                                adjusted_evidence: list = None) -> None:
    """Display the validation interface."""
    st.header("✅ Final Notes")
    
    # Show summary of adjustments if any - Display notifications first
    if adjusted_evidence:
        adjustments_count = sum(1 for ev in adjusted_evidence if 'adjustments' in ev and (
            ev['adjustments']['party_1_strength'] != ev.get('strength_for_party_1', {}).get('strength', 0.0) or
            ev['adjustments']['party_2_strength'] != ev.get('strength_for_party_2', {}).get('strength', 0.0) or
            ev['adjustments']['comment'].strip() != '' or
            any(comment.strip() != '' for comment in ev['adjustments']['causal_links_comments'].values())
        ))
        
        if adjustments_count > 0:
            st.info(f"📝 You have made adjustments to {adjustments_count} evidence item(s)")
        else:
            st.info("ℹ️ No adjustments made - validating original annotation")
    
    # Overall annotation quality - separate row
    # Get existing quality value, default to middle of scale if not found
    existing_quality = existing_validation.get('overall_quality', str(QUALITY_SCALE_MIN + (QUALITY_SCALE_MAX - QUALITY_SCALE_MIN) // 2))
    
    # Convert existing quality to integer for slider, handling both string numbers and legacy text
    if isinstance(existing_quality, str):
        if existing_quality.isdigit():
            existing_quality_int = int(existing_quality)
        else:
            # Handle legacy string values - convert to numeric
            quality_mapping = {"Poor": 1, "Fair": 3, "Good": 6, "Excellent": 7}
            existing_quality_int = quality_mapping.get(existing_quality, 4)
    else:
        existing_quality_int = int(existing_quality)
    
    overall_quality = st.slider(
        "Overall Annotation Quality:",
        min_value=QUALITY_SCALE_MIN,
        max_value=QUALITY_SCALE_MAX,
        value=existing_quality_int,
        step=1,
        help="Rate the overall quality of this annotation on a scale from 1 (Poor) to 7 (Perfect)",
        format="%d"
    )
    
    # Display the label for the current selection
    st.caption(f"{QUALITY_LABELS[overall_quality]} (1 for poor, 7 for perfect)")
    
    # Validation notes - separate row
    validation_notes = st.text_area(
        "Overall Validation Notes:",
        value=existing_validation.get('validation_notes', ""),
        placeholder="Add any notes about this annotation and your adjustments...",
        help="Notes about the validation and any adjustments made",
        height=150
    )
    
    # Save button - final component
    if st.button("💾 Save Final Results", type="primary"):
        # Save validation results with adjustments
        validation_data = create_validation_data(
            annotation_id, annotation, overall_quality, 
            validation_notes, adjusted_evidence
        )
        
        # Get the source file for this annotation
        source_file = annotation.get('_source_file', 'Unknown')
        
        # Save to file-specific validation file
        save_single_validation(annotation_id, validation_data, source_file)
        
        # Update session state
        st.session_state.validation_results[annotation_id] = validation_data
        
        display_validation_success(validation_data)

def main():
    """Main application function."""
    # Configure page and apply styles
    configure_page()
    apply_custom_styles()
    
    st.markdown('<h1 class="main-header">🔍 Annotation Validator</h1>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'validation_results' not in st.session_state:
        st.session_state.validation_results = load_all_validation_results()
    
    # Initialize variables
    filtered_annotations = []
    annotations = []
    
    # Sidebar for file selection and filters
    with st.sidebar:
        # Validator name input
        st.header("👤 Validator Information")
        validator_name = st.text_input(
            "Validator Name:",
            value=st.session_state.get('validator_name', ''),
            placeholder="Enter your name",
            help="Your name will be saved with each validation"
        )
        
        # Update session state with validator name
        if validator_name:
            st.session_state.validator_name = validator_name
        elif 'validator_name' not in st.session_state:
            st.session_state.validator_name = 'Anonymous'
        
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
        
        # Display case summary at the top
        display_case_summary(annotation)
        
        # Display annotation metadata
        display_annotation_metrics(annotation)
        
        # Display case information
        if 'case' in annotation:
            display_case_info(annotation['case'])
        
        # Display evidence with adjustment capabilities
        adjusted_evidence = display_evidence_section_with_adjustments(annotation, annotation_id)
        
        # Display causal graph
        try:
            if 'evidence' in annotation and annotation['evidence']:
                display_causal_graph(annotation['evidence'])
        except Exception as e:
            st.error(f"Error creating causal graph: {e}")
            st.info("Raw evidence data:")
            st.json(annotation.get('evidence', []))

        # Validation interface
        display_validation_interface(annotation, annotation_id, existing_validation, adjusted_evidence)
    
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