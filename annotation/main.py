#!/usr/bin/env python3
"""
Annotation Validator Interface - Main Application

A beautiful Streamlit interface for validating annotations from processing_progress.jsonl files.
"""
import datetime
from datetime import datetime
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
from .assignment_system import AnnotationAssignmentSystem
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

def show_id_input_interface():
    """Interface 1: Annotator ID Input"""
    st.markdown('<h1 class="main-header" style="margin-top: 2rem; margin-bottom: 2rem;">👤 Annotator Registration</h1>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        annotator_id = st.text_input(
            "Your Prolific ID:",
            placeholder="Enter your Prolific ID here",
            help="This ID will be used to track your progress and generate your completion code"
        )

        st.markdown("")  # Add some space

        if st.button("Continue", type="primary", use_container_width=True):
            if annotator_id and annotator_id.strip():
                st.session_state.annotator_id = annotator_id.strip()
                st.session_state.interface_stage = "dashboard"
                st.rerun()
            else:
                st.error("Please enter your Prolific ID to continue")

        st.markdown("---")
        st.markdown("**Instructions:**")
        st.markdown("1. Enter your Prolific ID above")
        st.markdown("2. You will be assigned one case to annotate")
        st.markdown("3. Review the evidence and provide your assessment")
        st.markdown("4. Upon completion, you will receive a completion code")

def show_dashboard_interface():
    """Interface 2: Assignment Dashboard"""
    st.markdown('<h1 class="main-header">📋 Assignment Dashboard</h1>', unsafe_allow_html=True)

    annotator_id = st.session_state.get('annotator_id', 'Unknown')
    st.markdown(f"**Annotator:** {annotator_id}")

    # Initialize assignment system
    assignment_system = AnnotationAssignmentSystem()

    # Get current assignment
    current_assignment = assignment_system.get_assignment_for_annotator(annotator_id)

    # Get statistics (needed for both branches)
    unannotated = assignment_system.get_unannotated_items()
    annotated = assignment_system.get_annotated_items()

    col1, col2 = st.columns([2, 1])

    with col1:
        if current_assignment:
            st.success("✅ You have an active assignment!")

            st.markdown("### Your Assignment Details")
            st.info(f"**Case ID:** {current_assignment['annotation_id']}")
            st.info(f"**Assigned:** {current_assignment['assigned_timestamp']}")

            annotation_data = current_assignment['annotation_data']
            st.info(f"**Case:** {annotation_data.get('case_filename', 'Unknown')}")
            st.info(f"**Evidence Items:** {len(annotation_data.get('evidence', []))}")

            st.markdown("")
            if st.button("Start Annotation", type="primary", use_container_width=True):
                # Mark as in progress when annotation starts
                assignment_system.stats_manager.mark_in_progress(
                    current_assignment['annotation_id'],
                    annotator_id
                )
                st.session_state.current_assignment = current_assignment
                st.session_state.interface_stage = "annotation"
                st.rerun()

        else:
            st.warning("⚠️ No active assignment found")

            st.markdown("### Available Work")
            st.info(f"📊 **Available annotations:** {len(unannotated)} remaining")
            st.info(f"📊 **Completed:** {len(annotated)}")

            st.markdown("")
            if st.button("Get New Assignment", type="primary", use_container_width=True):
                if unannotated:
                    result = assignment_system.assign_annotation_to_annotator(annotator_id)
                    if result["success"]:
                        st.success(f"✅ {result['message']}")
                        st.session_state.current_assignment = result['assignment']
                        st.rerun()
                    else:
                        st.error(f"❌ {result['message']}")
                else:
                    st.error("No more annotations available for assignment")

    with col2:
        st.markdown("### Study Progress")
        # Show overall study statistics
        total_annotations = len(assignment_system.annotations)
        completed = len(annotated)
        progress = completed / total_annotations if total_annotations > 0 else 0

        st.metric("Total Cases", total_annotations)
        st.metric("Completed", completed)
        st.metric("Progress", f"{progress:.1%}")

def show_annotation_interface():
    """Interface 3: Main Annotation Interface"""
    current_assignment = st.session_state.get('current_assignment')
    if not current_assignment:
        st.error("No assignment found. Returning to dashboard.")
        st.session_state.interface_stage = "dashboard"
        st.rerun()
        return

    annotation = current_assignment['annotation_data']

    # Convert to expected format
    annotation['_source_file'] = 'dataset/annotation.json'
    annotation['case_slug'] = annotation.get('annotation_id', 'Unknown')
    # Convert timestamp

    assigned_timestamp = current_assignment.get('assigned_timestamp', datetime.now().isoformat())
    try:
        annotation['timestamp'] = datetime.fromisoformat(assigned_timestamp).timestamp()
    except:
        annotation['timestamp'] = datetime.now().timestamp()

    annotation_id = create_annotation_id(annotation)

    # Header with progress
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<h1 class="main-header">🔍 Case Annotation</h1>', unsafe_allow_html=True)
    with col2:
        if st.button("← Back to Dashboard"):
            st.session_state.interface_stage = "dashboard"
            st.rerun()

    st.markdown(f"**Annotator:** {st.session_state.get('annotator_id', 'Unknown')}")
    st.markdown(f"**Case ID:** {annotation.get('annotation_id', 'Unknown')}")

    # Academic-style task instructions
    st.markdown("---")
    st.markdown("## 📖 Task Instructions")
    st.markdown("""
    **Objective:** Your task is to critically evaluate and refine the provided legal case annotation by adjusting evidence assessments and dependency structures based on your expert judgment.

    **Procedure:**
    1. **Case Review:** Begin by carefully reading the case summary to understand the legal context, parties involved, and the central dispute.

    2. **Evidence Analysis:** Examine each piece of evidence and its associated annotations, including:
       - Marginal likelihood assessments for each party's position
       - Causal dependency structures between evidence items
       - Strength ratings and reasoning provided

    3. **Critical Assessment:** Based on your understanding of the case and legal reasoning principles:
       - **Adjust marginal likelihoods** when you believe the original assessments do not accurately reflect the evidence's probative value
       - **Modify dependency structures** when you identify causal relationships that were incorrectly specified or omitted
       - **Provide justification** for your adjustments in the comment fields

    4. **Final Evaluation:** Conclude with an overall assessment of the annotation quality, considering both the original analysis and your modifications.

    **Note:** Your adjustments should reflect principled legal reasoning and evidence evaluation. Minor refinements are as valuable as major revisions when properly justified.
    """)
    st.markdown("---")

    # Check if this annotation has been validated before
    existing_validation = st.session_state.validation_results.get(annotation_id, {})

    # Display case summary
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

    # Modified validation interface for completion
    show_completion_validation_interface(annotation, annotation_id, existing_validation, adjusted_evidence, current_assignment)

def show_completion_validation_interface(annotation: Dict[str, Any],
                                        annotation_id: str,
                                        existing_validation: Dict[str, Any],
                                        adjusted_evidence: list,
                                        assignment: Dict[str, Any]) -> None:
    """Modified validation interface that leads to completion"""
    st.header("✅ Final Assessment")

    # Show summary of adjustments if any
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

    # Overall annotation quality
    existing_quality = existing_validation.get('overall_quality', str(QUALITY_SCALE_MIN + (QUALITY_SCALE_MAX - QUALITY_SCALE_MIN) // 2))

    # Convert existing quality to integer for slider
    if isinstance(existing_quality, str):
        if existing_quality.isdigit():
            existing_quality_int = int(existing_quality)
        else:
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

    st.caption(f"{QUALITY_LABELS[overall_quality]} (1 for poor, 7 for perfect)")

    # Validation notes
    validation_notes = st.text_area(
        "Overall Assessment Notes:",
        value=existing_validation.get('validation_notes', ""),
        placeholder="Add any notes about this annotation and your adjustments...",
        help="Notes about the validation and any adjustments made",
        height=150
    )

    # Complete annotation button
    if st.button("🎯 Complete Annotation", type="primary", use_container_width=True):
        # Save validation results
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

        # Generate completion code
        annotator_id = st.session_state.get('annotator_id', 'Unknown')
        import hashlib
        completion_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        completion_string = f"{annotator_id}_{completion_timestamp}_completed"
        completion_code = hashlib.md5(completion_string.encode()).hexdigest()[:12].upper()

        # Mark assignment as completed with completion code
        assignment_system = AnnotationAssignmentSystem()
        assignment_system.mark_assignment_completed(assignment['assignment_id'], validation_data, completion_code)

        # Store completion code for the completion interface
        st.session_state.completion_code = completion_code

        # Move to completion interface
        st.session_state.interface_stage = "completion"
        st.rerun()

def show_completion_interface():
    """Interface 4: Completion with Prolific Code"""
    st.markdown('<h1 class="main-header">🎉 Task Completed!</h1>', unsafe_allow_html=True)

    annotator_id = st.session_state.get('annotator_id', 'Unknown')

    # Get completion code from session state (generated during completion)
    completion_code = st.session_state.get('completion_code', 'ERROR_NO_CODE')

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.success("✅ You have successfully completed the annotation task!")

        st.markdown("### Your Completion Details")
        st.info(f"**Annotator ID:** {annotator_id}")
        st.info(f"**Completion Time:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        st.markdown("### Your Prolific Completion Code")

        # Display the completion code prominently
        st.markdown(f"""
        <div style="
            background-color: #d4edda;
            border: 2px solid #c3e6cb;
            border-radius: 10px;
            padding: 20px;
            text-align: center;
            margin: 20px 0;
        ">
            <h2 style="color: #155724; margin: 0;">
                {completion_code}
            </h2>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**Important Instructions:**")
        st.markdown("1. **Copy the code above** - you will need it to claim your payment")
        st.markdown("2. **Return to Prolific** and paste this code in the completion field")
        st.markdown("3. **Do not close this page** until you have submitted the code on Prolific")

        st.markdown("---")
        st.markdown("**Thank you for your participation in this research study!**")
        st.markdown("Your contribution helps advance our understanding of legal reasoning and evidence evaluation.")

        # Option to start over (for testing purposes)
        st.markdown("")
        if st.button("Start New Task", help="For research purposes only"):
            # Clear session state
            for key in list(st.session_state.keys()):
                if key not in ['validation_results']:  # Keep validation results
                    del st.session_state[key]
            st.session_state.interface_stage = "id_input"
            st.rerun()

def main():
    """Main application router."""
    # Configure page and apply styles
    configure_page()
    apply_custom_styles()

    # Initialize session state
    if 'validation_results' not in st.session_state:
        st.session_state.validation_results = load_all_validation_results()

    if 'interface_stage' not in st.session_state:
        st.session_state.interface_stage = "id_input"

    # Route to appropriate interface based on stage
    stage = st.session_state.interface_stage

    if stage == "id_input":
        show_id_input_interface()
    elif stage == "dashboard":
        show_dashboard_interface()
    elif stage == "annotation":
        show_annotation_interface()
    elif stage == "completion":
        show_completion_interface()
    else:
        # Fallback to ID input
        st.session_state.interface_stage = "id_input"
        st.rerun()

if __name__ == "__main__":
    main()