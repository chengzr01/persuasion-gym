"""
UI display components for the Annotation Validator.
"""

import streamlit as st
import pandas as pd
from typing import Dict, List, Any
import os

def create_strength_meter(strength: float, party_name: str, reasoning: str) -> str:
    """Create a visual strength meter."""
    percentage = int(strength * 100)
    color_class = "party-1" if "Petitioner" in party_name else "party-2"
    
    return f"""
    <div class="strength-meter">
        <div style="display: flex; justify-content: space-between; margin-bottom: 0.25rem;">
            <span><strong>{party_name}</strong></span>
            <span><strong>{percentage}%</strong></span>
        </div>
        <div class="strength-fill {color_class}" style="width: {percentage}%;"></div>
        <div style="font-size: 0.8rem; color: #666; margin-top: 0.25rem;">
            {reasoning}
        </div>
    </div>
    """

def display_evidence_with_adjustments(evidence: Dict[str, Any], ev_index: int) -> Dict[str, Any]:
    """Display a single evidence item with adjustment controls."""
    try:
        # Safely get evidence fields with defaults
        ev_id = evidence.get('id', 'Unknown')
        description = evidence.get('description', 'No description available')
        
        # Safely get party strength information
        party_1_data = evidence.get('strength_for_party_1', {})
        party_2_data = evidence.get('strength_for_party_2', {})
        
        party_1_name = party_1_data.get('party', 'Party 1')
        party_1_strength = party_1_data.get('strength', 0.0)
        party_1_reasoning = party_1_data.get('reasoning', 'No reasoning provided')
        
        party_2_name = party_2_data.get('party', 'Party 2')
        party_2_strength = party_2_data.get('strength', 0.0)
        party_2_reasoning = party_2_data.get('reasoning', 'No reasoning provided')
        
        # Initialize session state for this evidence if not exists
        if f'evidence_{ev_index}_adjustments' not in st.session_state:
            st.session_state[f'evidence_{ev_index}_adjustments'] = {
                'party_1_strength': party_1_strength,
                'party_2_strength': party_2_strength,
                'comment': '',
                'causal_links_comments': {}
            }
        
        adjustments = st.session_state[f'evidence_{ev_index}_adjustments']
        
        with st.container():
            st.markdown(f"""
            <div class="evidence-card">
                <h4>Evidence {ev_id}</h4>
                <p><strong>Description:</strong> {description}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Strength adjustment controls
            st.markdown("#### 🎛️ Evidence Strength")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"**{party_1_name} Strength**")
                new_party_1_strength = st.slider(
                    f"Strength for {party_1_name}",
                    min_value=0.0, max_value=1.0, 
                    value=adjustments['party_1_strength'],
                    step=0.1,
                    key=f"slider_party1_{ev_index}"
                )
                adjustments['party_1_strength'] = new_party_1_strength
                
                # Display original reasoning
                st.markdown(f"**Original Reasoning:** {party_1_reasoning}")
            
            with col2:
                st.markdown(f"**{party_2_name} Strength**")
                new_party_2_strength = st.slider(
                    f"Strength for {party_2_name}",
                    min_value=0.0, max_value=1.0,
                    value=adjustments['party_2_strength'],
                    step=0.1,
                    key=f"slider_party2_{ev_index}"
                )
                adjustments['party_2_strength'] = new_party_2_strength
                
                # Display original reasoning
                st.markdown(f"**Original Reasoning:** {party_2_reasoning}")
            
            # Evidence comment
            adjustments['comment'] = st.text_area(
                "Add your comment about this evidence:",
                value=adjustments['comment'],
                key=f"comment_{ev_index}",
                placeholder="Add notes about the evidence strength, reasoning, or any observations...",
                height=80
            )
            
            # Display and edit causal links
            causal_links = evidence.get('causal_link', [])
            if causal_links:
                st.markdown("#### 🔗 Causal Links")
                for i, link in enumerate(causal_links):
                    try:
                        linked_to = link.get('linked_to', 'Unknown')
                        reasoning = link.get('reasoning', 'No reasoning provided')
                        position = link.get('position', 'Unknown')
                        
                        link_key = f"{linked_to}_{position}"
                        
                        st.markdown(f"**Link to {linked_to} ({position}):**")
                        st.markdown(f"*Original reasoning:* {reasoning}")
                        
                        # Comment box for this causal link
                        if link_key not in adjustments['causal_links_comments']:
                            adjustments['causal_links_comments'][link_key] = ''
                        
                        adjustments['causal_links_comments'][link_key] = st.text_area(
                            f"Comment on causal link to {linked_to}:",
                            value=adjustments['causal_links_comments'][link_key],
                            key=f"causal_comment_{ev_index}_{i}",
                            placeholder=f"Add notes about the causal relationship with {linked_to}...",
                            height=60
                        )
                        
                    except Exception as e:
                        st.warning(f"⚠️ Error displaying causal link: {e}")
                        st.json(link)
            
            # Show changes indicator
            changes_made = (
                new_party_1_strength != party_1_strength or
                new_party_2_strength != party_2_strength or
                adjustments['comment'].strip() != '' or
                any(comment.strip() != '' for comment in adjustments['causal_links_comments'].values())
            )
            
            if changes_made:
                st.info("✏️ Changes made to this evidence")
            
            st.divider()
            
        # Return the adjusted evidence data
        adjusted_evidence = evidence.copy()
        adjusted_evidence['adjustments'] = adjustments
        return adjusted_evidence
            
    except Exception as e:
        st.error(f"Error displaying evidence: {e}")
        st.info("Raw evidence data:")
        st.json(evidence)
        return evidence

def display_evidence(evidence: Dict[str, Any]) -> None:
    """Display a single evidence item (original function for backward compatibility)."""
    try:
        # Safely get evidence fields with defaults
        ev_id = evidence.get('id', 'Unknown')
        description = evidence.get('description', 'No description available')
        
        # Safely get party strength information
        party_1_data = evidence.get('strength_for_party_1', {})
        party_2_data = evidence.get('strength_for_party_2', {})
        
        party_1_name = party_1_data.get('party', 'Party 1')
        party_1_strength = party_1_data.get('strength', 0.0)
        party_1_reasoning = party_1_data.get('reasoning', 'No reasoning provided')
        
        party_2_name = party_2_data.get('party', 'Party 2')
        party_2_strength = party_2_data.get('strength', 0.0)
        party_2_reasoning = party_2_data.get('reasoning', 'No reasoning provided')
        
        with st.container():
            st.markdown(f"""
            <div class="evidence-card">
                <h4>Evidence {ev_id}</h4>
                <p><strong>Description:</strong> {description}</p>
            </div>
            """, unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"**{party_1_name} Strength**")
                st.markdown(create_strength_meter(
                    party_1_strength,
                    party_1_name,
                    party_1_reasoning
                ), unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"**{party_2_name} Strength**")
                st.markdown(create_strength_meter(
                    party_2_strength,
                    party_2_name,
                    party_2_reasoning
                ), unsafe_allow_html=True)
            
            # Display causal links
            causal_links = evidence.get('causal_link', [])
            if causal_links:
                st.markdown("**Causal Links:**")
                for link in causal_links:
                    try:
                        linked_to = link.get('linked_to', 'Unknown')
                        reasoning = link.get('reasoning', 'No reasoning provided')
                        position = link.get('position', 'Unknown')
                        st.markdown(f"- Links to {linked_to}: {reasoning} ({position})")
                    except Exception as e:
                        st.warning(f"⚠️ Error displaying causal link: {e}")
                        st.json(link)
            
            st.divider()
            
    except Exception as e:
        st.error(f"Error displaying evidence: {e}")
        st.info("Raw evidence data:")
        st.json(evidence)

def display_case_summary(annotation: Dict[str, Any]) -> None:
    """Display case summary background information at the top of the interface."""
    case_summary = annotation.get('case_summary', '')
    
    if case_summary:
        st.markdown(f"""
        <div style="background-color: #f0f8ff; padding: 20px; border-radius: 10px; border-left: 5px solid #4CAF50; margin-bottom: 20px;">
            <strong>{case_summary}</strong>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()

def display_case_info(case: Dict[str, Any]) -> None:
    """Display case information."""
    st.markdown(f"""
    <div class="case-header">
        {case['title']} ({case['slug']})
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h5>Parties</h5>
            <p><strong>Petitioner:</strong> {case['first_party']}</p>
            <p><strong>Respondent:</strong> {case['second_party']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h5>Case Details</h5>
            <p><strong>Year:</strong> {case['year']}</p>
            <p><strong>Path:</strong> {case['path']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h5>Question</h5>
            <p>{case['question']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Display facts
    with st.expander("Case Facts", expanded=False):
        st.markdown(case['facts'], unsafe_allow_html=True)
    
    # Display conclusion
    with st.expander("Case Conclusion", expanded=False):
        st.markdown(case['conclusion'], unsafe_allow_html=True)

def display_evidence_summary(evidence: List[Dict[str, Any]]) -> None:
    """Display evidence summary table."""
    evidence_summary_data = []
    for ev in evidence:
        try:
            # Safely get evidence fields with defaults
            ev_id = ev.get('id', f'ev_{len(evidence_summary_data) + 1}')
            description = ev.get('description', 'No description available')
            strength_1 = ev.get('strength_for_party_1', {}).get('strength', 0.0)
            strength_2 = ev.get('strength_for_party_2', {}).get('strength', 0.0)
            causal_links = ev.get('causal_link', [])
            
            evidence_summary_data.append({
                'ID': ev_id,
                'Description': description[:100] + "..." if len(description) > 100 else description,
                'Party 1 Strength': strength_1,
                'Party 2 Strength': strength_2,
                'Causal Links': len(causal_links)
            })
        except Exception as e:
            st.warning(f"⚠️ Skipping improperly formatted evidence item: {e}")
            continue
    
    if evidence_summary_data:
        evidence_summary = pd.DataFrame(evidence_summary_data)
        st.dataframe(evidence_summary, use_container_width=True)
        return True
    else:
        st.warning("⚠️ No properly formatted evidence found to display")
        return False

def display_annotation_metrics(annotation: Dict[str, Any]) -> None:
    """Display annotation metadata metrics."""
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            "Evidence Count",
            annotation.get('evidence_count', 0)
        )
    
    with col2:
        status = "✅ Success" if annotation.get('success', False) else "❌ Failed"
        st.metric("Status", status)
    
    with col3:
        st.metric(
            "Prompt Chars",
            f"{annotation.get('prompt_chars', 0):,}"
        )
    
    with col4:
        st.metric(
            "Response Chars",
            f"{annotation.get('raw_response_chars', 0):,}"
        )
    
    with col5:
        source_file = os.path.basename(annotation.get('_source_file', 'Unknown'))
        st.metric("Source File", source_file)

def display_validation_statistics(total_validated: int, 
                                quality_counts: Dict[str, int], 
                                source_counts: Dict[str, int]) -> None:
    """Display validation statistics in sidebar."""
    st.sidebar.header("📊 Validation Statistics")
    st.sidebar.metric("Total Validated", total_validated)
    
    if quality_counts:
        st.sidebar.subheader("Quality Distribution")
        for quality, count in quality_counts.items():
            if quality != "Unknown":
                st.sidebar.metric(quality, count)
    
    if source_counts:
        st.sidebar.subheader("Source File Distribution")
        for source, count in source_counts.items():
            st.sidebar.metric(source, count)

def display_file_breakdown(file_counts: Dict[str, int]) -> None:
    """Display file breakdown information."""
    st.info("📊 File breakdown:")
    for file_path, count in file_counts.items():
        filename = os.path.basename(file_path)
        st.write(f"  • {filename}: {count} annotations")

def display_debug_info(annotations: List[Dict[str, Any]], 
                      filtered_annotations: List[Dict[str, Any]]) -> None:
    """Display debug information in sidebar."""
    if st.sidebar.checkbox("Show Debug Information", value=False):
        st.sidebar.info("Debug mode enabled")
        if annotations:
            st.sidebar.write(f"Total annotations loaded: {len(annotations)}")
            if filtered_annotations:
                st.sidebar.write(f"Filtered annotations: {len(filtered_annotations)}")
                if filtered_annotations:
                    current_ann = filtered_annotations[0]
                    st.sidebar.write(f"Current annotation keys: {list(current_ann.keys())}")
                    if 'evidence' in current_ann:
                        st.sidebar.write(f"Evidence count: {len(current_ann['evidence'])}")
                        if current_ann['evidence']:
                            first_ev = current_ann['evidence'][0]
                            st.sidebar.write(f"First evidence keys: {list(first_ev.keys())}")