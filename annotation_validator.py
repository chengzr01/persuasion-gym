#!/usr/bin/env python3
"""
Annotation Validator Interface

A beautiful Streamlit interface for validating annotations from processing_progress.jsonl files.
"""

import json
import streamlit as st
import pandas as pd
from typing import Dict, List, Any, Optional
from datetime import datetime
import os
import uuid
import plotly.graph_objects as go
import plotly.express as px
import networkx as nx
from collections import defaultdict

# Page configuration
st.set_page_config(
    page_title="Annotation Validator",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .case-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-bottom: 1rem;
        padding: 0.5rem;
        background-color: #ecf0f1;
        border-radius: 0.5rem;
    }
    .evidence-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .strength-meter {
        background-color: #e9ecef;
        border-radius: 0.25rem;
        padding: 0.25rem;
        margin: 0.5rem 0;
    }
    .strength-fill {
        height: 0.5rem;
        border-radius: 0.25rem;
        transition: width 0.3s ease;
    }
    .party-1 {
        background-color: #2ecc71;
    }
    .party-2 {
        background-color: #e74c3c;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    .status-success {
        color: #27ae60;
        font-weight: bold;
    }
    .status-error {
        color: #e74c3c;
        font-weight: bold;
    }
    .validation-saved {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_annotations(file_path: str) -> List[Dict[str, Any]]:
    """Load annotations from JSONL file."""
    annotations = []
    try:
        with open(file_path, 'r') as f:
            for line in f:
                if line.strip():
                    annotations.append(json.loads(line))
        return annotations
    except Exception as e:
        st.error(f"Error loading annotations: {e}")
        return []

def load_validation_results() -> Dict[str, Any]:
    """Load existing validation results."""
    validation_file = "validation_results.json"
    if os.path.exists(validation_file):
        try:
            with open(validation_file, 'r') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_validation_results(validation_data: Dict[str, Any]) -> None:
    """Save validation results to file."""
    validation_file = "validation_results.json"
    try:
        with open(validation_file, 'w') as f:
            json.dump(validation_data, f, indent=2)
    except Exception as e:
        st.error(f"Error saving validation results: {e}")

def format_timestamp(timestamp: float) -> str:
    """Format timestamp to readable date."""
    return datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')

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

def display_evidence(evidence: Dict[str, Any]) -> None:
    """Display a single evidence item."""
    with st.container():
        st.markdown(f"""
        <div class="evidence-card">
            <h4>Evidence {evidence['id']}</h4>
            <p><strong>Description:</strong> {evidence['description']}</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Party 1 Strength**")
            st.markdown(create_strength_meter(
                evidence['strength_for_party_1']['strength'],
                evidence['strength_for_party_1']['party'],
                evidence['strength_for_party_1']['reasoning']
            ), unsafe_allow_html=True)
        
        with col2:
            st.markdown("**Party 2 Strength**")
            st.markdown(create_strength_meter(
                evidence['strength_for_party_2']['strength'],
                evidence['strength_for_party_2']['party'],
                evidence['strength_for_party_2']['reasoning']
            ), unsafe_allow_html=True)
        
        # Display causal links
        if evidence.get('causal_link'):
            st.markdown("**Causal Links:**")
            for link in evidence['causal_link']:
                st.markdown(f"- Links to {link['linked_to']}: {link['reasoning']} ({link['position']})")
        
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

def create_causal_dependency_graph(evidence: List[Dict[str, Any]]) -> go.Figure:
    """Create a causal dependency graph visualization."""
    
    # Create a directed graph
    G = nx.DiGraph()
    
    # Add nodes
    for ev in evidence:
        ev_id = ev['id']
        # Calculate disagreement (difference in strength between parties)
        strength_1 = ev['strength_for_party_1']['strength']
        strength_2 = ev['strength_for_party_2']['strength']
        disagreement = abs(strength_1 - strength_2)
        
        # Determine if node should be flagged (high disagreement or other criteria)
        flagged = disagreement > 0.5  # You can adjust this threshold
        
        G.add_node(ev_id, 
                   disagreement=disagreement,
                   flagged=flagged,
                   description=ev['description'][:50] + "..." if len(ev['description']) > 50 else ev['description'],
                   strength_1=strength_1,
                   strength_2=strength_2)
    
    # Add edges based on causal links
    for ev in evidence:
        ev_id = ev['id']
        for link in ev.get('causal_link', []):
            linked_to = link['linked_to']
            if linked_to in G.nodes:
                G.add_edge(linked_to, ev_id, 
                          reasoning=link['reasoning'],
                          position=link['position'])
    
    # Calculate layout
    pos = nx.spring_layout(G, k=1, iterations=50)
    
    # Prepare node traces
    node_x = []
    node_y = []
    node_text = []
    node_size = []
    node_color = []
    node_line_width = []
    node_line_color = []
    
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        data = G.nodes[node]
        disagreement = data['disagreement']
        flagged = data['flagged']
        
        # Node size scales with disagreement
        size = 10 + disagreement * 30
        node_size.append(size)
        
        # Node color based on disagreement
        color = f'rgba(255, {int(255 * (1 - disagreement))}, {int(255 * (1 - disagreement))}, 0.8)'
        node_color.append(color)
        
        # Bold outline for flagged nodes
        line_width = 3 if flagged else 1
        line_color = 'rgba(0, 0, 0, 0.8)' if flagged else 'rgba(0, 0, 0, 0.3)'
        node_line_width.append(line_width)
        node_line_color.append(line_color)
        
        # Node text
        text = f"<b>{node}</b><br>Disagreement: {disagreement:.2f}<br>{data['description']}"
        node_text.append(text)
    
    # Create node trace
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers+text',
        hoverinfo='text',
        text=[node for node in G.nodes()],
        textposition="middle center",
        textfont=dict(size=10, color='white'),
        marker=dict(
            size=node_size,
            color=node_color,
            line=dict(width=node_line_width, color=node_line_color),
            showscale=False
        ),
        hovertext=node_text
    )
    
    # Prepare edge traces
    edge_x = []
    edge_y = []
    edge_text = []
    
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        
        edge_data = G.edges[edge]
        text = f"{edge[0]} → {edge[1]}<br>Reasoning: {edge_data['reasoning']}<br>Position: {edge_data['position']}"
        edge_text.append(text)
    
    # Create edge trace
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=1, color='rgba(0, 0, 0, 0.3)'),
        hoverinfo='text',
        hovertext=edge_text,
        mode='lines'
    )
    
    # Create the figure
    fig = go.Figure(data=[edge_trace, node_trace],
                   layout=go.Layout(
                       title='<b>Causal Dependency Graph</b><br><sub>Arrows go from prerequisite evidence → dependent evidence<br>Node size scales with |Δ| (disagreement)<br>Bold outline = flagged</sub>',
                       showlegend=False,
                       hovermode='closest',
                       margin=dict(b=20,l=5,r=5,t=40),
                       xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                       yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                       plot_bgcolor='white',
                       height=600
                   ))
    
    return fig

def display_causal_graph(evidence: List[Dict[str, Any]]) -> None:
    """Display the causal dependency graph."""
    if not evidence:
        st.warning("No evidence available to create causal graph")
        return
    
    st.subheader("🔗 Causal Dependency Graph")
    
    # Create the graph
    fig = create_causal_dependency_graph(evidence)
    
    # Display the graph
    st.plotly_chart(fig, use_container_width=True)
    
    # Add legend and explanation
    with st.expander("📊 Graph Legend & Information"):
        st.markdown("""
        **Graph Elements:**
        - **Nodes**: Represent individual evidence items
        - **Node Size**: Scales with disagreement (|Δ|) between party strengths
        - **Node Color**: Redder = higher disagreement, greener = lower disagreement
        - **Bold Outline**: Indicates flagged evidence (high disagreement or other criteria)
        - **Arrows**: Show causal dependencies (prerequisite → dependent evidence)
        
        **Interpretation:**
        - Larger nodes indicate evidence with high disagreement between parties
        - Bold outlines highlight evidence that may need special attention
        - Arrows show how evidence items relate to each other
        - Isolated nodes have no causal dependencies
        """)
        
        # Show statistics
        disagreements = [abs(ev['strength_for_party_1']['strength'] - ev['strength_for_party_2']['strength']) for ev in evidence]
        flagged_count = sum(1 for ev in evidence if abs(ev['strength_for_party_1']['strength'] - ev['strength_for_party_2']['strength']) > 0.5)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Evidence", len(evidence))
        with col2:
            st.metric("Average Disagreement", f"{sum(disagreements)/len(disagreements):.2f}")
        with col3:
            st.metric("Flagged Evidence", flagged_count)

def main():
    st.markdown('<h1 class="main-header">🔍 Annotation Validator</h1>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'validation_results' not in st.session_state:
        st.session_state.validation_results = load_validation_results()
    
    # Initialize variables
    filtered_annotations = []
    annotations = []
    
    # Sidebar for file selection and filters
    with st.sidebar:
        st.header("📁 Data Source")
        
        # File upload or path input
        file_option = st.radio(
            "Choose input method:",
            ["Upload File", "Use File Path"]
        )
        
        if file_option == "Upload File":
            uploaded_file = st.file_uploader(
                "Upload processing_progress.jsonl",
                type=['jsonl', 'json'],
                help="Upload your annotation file"
            )
            if uploaded_file:
                # Save uploaded file temporarily
                with open("temp_annotations.jsonl", "w") as f:
                    f.write(uploaded_file.getvalue().decode())
                file_path = "temp_annotations.jsonl"
            else:
                file_path = None
        else:
            file_path = st.text_input(
                "Enter file path:",
                value="processing_progress.jsonl",
                help="Path to your processing_progress.jsonl file"
            )
        
        if file_path and os.path.exists(file_path):
            annotations = load_annotations(file_path)
            
            if annotations:
                st.success(f"✅ Loaded {len(annotations)} annotations")
                
                # Filters
                st.header("🔍 Filters")
                
                # Case filter
                case_slugs = [ann.get('case_slug', 'Unknown') for ann in annotations]
                unique_case_slugs = list(set(case_slugs))  # Remove duplicates
                unique_case_slugs.insert(0, "All")  # Add "All" option at the beginning
                
                selected_case = st.selectbox(
                    "Select Case:",
                    unique_case_slugs,
                    index=0
                )
                
                # Status filter
                status_options = ["All", "Success", "Failed"]
                selected_status = st.selectbox(
                    "Filter by Status:",
                    status_options,
                    index=0
                )
                
                # Evidence count filter
                max_evidence = max([ann.get('evidence_count', 0) for ann in annotations]) if annotations else 0
                min_evidence = st.slider(
                    "Minimum Evidence Count:",
                    min_value=0,
                    max_value=max_evidence,
                    value=0
                )
                
                # Apply filters
                filtered_annotations = []
                for ann in annotations:
                    if (ann.get('case_slug') == selected_case or selected_case == 'All') and \
                       (selected_status == "All" or 
                        (selected_status == "Success" and ann.get('success', False)) or
                        (selected_status == "Failed" and not ann.get('success', False))) and \
                       ann.get('evidence_count', 0) >= min_evidence:
                        filtered_annotations.append(ann)
                
                st.info(f"📊 Showing {len(filtered_annotations)} filtered annotations")
                
            else:
                st.error("❌ No annotations found in file")
        else:
            if file_path:
                st.warning("⚠️ Please provide a valid file path or upload a file")
            else:
                st.info("👆 Please upload a file or specify a file path to begin")
    
    # Main content area
    if filtered_annotations:
        # Display selected annotation
        if len(filtered_annotations) > 1:
            annotation_index = st.selectbox(
                "Select Annotation to Review:",
                range(len(filtered_annotations)),
                format_func=lambda x: f"{filtered_annotations[x].get('case_slug', 'Unknown')} - {format_timestamp(filtered_annotations[x].get('timestamp', 0))}"
            )
        else:
            annotation_index = 0
        
        annotation = filtered_annotations[annotation_index]
        annotation_id = f"{annotation.get('case_slug', 'unknown')}_{annotation.get('timestamp', 0)}"
        
        # Check if this annotation has been validated before
        existing_validation = st.session_state.validation_results.get(annotation_id, {})
        
        # Display annotation metadata
        col1, col2, col3, col4 = st.columns(4)
        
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
        
        # Display case information
        if 'case' in annotation:
            display_case_info(annotation['case'])
        
        # Display evidence
        if 'evidence' in annotation and annotation['evidence']:
            st.header("📋 Evidence Analysis")
            
            # Evidence summary
            evidence_summary = pd.DataFrame([
                {
                    'ID': ev['id'],
                    'Description': ev['description'][:100] + "..." if len(ev['description']) > 100 else ev['description'],
                    'Party 1 Strength': ev['strength_for_party_1']['strength'],
                    'Party 2 Strength': ev['strength_for_party_2']['strength'],
                    'Causal Links': len(ev.get('causal_link', []))
                }
                for ev in annotation['evidence']
            ])
            
            st.dataframe(evidence_summary, use_container_width=True)
            
            # Detailed evidence view
            st.subheader("Detailed Evidence Review")
            
            for evidence in annotation['evidence']:
                display_evidence(evidence)
        
        # Display causal graph
        display_causal_graph(annotation['evidence'])

        # Validation interface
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
                ["", "Excellent", "Good", "Fair", "Poor"],
                index=["", "Excellent", "Good", "Fair", "Poor"].index(existing_validation.get('overall_quality', "")),
                help="Rate the overall quality of this annotation"
            )
            
            issues_found = st.multiselect(
                "Issues Found:",
                ["Incorrect evidence strength", "Missing causal links", "Poor reasoning", "Factual errors", "Incomplete analysis", "Other"],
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
                validation_data = {
                    'annotation_id': annotation_id,
                    'case_slug': annotation.get('case_slug'),
                    'timestamp': datetime.now().isoformat(),
                    'overall_quality': overall_quality,
                    'issues_found': issues_found,
                    'validation_notes': validation_notes,
                    'validator': st.session_state.get('validator_name', 'Anonymous')
                }
                
                st.session_state.validation_results[annotation_id] = validation_data
                save_validation_results(st.session_state.validation_results)
                
                st.markdown(f"""
                <div class="validation-saved">
                    ✅ Validation saved successfully!<br>
                    <strong>Annotation ID:</strong> {annotation_id}<br>
                    <strong>Quality:</strong> {overall_quality}<br>
                    <strong>Issues Found:</strong> {len(issues_found)}<br>
                    <strong>Timestamp:</strong> {validation_data['timestamp']}
                </div>
                """, unsafe_allow_html=True)
        
        # Raw data view
        with st.expander("🔍 Raw Annotation Data"):
            st.json(annotation)
    
    else:
        if not file_path:
            st.info("👆 Please select a file and apply filters to start validating annotations")
        elif not os.path.exists(file_path):
            st.warning("⚠️ The specified file does not exist. Please check the file path.")
        elif not annotations:
            st.error("❌ No annotations found in the file.")
        else:
            st.info("🔍 No annotations match the current filters. Try adjusting the filter criteria.")
    
    # Footer with validation statistics
    if st.session_state.validation_results:
        st.sidebar.header("📊 Validation Statistics")
        total_validated = len(st.session_state.validation_results)
        quality_counts = {}
        for validation in st.session_state.validation_results.values():
            quality = validation.get('overall_quality', 'Unknown')
            quality_counts[quality] = quality_counts.get(quality, 0) + 1
        
        st.sidebar.metric("Total Validated", total_validated)
        
        if quality_counts:
            st.sidebar.subheader("Quality Distribution")
            for quality, count in quality_counts.items():
                if quality != "Unknown":
                    st.sidebar.metric(quality, count)

if __name__ == "__main__":
    main()
