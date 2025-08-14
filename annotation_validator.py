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
    
    # Add nodes with error handling
    for ev in evidence:
        try:
            # Safely get evidence fields with defaults
            ev_id = ev.get('id', f'ev_{len(G.nodes) + 1}')
            if not ev_id:
                ev_id = f'ev_{len(G.nodes) + 1}'
            
            # Calculate disagreement (difference in strength between parties)
            strength_1 = ev.get('strength_for_party_1', {}).get('strength', 0.0)
            strength_2 = ev.get('strength_for_party_2', {}).get('strength', 0.0)
            disagreement = abs(strength_1 - strength_2)
            
            # Determine if node should be flagged (high disagreement or other criteria)
            flagged = disagreement > 0.5  # You can adjust this threshold
            
            description = ev.get('description', 'No description')
            if description and len(description) > 50:
                description = description[:50] + "..."
            
            G.add_node(ev_id, 
                       disagreement=disagreement,
                       flagged=flagged,
                       description=description,
                       strength_1=strength_1,
                       strength_2=strength_2)
        except Exception as e:
            st.warning(f"⚠️ Skipping evidence item due to error: {e}")
            continue
    
    # Add edges based on causal links
    for ev in evidence:
        try:
            ev_id = ev.get('id', '')
            if not ev_id:
                continue
                
            causal_links = ev.get('causal_link', [])
            for link in causal_links:
                try:
                    linked_to = link.get('linked_to', '')
                    if linked_to and linked_to in G.nodes:
                        reasoning = link.get('reasoning', 'No reasoning')
                        position = link.get('position', 'Unknown')
                        G.add_edge(linked_to, ev_id, 
                                  reasoning=reasoning,
                                  position=position)
                except Exception as e:
                    st.warning(f"⚠️ Error processing causal link: {e}")
                    continue
        except Exception as e:
            st.warning(f"⚠️ Error processing evidence for causal links: {e}")
            continue
    
    if not G.nodes:
        st.warning("⚠️ No valid evidence nodes found for graph creation")
        return go.Figure()
    
    # Calculate layout
    try:
        pos = nx.spring_layout(G, k=1, iterations=50)
    except Exception as e:
        st.error(f"Error calculating graph layout: {e}")
        return go.Figure()
    
    # Prepare node traces
    node_x = []
    node_y = []
    node_text = []
    node_size = []
    node_color = []
    node_line_width = []
    node_line_color = []
    
    for node in G.nodes():
        try:
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            
            data = G.nodes[node]
            disagreement = data.get('disagreement', 0.0)
            flagged = data.get('flagged', False)
            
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
            description = data.get('description', 'No description')
            text = f"<b>{node}</b><br>Disagreement: {disagreement:.2f}<br>{description}"
            node_text.append(text)
        except Exception as e:
            st.warning(f"⚠️ Error processing node {node}: {e}")
            continue
    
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
        try:
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            
            edge_data = G.edges[edge]
            reasoning = edge_data.get('reasoning', 'No reasoning')
            position = edge_data.get('position', 'Unknown')
            text = f"{edge[0]} → {edge[1]}<br>Reasoning: {reasoning}<br>Position: {position}"
            edge_text.append(text)
        except Exception as e:
            st.warning(f"⚠️ Error processing edge {edge}: {e}")
            continue
    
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
        
        # File source selection
        file_source_option = st.radio(
            "Choose data source:",
            ["Use Local Files", "Upload Files", "Use File Paths"]
        )
        
        if file_source_option == "Use Local Files":
            # Check for available local files
            available_files = []
            if os.path.exists("old_bailey_progress.jsonl"):
                available_files.append("old_bailey_progress.jsonl")
            if os.path.exists("processing_progress.jsonl"):
                available_files.append("processing_progress.jsonl")
            
            if available_files:
                st.info(f"📁 Found local files: {', '.join(available_files)}")
                
                # Allow user to select which files to use
                selected_files = st.multiselect(
                    "Select files to load:",
                    available_files,
                    default=available_files,
                    help="Choose which progress files to include"
                )
                
                if selected_files:
                    file_paths = selected_files
                else:
                    file_paths = []
            else:
                st.warning("⚠️ No local progress files found")
                file_paths = []
                
        elif file_source_option == "Upload Files":
            uploaded_files = st.file_uploader(
                "Upload progress files",
                type=['jsonl', 'json'],
                accept_multiple_files=True,
                help="Upload one or more annotation files"
            )
            if uploaded_files:
                # Save uploaded files temporarily
                file_paths = []
                for i, uploaded_file in enumerate(uploaded_files):
                    temp_path = f"temp_annotations_{i}.jsonl"
                    with open(temp_path, "w") as f:
                        f.write(uploaded_file.getvalue().decode())
                    file_paths.append(temp_path)
            else:
                file_paths = []
                
        else:  # Use File Paths
            st.info("Enter file paths (one per line):")
            file_path_input = st.text_area(
                "File paths:",
                value="old_bailey_progress.jsonl\nprocessing_progress.jsonl",
                help="Enter file paths, one per line"
            )
            file_paths = [path.strip() for path in file_path_input.split('\n') if path.strip()]
        
        if file_paths:
            # Validate that files exist
            existing_files = [path for path in file_paths if os.path.exists(path)]
            if existing_files:
                annotations = load_annotations(existing_files)
                
                if annotations:
                    st.success(f"✅ Loaded {len(annotations)} total annotations from {len(existing_files)} files")
                    
                    # Show file breakdown
                    file_counts = {}
                    for ann in annotations:
                        source = ann.get('_source_file', 'Unknown')
                        file_counts[source] = file_counts.get(source, 0) + 1
                    
                    st.info("📊 File breakdown:")
                    for file_path, count in file_counts.items():
                        filename = os.path.basename(file_path)
                        st.write(f"  • {filename}: {count} annotations")
                    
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
                    
                    # Source file filter
                    source_files = list(set([ann.get('_source_file', 'Unknown') for ann in annotations]))
                    source_files.insert(0, "All")
                    selected_source = st.selectbox(
                        "Filter by Source File:",
                        source_files,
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
                           (selected_source == "All" or ann.get('_source_file') == selected_source) and \
                           (selected_status == "All" or 
                            (selected_status == "Success" and ann.get('success', False)) or
                            (selected_status == "Failed" and not ann.get('success', False))) and \
                           ann.get('evidence_count', 0) >= min_evidence:
                            filtered_annotations.append(ann)
                    
                    st.info(f"📊 Showing {len(filtered_annotations)} filtered annotations")
                    
                else:
                    st.error("❌ No annotations found in selected files")
            else:
                st.error("❌ None of the specified files exist")
        else:
            if file_source_option == "Use Local Files":
                st.info("👆 Please select files to load")
            elif file_source_option == "Upload Files":
                st.info("👆 Please upload one or more files")
            else:
                st.info("👆 Please enter valid file paths")
    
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
        annotation_id = f"{annotation.get('case_slug', 'unknown')}_{annotation.get('timestamp', 0)}"
        
        # Check if this annotation has been validated before
        existing_validation = st.session_state.validation_results.get(annotation_id, {})
        
        # Display annotation metadata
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
        
        # Display case information
        if 'case' in annotation:
            display_case_info(annotation['case'])
        
        # Display evidence
        if 'evidence' in annotation and annotation['evidence']:
            st.header("📋 Evidence Analysis")
            
            # Debug evidence structure if there are issues
            try:
                # Evidence summary - with error handling for missing fields
                evidence_summary_data = []
                for ev in annotation['evidence']:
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
                    
                    # Detailed evidence view
                    st.subheader("Detailed Evidence Review")
                    
                    for evidence in annotation['evidence']:
                        try:
                            display_evidence(evidence)
                        except Exception as e:
                            st.error(f"Error displaying evidence: {e}")
                            st.json(evidence)  # Show raw data for debugging
                else:
                    st.warning("⚠️ No properly formatted evidence found to display")
                    # Show debug information
                    debug_evidence_structure(annotation['evidence'])
                    
            except Exception as e:
                st.error(f"Error processing evidence: {e}")
                st.info("Raw evidence data:")
                st.json(annotation.get('evidence', []))
                # Show debug information
                debug_evidence_structure(annotation.get('evidence', []))
        
        # Display causal graph
        try:
            if 'evidence' in annotation and annotation['evidence']:
                display_causal_graph(annotation['evidence'])
        except Exception as e:
            st.error(f"Error creating causal graph: {e}")
            st.info("Raw evidence data:")
            st.json(annotation.get('evidence', []))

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
                    'source_file': annotation.get('_source_file', 'Unknown'),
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
                    <strong>Source File:</strong> {os.path.basename(annotation.get('_source_file', 'Unknown'))}<br>
                    <strong>Quality:</strong> {overall_quality}<br>
                    <strong>Issues Found:</strong> {len(issues_found)}<br>
                    <strong>Timestamp:</strong> {validation_data['timestamp']}
                </div>
                """, unsafe_allow_html=True)
        
        # Raw data view
        with st.expander("🔍 Raw Annotation Data"):
            st.json(annotation)
    
    else:
        if not file_paths:
            st.info("👆 Please select files to begin validating annotations")
        elif not any(os.path.exists(path) for path in file_paths):
            st.warning("⚠️ None of the specified files exist. Please check the file paths.")
        elif not annotations:
            st.error("❌ No annotations found in the selected files.")
        else:
            st.info("🔍 No annotations match the current filters. Try adjusting the filter criteria.")
    
    # Footer with validation statistics
    if st.session_state.validation_results:
        st.sidebar.header("📊 Validation Statistics")
        total_validated = len(st.session_state.validation_results)
        quality_counts = {}
        source_counts = {}
        for validation in st.session_state.validation_results.values():
            quality = validation.get('overall_quality', 'Unknown')
            quality_counts[quality] = quality_counts.get(quality, 0) + 1
            
            source = validation.get('source_file', 'Unknown')
            if source != 'Unknown':
                source_name = os.path.basename(source)
                source_counts[source_name] = source_counts.get(source_name, 0) + 1
        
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
    
    # Debug section
    st.sidebar.header("🐛 Debug Options")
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

if __name__ == "__main__":
    main()
