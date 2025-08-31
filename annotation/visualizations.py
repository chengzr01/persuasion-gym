"""
Visualization components for the Annotation Validator.
"""

import streamlit as st
import plotly.graph_objects as go
import networkx as nx
from typing import Dict, List, Any
try:
    from .config import DISAGREEMENT_THRESHOLD, GRAPH_HEIGHT
except ImportError:
    from config import DISAGREEMENT_THRESHOLD, GRAPH_HEIGHT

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
            flagged = disagreement > DISAGREEMENT_THRESHOLD
            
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
                       height=GRAPH_HEIGHT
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
        flagged_count = sum(1 for ev in evidence if abs(ev['strength_for_party_1']['strength'] - ev['strength_for_party_2']['strength']) > DISAGREEMENT_THRESHOLD)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Evidence", len(evidence))
        with col2:
            st.metric("Average Disagreement", f"{sum(disagreements)/len(disagreements):.2f}")
        with col3:
            st.metric("Flagged Evidence", flagged_count)