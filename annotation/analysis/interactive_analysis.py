"""
Interactive Annotation Analysis Dashboard

This script provides an interactive Streamlit dashboard for exploring
annotation results and comparing original vs adjusted annotations.
"""

import streamlit as st
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from typing import List, Dict, Any
from analyze_annotations import AnnotationAnalyzer


def load_analyzer():
    """Load the annotation analyzer with caching."""
    return AnnotationAnalyzer(results_dir="results/individual_results")


def display_overview_stats(analyzer: AnnotationAnalyzer):
    """Display overview statistics."""
    st.header("Overview Statistics")

    stats = analyzer.get_adjustment_statistics()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Annotations", stats['total_annotations'])

    with col2:
        st.metric("Total Evidence Items", stats['total_evidence_items'])

    with col3:
        st.metric("Total Adjustments", stats['total_adjustments'])

    with col4:
        if stats['adjustment_rates']:
            avg_rate = np.mean(stats['adjustment_rates'])
            st.metric("Avg Adjustment Rate", f"{avg_rate:.1%}")


def plot_strength_comparison_interactive(df_strengths: pd.DataFrame):
    """Create interactive scatter plot for strength comparisons."""
    st.subheader("Original vs Adjusted Strength Comparison")

    party = st.selectbox("Select Party", ['Party 1 (Prosecution)', 'Party 2 (Defense)'])

    party_data = df_strengths[df_strengths['party'] == party]

    # Create scatter plot with plotly
    fig = go.Figure()

    # Unchanged points
    unchanged = party_data[~party_data['was_adjusted']]
    fig.add_trace(go.Scatter(
        x=unchanged['original_strength'],
        y=unchanged['adjusted_strength'],
        mode='markers',
        name='Unchanged',
        marker=dict(color='lightgray', size=8, opacity=0.5),
        text=unchanged['evidence_id'],
        hovertemplate='<b>%{text}</b><br>Original: %{x:.2f}<br>Adjusted: %{y:.2f}<extra></extra>'
    ))

    # Adjusted points
    adjusted = party_data[party_data['was_adjusted']]
    fig.add_trace(go.Scatter(
        x=adjusted['original_strength'],
        y=adjusted['adjusted_strength'],
        mode='markers',
        name='Adjusted',
        marker=dict(color='blue', size=10, opacity=0.7),
        text=adjusted['evidence_id'],
        hovertemplate='<b>%{text}</b><br>Original: %{x:.2f}<br>Adjusted: %{y:.2f}<br>Delta: %{customdata:.2f}<extra></extra>',
        customdata=adjusted['delta']
    ))

    # Reference line
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='No Change Line',
        line=dict(color='red', dash='dash')
    ))

    fig.update_layout(
        title=f'{party}: Original vs Adjusted Strengths',
        xaxis_title='Original Strength',
        yaxis_title='Adjusted Strength',
        width=800,
        height=600,
        hovermode='closest'
    )

    fig.update_xaxes(range=[-0.05, 1.05])
    fig.update_yaxes(range=[-0.05, 1.05])

    st.plotly_chart(fig, use_container_width=True)


def plot_delta_distribution(stats: Dict[str, Any]):
    """Plot distribution of strength deltas."""
    st.subheader("Strength Change Distribution")

    party_key = st.selectbox(
        "Select Party",
        ['party_1', 'party_2'],
        format_func=lambda x: 'Party 1 (Prosecution)' if x == 'party_1' else 'Party 2 (Defense)'
    )

    if stats['strength_deltas'][party_key]:
        deltas = stats['strength_deltas'][party_key]

        fig = go.Figure()

        fig.add_trace(go.Histogram(
            x=deltas,
            nbinsx=40,
            name='Delta Distribution',
            marker_color='skyblue',
            opacity=0.7
        ))

        # Add vertical lines for mean and zero
        fig.add_vline(x=0, line_dash="dash", line_color="red",
                     annotation_text="No Change", annotation_position="top")
        fig.add_vline(x=np.mean(deltas), line_dash="dash", line_color="green",
                     annotation_text=f"Mean: {np.mean(deltas):.3f}",
                     annotation_position="top")

        fig.update_layout(
            title='Distribution of Strength Changes (Adjusted - Original)',
            xaxis_title='Delta',
            yaxis_title='Frequency',
            width=800,
            height=500
        )

        st.plotly_chart(fig, use_container_width=True)

        # Summary statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Mean Delta", f"{np.mean(deltas):.3f}")
        with col2:
            st.metric("Median Delta", f"{np.median(deltas):.3f}")
        with col3:
            st.metric("Std Dev", f"{np.std(deltas):.3f}")


def display_annotator_details(analyzer: AnnotationAnalyzer):
    """Display per-annotator statistics."""
    st.header("Annotator Statistics")

    df_annotators = analyzer.get_annotator_statistics()

    # Summary metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Annotators", df_annotators['annotator_id'].nunique())

    with col2:
        annotations_per_annotator = df_annotators.groupby('annotator_id').size()
        st.metric("Avg Annotations/Annotator", f"{annotations_per_annotator.mean():.1f}")

    with col3:
        if df_annotators['time_spent_minutes'].notna().any():
            st.metric("Avg Time (minutes)", f"{df_annotators['time_spent_minutes'].mean():.1f}")

    # Annotator table
    st.subheader("Annotator Details")

    annotator_summary = df_annotators.groupby('annotator_id').agg({
        'case_id': 'count',
        'evidence_count': 'sum',
        'adjustments_made': 'sum',
        'adjustment_rate': 'mean',
        'time_spent_minutes': 'mean'
    }).reset_index()

    annotator_summary.columns = [
        'Annotator ID', 'Cases Annotated', 'Total Evidence',
        'Total Adjustments', 'Avg Adjustment Rate', 'Avg Time (min)'
    ]

    st.dataframe(annotator_summary, use_container_width=True)


def display_case_details(analyzer: AnnotationAnalyzer):
    """Display details for individual cases."""
    st.header("Case-Level Analysis")

    # Get all cases
    cases = {}
    for result in analyzer.results:
        case_id = result.get('validation_results', {}).get('case_slug', 'unknown')
        if case_id not in cases:
            cases[case_id] = []
        cases[case_id].append(result)

    case_id = st.selectbox("Select Case", sorted(cases.keys()))

    if case_id and case_id in cases:
        case_results = cases[case_id]

        st.subheader(f"Case: {case_id}")

        # Display case summary
        if case_results:
            summary = case_results[0].get('validation_results', {}).get('case_summary', '')
            st.write("**Case Summary:**")
            st.write(summary)

            # Display evidence with original and adjusted annotations
            st.write("**Evidence and Adjustments:**")

            for result in case_results:
                annotator_id = result.get('metadata', {}).get('annotator_id', 'unknown')
                st.write(f"*Annotator: {annotator_id}*")

                adjustments = result.get('validation_results', {}).get('adjustments', [])

                for adj in adjustments:
                    evidence_id = adj.get('id')
                    description = adj.get('description', '')

                    with st.expander(f"**{evidence_id}** - {description[:100]}..."):
                        st.write("**Full Description:**")
                        st.write(description)

                        # Strength comparison
                        original = adj.get('original_strengths', {})
                        adjusted = adj.get('adjusted_strengths', {})

                        col1, col2 = st.columns(2)

                        with col1:
                            st.write("**Original Strengths:**")
                            st.write(f"- Party 1: {original.get('party_1', 0):.2f}")
                            st.write(f"- Party 2: {original.get('party_2', 0):.2f}")

                        with col2:
                            st.write("**Adjusted Strengths:**")
                            st.write(f"- Party 1: {adjusted.get('party_1', 0):.2f}")
                            st.write(f"- Party 2: {adjusted.get('party_2', 0):.2f}")

                        # Comment
                        comment = adj.get('comment', '')
                        if comment:
                            st.write("**Comment:**")
                            st.info(comment)

                        # Causal links
                        original_links = adj.get('original_causal_links', [])
                        if original_links:
                            st.write("**Causal Links:**")
                            for link in original_links:
                                st.write(f"- {link['position']} {link['linked_to']}: {link['reasoning']}")

                        causal_comments = adj.get('causal_links_comments', {})
                        if causal_comments:
                            st.write("**Causal Link Comments:**")
                            for key, comment in causal_comments.items():
                                st.write(f"- {key}: {comment}")


def display_heatmap_comparison(df_strengths: pd.DataFrame):
    """Display heatmap comparing original vs adjusted strengths."""
    st.subheader("Strength Adjustment Heatmap")

    party = st.selectbox(
        "Select Party for Heatmap",
        ['Party 1 (Prosecution)', 'Party 2 (Defense)'],
        key='heatmap_party'
    )

    party_data = df_strengths[df_strengths['party'] == party]

    # Create bins for heatmap
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    labels = ['0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '0.8-1.0']

    party_data['original_bin'] = pd.cut(party_data['original_strength'],
                                        bins=bins, labels=labels, include_lowest=True)
    party_data['adjusted_bin'] = pd.cut(party_data['adjusted_strength'],
                                        bins=bins, labels=labels, include_lowest=True)

    # Create contingency table
    contingency = pd.crosstab(party_data['original_bin'],
                              party_data['adjusted_bin'],
                              normalize='index') * 100

    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=contingency.values,
        x=contingency.columns,
        y=contingency.index,
        colorscale='Blues',
        text=contingency.values.round(1),
        texttemplate='%{text}%',
        textfont={"size": 10},
        colorbar=dict(title="Percentage")
    ))

    fig.update_layout(
        title=f'{party}: Original vs Adjusted Strength Bins',
        xaxis_title='Adjusted Strength Bin',
        yaxis_title='Original Strength Bin',
        width=700,
        height=600
    )

    st.plotly_chart(fig, use_container_width=True)


def main():
    """Main Streamlit app."""
    st.set_page_config(page_title="Annotation Analysis", layout="wide")

    st.title("Annotation Analysis Dashboard")
    st.write("Interactive analysis of human annotations on evidence strength and causal links")

    # Load analyzer
    try:
        analyzer = load_analyzer()
    except Exception as e:
        st.error(f"Error loading annotation data: {e}")
        return

    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Analysis",
        ["Overview", "Strength Comparison", "Delta Analysis",
         "Annotator Statistics", "Case Details", "Heatmap"]
    )

    # Display selected page
    if page == "Overview":
        display_overview_stats(analyzer)

        st.header("Adjustment Statistics")
        stats = analyzer.get_adjustment_statistics()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Strength Adjustments")
            st.write(f"Total: {stats['strength_adjustments']['total']}")
            st.write(f"- Party 1 Only: {stats['strength_adjustments']['party_1_only']}")
            st.write(f"- Party 2 Only: {stats['strength_adjustments']['party_2_only']}")
            st.write(f"- Both Parties: {stats['strength_adjustments']['both_parties']}")

        with col2:
            st.subheader("Comments")
            st.write(f"Evidence with Comments: {stats['evidence_with_comments']}")
            st.write(f"Causal Link Comments: {stats['causal_link_comments']}")

        # Quality scores
        if stats['quality_scores']:
            st.subheader("Quality Scores")
            fig = go.Figure(data=[go.Histogram(x=stats['quality_scores'], nbinsx=10)])
            fig.update_layout(
                title="Distribution of Quality Scores",
                xaxis_title="Quality Score",
                yaxis_title="Frequency"
            )
            st.plotly_chart(fig, use_container_width=True)

    elif page == "Strength Comparison":
        df_strengths = analyzer.analyze_strength_relationships()
        plot_strength_comparison_interactive(df_strengths)

    elif page == "Delta Analysis":
        stats = analyzer.get_adjustment_statistics()
        plot_delta_distribution(stats)

    elif page == "Annotator Statistics":
        display_annotator_details(analyzer)

    elif page == "Case Details":
        display_case_details(analyzer)

    elif page == "Heatmap":
        df_strengths = analyzer.analyze_strength_relationships()
        display_heatmap_comparison(df_strengths)


if __name__ == "__main__":
    main()
