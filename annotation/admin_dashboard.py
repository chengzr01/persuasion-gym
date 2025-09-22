#!/usr/bin/env python3
"""
Administrator Dashboard for Annotation Statistics and Management.

Run with: streamlit run admin_dashboard.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
import json

from statistics_manager import AnnotationStatisticsManager
from assignment_system import AnnotationAssignmentSystem

def configure_admin_page():
    """Configure Streamlit page settings for admin dashboard."""
    st.set_page_config(
        page_title="Annotation Admin Dashboard",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )

def show_overview_metrics(stats_manager):
    """Display overview metrics."""
    summary = stats_manager.get_overall_summary()

    st.markdown("## 📊 Overall Progress")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Items",
            summary['metadata']['total_items'],
            help="Total annotation items in dataset"
        )

    with col2:
        completed = summary['summary'].get('completed', 0)
        st.metric(
            "Completed",
            completed,
            delta=f"{summary['progress_percentage']['completed']:.1f}%"
        )

    with col3:
        in_progress = summary['summary'].get('in_progress', 0)
        st.metric("In Progress", in_progress)

    with col4:
        assigned = summary['summary'].get('assigned', 0)
        st.metric("Assigned", assigned)

    # Progress bar
    total = summary['metadata']['total_items']
    progress = completed / total if total > 0 else 0
    st.progress(progress, text=f"Overall Progress: {progress:.1%}")

def show_annotator_statistics(stats_manager):
    """Display annotator performance statistics."""
    st.markdown("## 👥 Annotator Statistics")

    summary = stats_manager.get_overall_summary()
    annotators = summary['summary'].get('annotators', {})

    if not annotators:
        st.info("No annotator data available yet.")
        return

    # Create DataFrame for annotators
    annotator_data = []
    for annotator_id, stats in annotators.items():
        items = stats_manager.get_items_by_annotator(annotator_id)
        completed_items = [item for item in items if item['status'] == 'completed']
        avg_quality = sum(item.get('quality_rating', 0) for item in completed_items) / max(len(completed_items), 1)

        annotator_data.append({
            'Annotator ID': annotator_id,
            'Assigned': stats.get('assigned', 0),
            'In Progress': stats.get('in_progress', 0),
            'Completed': stats.get('completed', 0),
            'Completion Rate': f"{stats.get('completed', 0) / max(stats.get('assigned', 1), 1) * 100:.1f}%",
            'Avg Quality': f"{avg_quality:.1f}",
            'Last Activity': stats.get('last_activity', 'N/A')
        })

    df = pd.DataFrame(annotator_data)

    # Display table
    st.dataframe(df, use_container_width=True)

    # Charts
    col1, col2 = st.columns(2)

    with col1:
        # Completion by annotator
        fig = px.bar(
            df,
            x='Annotator ID',
            y='Completed',
            title="Completions by Annotator"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Average quality by annotator
        fig = px.bar(
            df,
            x='Annotator ID',
            y='Avg Quality',
            title="Average Quality Rating by Annotator",
            color='Avg Quality',
            color_continuous_scale='RdYlGn'
        )
        fig.update_layout(yaxis_range=[1, 7])
        st.plotly_chart(fig, use_container_width=True)

def show_quality_analysis(stats_manager):
    """Display quality analysis."""
    st.markdown("## ⭐ Quality Analysis")

    summary = stats_manager.get_overall_summary()
    quality_dist = summary['summary'].get('quality_distribution', {})

    if not quality_dist:
        st.info("No quality data available yet.")
        return

    # Quality distribution chart
    ratings = list(quality_dist.keys())
    counts = list(quality_dist.values())

    fig = go.Figure(data=[go.Bar(x=ratings, y=counts)])
    fig.update_layout(
        title="Quality Rating Distribution",
        xaxis_title="Quality Rating (1-7)",
        yaxis_title="Count"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Quality statistics
    total_ratings = sum(counts)
    if total_ratings > 0:
        weighted_sum = sum(int(rating) * count for rating, count in quality_dist.items())
        avg_quality = weighted_sum / total_ratings

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Average Quality", f"{avg_quality:.2f}")
        with col2:
            high_quality = sum(count for rating, count in quality_dist.items() if int(rating) >= 6)
            st.metric("High Quality (6-7)", f"{high_quality} ({high_quality/total_ratings*100:.1f}%)")
        with col3:
            low_quality = sum(count for rating, count in quality_dist.items() if int(rating) <= 3)
            st.metric("Low Quality (1-3)", f"{low_quality} ({low_quality/total_ratings*100:.1f}%)")

def show_item_status_table(stats_manager):
    """Display detailed item status table."""
    st.markdown("## 📋 Item Status Details")

    # Filter options
    col1, col2, col3 = st.columns(3)

    with col1:
        status_filter = st.selectbox(
            "Filter by Status:",
            ["All", "unassigned", "assigned", "in_progress", "completed"]
        )

    with col2:
        annotator_filter = st.selectbox(
            "Filter by Annotator:",
            ["All"] + list(stats_manager.statistics['summary'].get('annotators', {}).keys())
        )

    with col3:
        quality_filter = st.selectbox(
            "Filter by Quality:",
            ["All", "1", "2", "3", "4", "5", "6", "7"]
        )

    # Get items based on filters
    items = list(stats_manager.statistics['items'].values())

    if status_filter != "All":
        items = [item for item in items if item['status'] == status_filter]

    if annotator_filter != "All":
        items = [item for item in items if item.get('assigned_to') == annotator_filter]

    if quality_filter != "All":
        items = [item for item in items if str(item.get('quality_rating', '')) == quality_filter]

    # Create DataFrame
    item_data = []
    for item in items:
        item_data.append({
            'Annotation ID': item['annotation_id'][:50] + '...' if len(item['annotation_id']) > 50 else item['annotation_id'],
            'Status': item['status'],
            'Assigned To': item.get('assigned_to', 'N/A'),
            'Quality Rating': item.get('quality_rating', 'N/A'),
            'Assigned Date': item.get('assigned_timestamp', 'N/A')[:10] if item.get('assigned_timestamp') else 'N/A',
            'Completed Date': item.get('completed_timestamp', 'N/A')[:10] if item.get('completed_timestamp') else 'N/A',
            'Result File': item.get('result_file', 'N/A')
        })

    df = pd.DataFrame(item_data)

    st.markdown(f"**Showing {len(df)} items**")
    st.dataframe(df, use_container_width=True)

def show_export_options(stats_manager):
    """Display export and download options."""
    st.markdown("## 💾 Export Options")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("📊 Export Summary Report", use_container_width=True):
            report = stats_manager.export_summary_report()
            st.success("Summary report exported to results/annotation_summary_report.json")

            # Show download link
            with open("results/annotation_summary_report.json", 'r') as f:
                report_data = f.read()

            st.download_button(
                label="Download Report",
                data=report_data,
                file_name=f"annotation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )

    with col2:
        if st.button("📈 Export Statistics CSV", use_container_width=True):
            # Create CSV with annotator statistics
            summary = stats_manager.get_overall_summary()
            annotators = summary['summary'].get('annotators', {})

            csv_data = []
            for annotator_id, stats in annotators.items():
                items = stats_manager.get_items_by_annotator(annotator_id)
                completed_items = [item for item in items if item['status'] == 'completed']
                avg_quality = sum(item.get('quality_rating', 0) for item in completed_items) / max(len(completed_items), 1)

                csv_data.append({
                    'annotator_id': annotator_id,
                    'assigned': stats.get('assigned', 0),
                    'in_progress': stats.get('in_progress', 0),
                    'completed': stats.get('completed', 0),
                    'completion_rate': stats.get('completed', 0) / max(stats.get('assigned', 1), 1),
                    'average_quality': avg_quality,
                    'first_assignment': stats.get('first_assignment', ''),
                    'last_activity': stats.get('last_activity', '')
                })

            df_csv = pd.DataFrame(csv_data)
            csv_string = df_csv.to_csv(index=False)

            st.download_button(
                label="Download CSV",
                data=csv_string,
                file_name=f"annotator_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

    with col3:
        if st.button("🔄 Refresh Statistics", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

def show_individual_results_browser():
    """Browse individual annotation results."""
    st.markdown("## 📁 Individual Results Browser")

    results_dir = "results/individual_results"
    if not os.path.exists(results_dir):
        st.info("No individual results found yet.")
        return

    # List result files
    result_files = [f for f in os.listdir(results_dir) if f.endswith('.json')]
    result_files.sort(reverse=True)  # Most recent first

    if not result_files:
        st.info("No result files found.")
        return

    st.markdown(f"**Found {len(result_files)} result files**")

    # File selector
    selected_file = st.selectbox("Select result file:", result_files)

    if selected_file:
        file_path = os.path.join(results_dir, selected_file)

        with open(file_path, 'r') as f:
            result_data = json.load(f)

        # Display metadata
        st.markdown("### 📋 Metadata")
        metadata = result_data.get('metadata', {})

        col1, col2 = st.columns(2)
        with col1:
            st.info(f"**Annotator:** {metadata.get('annotator_id', 'N/A')}")
            st.info(f"**Annotation ID:** {metadata.get('annotation_id', 'N/A')}")
            st.info(f"**Completion Code:** {metadata.get('completion_code', 'N/A')}")

        with col2:
            st.info(f"**Assigned:** {metadata.get('assigned_timestamp', 'N/A')}")
            st.info(f"**Completed:** {metadata.get('completed_timestamp', 'N/A')}")
            st.info(f"**Quality Rating:** {result_data.get('statistics', {}).get('overall_quality', 'N/A')}")

        # Display validation results
        st.markdown("### ✅ Validation Results")
        validation = result_data.get('validation_results', {})
        st.json(validation)

        # Download option
        st.download_button(
            label="Download Result File",
            data=json.dumps(result_data, indent=2),
            file_name=selected_file,
            mime="application/json"
        )

def main():
    """Main admin dashboard function."""
    configure_admin_page()

    st.markdown('<h1 style="text-align: center; color: #1f77b4;">📊 Annotation Admin Dashboard</h1>', unsafe_allow_html=True)

    # Initialize statistics manager
    stats_manager = AnnotationStatisticsManager()

    # Sidebar navigation
    st.sidebar.markdown("## 📊 Dashboard Navigation")

    page = st.sidebar.radio(
        "Select View:",
        ["Overview", "Annotators", "Quality Analysis", "Item Details", "Results Browser", "Export Options"]
    )

    # Display selected page
    if page == "Overview":
        show_overview_metrics(stats_manager)
    elif page == "Annotators":
        show_annotator_statistics(stats_manager)
    elif page == "Quality Analysis":
        show_quality_analysis(stats_manager)
    elif page == "Item Details":
        show_item_status_table(stats_manager)
    elif page == "Results Browser":
        show_individual_results_browser()
    elif page == "Export Options":
        show_export_options(stats_manager)

    # Footer
    st.markdown("---")
    st.markdown("**Admin Dashboard** | Last Updated: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

if __name__ == "__main__":
    main()