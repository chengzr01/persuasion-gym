"""
Configuration and styling for the Annotation Validator Interface.
"""

import streamlit as st

def configure_page():
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="Annotation Validator",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded"
    )

def apply_custom_styles():
    """Apply custom CSS styling to the Streamlit app."""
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

# Application constants
VALIDATION_FILE = "validation_results.json"
TEMP_FILE_PREFIX = "temp_annotations_"

# Filter options
STATUS_OPTIONS = ["All", "Success", "Failed"]
QUALITY_OPTIONS = ["", "Excellent", "Good", "Fair", "Poor"]
ISSUE_OPTIONS = [
    "Incorrect evidence strength",
    "Missing causal links", 
    "Poor reasoning",
    "Factual errors",
    "Incomplete analysis",
    "Other"
]

# Graph settings
DISAGREEMENT_THRESHOLD = 0.5
GRAPH_HEIGHT = 600