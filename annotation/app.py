#!/usr/bin/env python3
"""
Streamlit entry point for the Annotation Validator Interface.

Run with: streamlit run annotation/app.py
"""

import sys
import os

# Add the parent directory to Python path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

try:
    from annotation.main import main
except ImportError:
    from main import main

if __name__ == "__main__":
    main()