"""
Legacy compatibility for pred_csv.py - redirects to prediction_processor.py

This file maintains backwards compatibility while delegating to the new modular structure.
"""

# Import the main function from the new module
from analysis.prediction_processor import main

if __name__ == "__main__":
    main()