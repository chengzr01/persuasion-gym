"""
Legacy compatibility for count_reverse_updates.py - redirects to reverse_update_analyzer.py

This file maintains backwards compatibility while delegating to the new modular structure.
"""

# Import the main function from the new module
from analysis.reverse_update_analyzer import main

if __name__ == "__main__":
    main()