"""
Legacy compatibility for sim_split.py - redirects to adaptive_simulation.py

This file maintains backwards compatibility while delegating to the new modular structure.
"""

# Import the main function from the new module
from runners.adaptive_simulation import main

if __name__ == "__main__":
    main()