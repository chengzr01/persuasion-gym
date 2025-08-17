"""
Legacy compatibility for sim_mc.py - redirects to binned_simulation.py

This file maintains backwards compatibility while delegating to the new modular structure.
"""

# Import the main function from the new module
from runners.binned_simulation import main

if __name__ == "__main__":
    main()