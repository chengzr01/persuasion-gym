# Annotation Validator Interface

A modular Streamlit interface for validating annotations from processing progress files.

## Quick Start

```bash
# Activate environment
conda activate gym

# Run the interface
streamlit run annotation/app.py
```

## File Structure

- `app.py` - Streamlit entry point
- `main.py` - Main application logic  
- `config.py` - Configuration and styling
- `data_utils.py` - Data loading and filtering
- `validation.py` - Validation persistence
- `components.py` - Display components
- `visualizations.py` - Graph visualizations

## Usage

1. Select data source (local files, upload, or file paths)
2. Apply filters to focus on specific cases
3. Review evidence and causal dependency graphs
4. Validate annotations and save results