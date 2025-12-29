#!/bin/bash

# Annotation Analysis Runner Script
# This script runs the annotation analysis and generates all outputs

set -e

# Change to script directory
cd "$(dirname "$0")"

echo "=========================================="
echo "Annotation Analysis Pipeline"
echo "=========================================="
echo ""

# Create output directory
OUTPUT_DIR="output"
mkdir -p "$OUTPUT_DIR"

echo "Step 1: Running complete analysis..."
python analyze_annotations.py \
    --results-dir ../results/individual_results \
    --output-dir "$OUTPUT_DIR" \
    --all

echo ""
echo "=========================================="
echo "Analysis Complete!"
echo "=========================================="
echo ""
echo "Results saved to: $OUTPUT_DIR/"
echo ""
echo "Generated files:"
echo "  - $OUTPUT_DIR/annotation_analysis_report.txt (Summary report)"
echo "  - $OUTPUT_DIR/plots/ (Visualizations)"
echo "  - $OUTPUT_DIR/data/ (Detailed CSV and JSON data)"
echo ""
