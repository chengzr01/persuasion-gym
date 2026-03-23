#!/usr/bin/env python
"""Test script to verify quality comments collection."""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    from analyze_annotations import AnnotationAnalyzer

    print("Creating analyzer...")
    analyzer = AnnotationAnalyzer()

    print(f"Loaded {len(analyzer.results)} results")

    print("\nCollecting quality comments...")
    df_comments = analyzer.collect_quality_comments()

    print(f"Collected {len(df_comments)} comments")
    print("\nFirst few rows:")
    print(df_comments[['annotator_id', 'overall_quality', 'validation_notes']].head())

    print("\nQuality score distribution:")
    print(df_comments['overall_quality'].value_counts().sort_index())

    print("\nSample validation notes:")
    for idx, row in df_comments.head(3).iterrows():
        print(f"\nCase: {row['case_id']}")
        print(f"Quality: {row['overall_quality']}")
        print(f"Notes: {row['validation_notes']}")

    print("\n✅ Test successful!")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
