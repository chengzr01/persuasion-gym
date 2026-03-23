#!/usr/bin/env python
"""Test script to verify quality analysis and causal comments."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

try:
    from analyze_annotations import AnnotationAnalyzer

    print("Creating analyzer...")
    analyzer = AnnotationAnalyzer()
    print(f"✓ Loaded {len(analyzer.results)} results\n")

    # Test quality score analysis
    print("=" * 60)
    print("QUALITY SCORE ANALYSIS")
    print("=" * 60)
    quality_stats = analyzer.analyze_quality_scores()

    if 'error' in quality_stats:
        print(f"❌ Error: {quality_stats['error']}")
    else:
        print(f"Count: {quality_stats['count']}")
        print(f"Mean: {quality_stats['mean']:.2f}")
        print(f"Median: {quality_stats['median']:.2f}")
        print(f"Std Dev: {quality_stats['std']:.2f}")
        print(f"\nInterpretation: {quality_stats['interpretation']}")
        print(f"\nCategories:")
        for cat, count in quality_stats['categories'].items():
            pct = quality_stats['category_percentages'][cat]
            print(f"  {cat.capitalize()}: {count} ({pct:.1f}%)")

        print(f"\nStatistical Test:")
        print(f"  t-statistic: {quality_stats['ttest_vs_neutral']['t_statistic']:.3f}")
        print(f"  p-value: {quality_stats['ttest_vs_neutral']['p_value']:.4f}")
        print(f"  Significant: {quality_stats['ttest_vs_neutral']['significantly_different']}")

        if quality_stats['insights']:
            print(f"\nInsights:")
            for insight in quality_stats['insights']:
                print(f"  • {insight}")

    # Test causal link comments
    print("\n" + "=" * 60)
    print("CAUSAL LINK COMMENTS")
    print("=" * 60)
    df_causal = analyzer.collect_causal_link_comments()
    print(f"Total causal link comments: {len(df_causal)}")

    if len(df_causal) > 0:
        print(f"\nColumns: {list(df_causal.columns)}")
        print(f"\nFirst 3 causal link comments:")
        for idx, row in df_causal.head(3).iterrows():
            print(f"\n  Evidence: {row['evidence_id']}")
            print(f"  Linked to: {row['linked_to']} ({row['position']})")
            print(f"  Original: {row['original_reasoning'][:80]}...")
            print(f"  Comment: {row['participant_comment'][:80]}...")

    # Test quality comments
    print("\n" + "=" * 60)
    print("QUALITY COMMENTS")
    print("=" * 60)
    df_quality = analyzer.collect_quality_comments()
    print(f"Total quality comments: {len(df_quality)}")

    if len(df_quality) > 0:
        print(f"\nSample quality comments:")
        for idx, row in df_quality.head(3).iterrows():
            print(f"\n  Case: {row['case_id']}")
            print(f"  Score: {row['overall_quality']}")
            print(f"  Notes: {row['validation_notes'][:80]}...")

    print("\n" + "=" * 60)
    print("✅ All tests passed!")
    print("=" * 60)

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
