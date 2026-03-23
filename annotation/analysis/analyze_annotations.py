"""
Annotation Analysis Script

This script analyzes the results of human annotations on evidence strength
and causal links, comparing them against the original AI-generated annotations.
"""

import json
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde


class AnnotationAnalyzer:
    """Analyze annotation results and adjustments."""

    def __init__(self, results_dir: str = "../results/individual_results"):
        """
        Initialize the analyzer.

        Args:
            results_dir: Directory containing individual annotation result files (relative to script location)
        """
        # Get the directory where this script is located
        script_dir = Path(__file__).parent
        self.results_dir = (script_dir / results_dir).resolve()
        self.results = []
        self.load_results()

    def load_results(self):
        """Load all annotation result files."""
        if not self.results_dir.exists():
            raise FileNotFoundError(f"Results directory not found: {self.results_dir}")

        json_files = list(self.results_dir.glob("*.json"))
        print(f"Found {len(json_files)} annotation result files")

        for filepath in json_files:
            try:
                with open(filepath, 'r') as f:
                    data = json.load(f)
                    self.results.append(data)
            except Exception as e:
                print(f"Error loading {filepath}: {e}")

        print(f"Successfully loaded {len(self.results)} annotation results")

    def get_adjustment_statistics(self) -> Dict[str, Any]:
        """
        Calculate statistics about participant adjustments.

        Returns:
            Dictionary containing adjustment statistics
        """
        stats_dict = {
            'total_annotations': len(self.results),
            'total_evidence_items': 0,
            'total_adjustments': 0,
            'strength_adjustments': {
                'party_1_only': 0,
                'party_2_only': 0,
                'both_parties': 0,
                'total': 0
            },
            'causal_link_comments': 0,
            'evidence_with_comments': 0,
            'adjustment_rates': [],
            'strength_deltas': {
                'party_1': [],
                'party_2': []
            },
            'quality_scores': []
        }

        for result in self.results:
            validation = result.get('validation_results', {})
            adjustments = validation.get('adjustments', [])
            original_count = validation.get('original_evidence_count', 0)
            adjustment_count = validation.get('adjustments_count', 0)
            quality_score = result.get('statistics', {}).get('overall_quality')

            stats_dict['total_evidence_items'] += original_count
            stats_dict['total_adjustments'] += adjustment_count

            if original_count > 0:
                stats_dict['adjustment_rates'].append(adjustment_count / original_count)

            if quality_score:
                try:
                    stats_dict['quality_scores'].append(float(quality_score))
                except (ValueError, TypeError):
                    pass

            # Analyze individual adjustments
            for adj in adjustments:
                original = adj.get('original_strengths', {})
                adjusted = adj.get('adjusted_strengths', {})

                party_1_changed = original.get('party_1') != adjusted.get('party_1')
                party_2_changed = original.get('party_2') != adjusted.get('party_2')

                if party_1_changed and party_2_changed:
                    stats_dict['strength_adjustments']['both_parties'] += 1
                elif party_1_changed:
                    stats_dict['strength_adjustments']['party_1_only'] += 1
                elif party_2_changed:
                    stats_dict['strength_adjustments']['party_2_only'] += 1

                if party_1_changed or party_2_changed:
                    stats_dict['strength_adjustments']['total'] += 1

                # Calculate deltas
                if party_1_changed:
                    delta = adjusted.get('party_1', 0) - original.get('party_1', 0)
                    stats_dict['strength_deltas']['party_1'].append(delta)

                if party_2_changed:
                    delta = adjusted.get('party_2', 0) - original.get('party_2', 0)
                    stats_dict['strength_deltas']['party_2'].append(delta)

                # Check for comments
                if adj.get('comment'):
                    stats_dict['evidence_with_comments'] += 1

                if adj.get('causal_links_comments'):
                    stats_dict['causal_link_comments'] += len(adj['causal_links_comments'])

        return stats_dict

    def analyze_strength_relationships(self) -> pd.DataFrame:
        """
        Analyze relationships between original and adjusted strength values.

        Returns:
            DataFrame with original vs adjusted strengths
        """
        data = []

        for result in self.results:
            validation = result.get('validation_results', {})
            adjustments = validation.get('adjustments', [])
            annotator_id = result.get('metadata', {}).get('annotator_id', 'unknown')
            case_id = validation.get('case_slug', 'unknown')

            for adj in adjustments:
                evidence_id = adj.get('id')
                original = adj.get('original_strengths', {})
                adjusted = adj.get('adjusted_strengths', {})

                # Party 1 (Prosecution)
                data.append({
                    'annotator_id': annotator_id,
                    'case_id': case_id,
                    'evidence_id': evidence_id,
                    'party': 'Party 1 (Prosecution)',
                    'original_strength': original.get('party_1', 0),
                    'adjusted_strength': adjusted.get('party_1', 0),
                    'delta': adjusted.get('party_1', 0) - original.get('party_1', 0),
                    'was_adjusted': original.get('party_1') != adjusted.get('party_1'),
                    'comment': adj.get('comment', '')
                })

                # Party 2 (Defense)
                data.append({
                    'annotator_id': annotator_id,
                    'case_id': case_id,
                    'evidence_id': evidence_id,
                    'party': 'Party 2 (Defense)',
                    'original_strength': original.get('party_2', 0),
                    'adjusted_strength': adjusted.get('party_2', 0),
                    'delta': adjusted.get('party_2', 0) - original.get('party_2', 0),
                    'was_adjusted': original.get('party_2') != adjusted.get('party_2'),
                    'comment': adj.get('comment', '')
                })

        return pd.DataFrame(data)

    def analyze_causal_links(self) -> Dict[str, Any]:
        """
        Analyze causal link adjustments and comments.

        Returns:
            Dictionary with causal link analysis
        """
        causal_stats = {
            'total_evidence_with_causal_links': 0,
            'evidence_with_causal_comments': 0,
            'causal_link_agreement_rate': [],
            'total_causal_links': 0,
            'causal_links_by_evidence': []
        }

        for result in self.results:
            validation = result.get('validation_results', {})
            adjustments = validation.get('adjustments', [])

            for adj in adjustments:
                original_links = adj.get('original_causal_links', [])
                causal_comments = adj.get('causal_links_comments', {})

                if original_links:
                    causal_stats['total_evidence_with_causal_links'] += 1
                    causal_stats['total_causal_links'] += len(original_links)
                    causal_stats['causal_links_by_evidence'].append(len(original_links))

                if causal_comments:
                    causal_stats['evidence_with_causal_comments'] += 1

        return causal_stats

    def get_annotator_statistics(self) -> pd.DataFrame:
        """
        Get per-annotator statistics.

        Returns:
            DataFrame with annotator-level statistics
        """
        annotator_data = []

        for result in self.results:
            metadata = result.get('metadata', {})
            validation = result.get('validation_results', {})
            stats = result.get('statistics', {})

            annotator_id = metadata.get('annotator_id', 'unknown')

            # Calculate time spent
            assigned = metadata.get('assigned_timestamp')
            completed = metadata.get('completed_timestamp')
            time_spent = None
            if assigned and completed:
                from datetime import datetime
                try:
                    t1 = datetime.fromisoformat(assigned.replace('Z', '+00:00'))
                    t2 = datetime.fromisoformat(completed.replace('Z', '+00:00'))
                    time_spent = (t2 - t1).total_seconds() / 60  # minutes
                except:
                    pass

            evidence_count = stats.get('evidence_count', 0)
            adjustments_made = stats.get('adjustments_made', 0)
            adjustment_rate = adjustments_made / evidence_count if evidence_count > 0 else 0

            annotator_data.append({
                'annotator_id': annotator_id,
                'case_id': validation.get('case_slug', 'unknown'),
                'evidence_count': evidence_count,
                'adjustments_made': adjustments_made,
                'adjustment_rate': adjustment_rate,
                'overall_quality': stats.get('overall_quality'),
                'time_spent_minutes': time_spent
            })

        return pd.DataFrame(annotator_data)

    def collect_quality_comments(self) -> pd.DataFrame:
        """
        Collect all quality scores and validation notes from participants.

        Returns:
            DataFrame with annotator comments and quality scores
        """
        comments_data = []

        for result in self.results:
            metadata = result.get('metadata', {})
            validation = result.get('validation_results', {})

            annotator_id = metadata.get('annotator_id', 'unknown')
            case_id = validation.get('case_slug', 'unknown')
            case_summary = validation.get('case_summary', '')

            overall_quality = validation.get('overall_quality', '')
            validation_notes = validation.get('validation_notes', '')
            validator = validation.get('validator', 'Anonymous')
            timestamp = validation.get('timestamp', metadata.get('completed_timestamp', ''))

            comments_data.append({
                'annotator_id': annotator_id,
                'validator': validator,
                'case_id': case_id,
                'case_summary': case_summary,
                'overall_quality': overall_quality,
                'validation_notes': validation_notes,
                'timestamp': timestamp
            })

        return pd.DataFrame(comments_data)

    def collect_causal_link_comments(self) -> pd.DataFrame:
        """
        Collect all causal link comments from participants.

        Returns:
            DataFrame with causal link comments for each evidence item
        """
        causal_comments_data = []

        for result in self.results:
            metadata = result.get('metadata', {})
            validation = result.get('validation_results', {})
            adjustments = validation.get('adjustments', [])

            annotator_id = metadata.get('annotator_id', 'unknown')
            case_id = validation.get('case_slug', 'unknown')

            for adj in adjustments:
                evidence_id = adj.get('id')
                evidence_desc = adj.get('description', '')
                causal_comments = adj.get('causal_links_comments', {})
                original_links = adj.get('original_causal_links', [])

                # If there are causal link comments
                if causal_comments:
                    for link_key, comment in causal_comments.items():
                        # Parse link_key (e.g., "ev3_before" -> linked_to="ev3", position="before")
                        parts = link_key.rsplit('_', 1)
                        linked_to = parts[0] if len(parts) > 1 else link_key
                        position = parts[1] if len(parts) > 1 else ''

                        # Find the original link reasoning if it exists
                        original_reasoning = ''
                        for orig_link in original_links:
                            if orig_link.get('linked_to') == linked_to and orig_link.get('position') == position:
                                original_reasoning = orig_link.get('reasoning', '')
                                break

                        causal_comments_data.append({
                            'annotator_id': annotator_id,
                            'case_id': case_id,
                            'evidence_id': evidence_id,
                            'evidence_description': evidence_desc[:100] + '...' if len(evidence_desc) > 100 else evidence_desc,
                            'linked_to': linked_to,
                            'position': position,
                            'original_reasoning': original_reasoning,
                            'participant_comment': comment
                        })

        return pd.DataFrame(causal_comments_data)

    def analyze_quality_scores(self) -> Dict[str, Any]:
        """
        Perform statistical analysis on quality scores.

        Returns:
            Dictionary with quality score statistics and interpretation
        """
        df_comments = self.collect_quality_comments()

        # Convert quality scores to numeric, filtering out non-numeric values
        quality_scores = pd.to_numeric(df_comments['overall_quality'], errors='coerce').dropna()

        if len(quality_scores) == 0:
            return {
                'error': 'No valid quality scores found',
                'count': 0
            }

        # Basic statistics
        stats_dict = {
            'count': len(quality_scores),
            'mean': float(quality_scores.mean()),
            'median': float(quality_scores.median()),
            'std': float(quality_scores.std()),
            'min': float(quality_scores.min()),
            'max': float(quality_scores.max()),
            'q25': float(quality_scores.quantile(0.25)),
            'q75': float(quality_scores.quantile(0.75)),
            'iqr': float(quality_scores.quantile(0.75) - quality_scores.quantile(0.25))
        }

        # Distribution counts
        stats_dict['distribution'] = quality_scores.value_counts().sort_index().to_dict()

        # Categorization
        stats_dict['categories'] = {
            'poor': int((quality_scores < 4).sum()),  # 1-3
            'fair': int(((quality_scores >= 4) & (quality_scores < 6)).sum()),  # 4-5
            'good': int(((quality_scores >= 6) & (quality_scores < 8)).sum()),  # 6-7
            'excellent': int((quality_scores >= 8).sum())  # 8-10
        }

        # Percentage in each category
        stats_dict['category_percentages'] = {
            'poor': float((quality_scores < 4).sum() / len(quality_scores) * 100),
            'fair': float(((quality_scores >= 4) & (quality_scores < 6)).sum() / len(quality_scores) * 100),
            'good': float(((quality_scores >= 6) & (quality_scores < 8)).sum() / len(quality_scores) * 100),
            'excellent': float((quality_scores >= 8).sum() / len(quality_scores) * 100)
        }

        # Statistical tests
        # One-sample t-test against neutral score (4)
        from scipy import stats as scipy_stats
        t_stat, p_value = scipy_stats.ttest_1samp(quality_scores, 4.0)
        stats_dict['ttest_vs_neutral'] = {
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'significantly_different': bool(p_value < 0.05)
        }

        # Confidence interval for mean
        confidence_level = 0.95
        n = len(quality_scores)
        se = quality_scores.std() / np.sqrt(n)
        margin = se * scipy_stats.t.ppf((1 + confidence_level) / 2, n - 1)
        stats_dict['confidence_interval_95'] = {
            'lower': float(quality_scores.mean() - margin),
            'upper': float(quality_scores.mean() + margin)
        }

        # Interpretation (with 4 as neutral)
        mean_score = stats_dict['mean']
        if mean_score >= 7:
            interpretation = "Excellent: Annotations are of high quality"
        elif mean_score >= 5:
            interpretation = "Good: Annotations are generally acceptable"
        elif mean_score >= 4:
            interpretation = "Neutral: Annotations meet baseline expectations"
        else:
            interpretation = "Below Neutral: Annotations have quality concerns"

        stats_dict['interpretation'] = interpretation

        # Additional insights
        stats_dict['insights'] = []

        if stats_dict['category_percentages']['excellent'] > 50:
            stats_dict['insights'].append("Over 50% of annotations rated as excellent (8+)")
        elif stats_dict['category_percentages']['poor'] > 25:
            stats_dict['insights'].append("Over 25% of annotations rated as poor (<4) - requires attention")

        if stats_dict['std'] > 2:
            stats_dict['insights'].append("High variability in quality scores - inconsistent annotation quality")
        elif stats_dict['std'] < 1:
            stats_dict['insights'].append("Low variability - consistent annotation quality")

        if stats_dict['ttest_vs_neutral']['significantly_different']:
            if mean_score > 4.0:
                stats_dict['insights'].append(f"Quality scores are significantly above neutral baseline of 4 (p<0.05)")
            else:
                stats_dict['insights'].append(f"Quality scores are significantly below neutral baseline of 4 (p<0.05)")

        return stats_dict

    def generate_summary_report(self, output_file: str = "annotation_analysis_report.txt"):
        """
        Generate a comprehensive text summary report.

        Args:
            output_file: Path to output file
        """
        stats = self.get_adjustment_statistics()
        df_strengths = self.analyze_strength_relationships()
        causal_stats = self.analyze_causal_links()
        df_annotators = self.get_annotator_statistics()

        with open(output_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("ANNOTATION ANALYSIS REPORT\n")
            f.write("=" * 80 + "\n\n")

            # Overview
            f.write("OVERVIEW\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Annotations: {stats['total_annotations']}\n")
            f.write(f"Total Evidence Items: {stats['total_evidence_items']}\n")
            f.write(f"Total Adjustments Made: {stats['total_adjustments']}\n")
            f.write(f"Average Adjustment Rate: {np.mean(stats['adjustment_rates']):.2%}\n")
            f.write(f"Median Adjustment Rate: {np.median(stats['adjustment_rates']):.2%}\n\n")

            # Quality scores with statistical analysis
            quality_analysis = self.analyze_quality_scores()
            if 'error' not in quality_analysis:
                f.write("QUALITY SCORE ANALYSIS\n")
                f.write("-" * 80 + "\n")
                f.write(f"Total Scores: {quality_analysis['count']}\n")
                f.write(f"Mean: {quality_analysis['mean']:.2f}\n")
                f.write(f"Median: {quality_analysis['median']:.2f}\n")
                f.write(f"Std Dev: {quality_analysis['std']:.2f}\n")
                f.write(f"Range: {quality_analysis['min']:.0f} - {quality_analysis['max']:.0f}\n")
                f.write(f"IQR: {quality_analysis['iqr']:.2f}\n")
                f.write(f"95% Confidence Interval: [{quality_analysis['confidence_interval_95']['lower']:.2f}, "
                       f"{quality_analysis['confidence_interval_95']['upper']:.2f}]\n\n")

                f.write("Quality Categories:\n")
                f.write(f"  Poor (1-3): {quality_analysis['categories']['poor']} "
                       f"({quality_analysis['category_percentages']['poor']:.1f}%)\n")
                f.write(f"  Fair (4-5): {quality_analysis['categories']['fair']} "
                       f"({quality_analysis['category_percentages']['fair']:.1f}%)\n")
                f.write(f"  Good (6-7): {quality_analysis['categories']['good']} "
                       f"({quality_analysis['category_percentages']['good']:.1f}%)\n")
                f.write(f"  Excellent (8-10): {quality_analysis['categories']['excellent']} "
                       f"({quality_analysis['category_percentages']['excellent']:.1f}%)\n\n")

                f.write(f"Statistical Test (vs neutral baseline of 4):\n")
                f.write(f"  t-statistic: {quality_analysis['ttest_vs_neutral']['t_statistic']:.3f}\n")
                f.write(f"  p-value: {quality_analysis['ttest_vs_neutral']['p_value']:.4f}\n")
                f.write(f"  Significantly different: {quality_analysis['ttest_vs_neutral']['significantly_different']}\n\n")

                f.write(f"INTERPRETATION: {quality_analysis['interpretation']}\n\n")

                if quality_analysis['insights']:
                    f.write("Key Insights:\n")
                    for insight in quality_analysis['insights']:
                        f.write(f"  • {insight}\n")
                    f.write("\n")

            # Strength adjustments
            f.write("STRENGTH ADJUSTMENTS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Strength Adjustments: {stats['strength_adjustments']['total']}\n")
            f.write(f"  - Party 1 Only: {stats['strength_adjustments']['party_1_only']}\n")
            f.write(f"  - Party 2 Only: {stats['strength_adjustments']['party_2_only']}\n")
            f.write(f"  - Both Parties: {stats['strength_adjustments']['both_parties']}\n")
            f.write(f"Evidence with Comments: {stats['evidence_with_comments']}\n")
            f.write(f"Causal Link Comments: {stats['causal_link_comments']}\n\n")

            # Strength deltas
            f.write("STRENGTH CHANGES (DELTAS)\n")
            f.write("-" * 80 + "\n")
            if stats['strength_deltas']['party_1']:
                f.write(f"Party 1 (Prosecution):\n")
                f.write(f"  Mean Delta: {np.mean(stats['strength_deltas']['party_1']):.3f}\n")
                f.write(f"  Median Delta: {np.median(stats['strength_deltas']['party_1']):.3f}\n")
                f.write(f"  Std Dev: {np.std(stats['strength_deltas']['party_1']):.3f}\n\n")

            if stats['strength_deltas']['party_2']:
                f.write(f"Party 2 (Defense):\n")
                f.write(f"  Mean Delta: {np.mean(stats['strength_deltas']['party_2']):.3f}\n")
                f.write(f"  Median Delta: {np.median(stats['strength_deltas']['party_2']):.3f}\n")
                f.write(f"  Std Dev: {np.std(stats['strength_deltas']['party_2']):.3f}\n\n")

            # Causal links
            f.write("CAUSAL LINK ANALYSIS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Evidence Items with Causal Links: {causal_stats['total_evidence_with_causal_links']}\n")
            f.write(f"Evidence with Causal Comments: {causal_stats['evidence_with_causal_comments']}\n")
            f.write(f"Total Causal Links: {causal_stats['total_causal_links']}\n")
            if causal_stats['causal_links_by_evidence']:
                f.write(f"Avg Causal Links per Evidence: "
                       f"{np.mean(causal_stats['causal_links_by_evidence']):.2f}\n\n")

            # Regression analysis
            f.write("REGRESSION ANALYSIS\n")
            f.write("-" * 80 + "\n")
            for party in ['Party 1 (Prosecution)', 'Party 2 (Defense)']:
                party_data = df_strengths[df_strengths['party'] == party]
                if len(party_data) > 1:
                    X = party_data['original_strength'].values
                    y = party_data['adjusted_strength'].values

                    # Linear regression: y = mx + b
                    coeffs = np.polyfit(X, y, 1)
                    m, b = coeffs[0], coeffs[1]

                    # Calculate R²
                    y_pred = m * X + b
                    ss_res = np.sum((y - y_pred) ** 2)
                    ss_tot = np.sum((y - np.mean(y)) ** 2)
                    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

                    f.write(f"{party}:\n")
                    f.write(f"  Regression: y = {m:.3f}x + {b:.3f}\n")
                    f.write(f"  R²: {r2:.3f}\n")

                    # Pearson correlation
                    from scipy import stats as scipy_stats
                    corr = scipy_stats.pearsonr(party_data['original_strength'],
                                               party_data['adjusted_strength'])
                    f.write(f"  Pearson r: {corr[0]:.3f} (p={corr[1]:.4f})\n\n")
            f.write("\n")

            # Annotator statistics
            f.write("ANNOTATOR STATISTICS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Annotators: {df_annotators['annotator_id'].nunique()}\n")
            f.write(f"Annotations per Annotator:\n")
            f.write(f"  Mean: {df_annotators.groupby('annotator_id').size().mean():.2f}\n")
            f.write(f"  Median: {df_annotators.groupby('annotator_id').size().median():.0f}\n")

            if df_annotators['time_spent_minutes'].notna().any():
                f.write(f"\nTime Spent (minutes):\n")
                f.write(f"  Mean: {df_annotators['time_spent_minutes'].mean():.2f}\n")
                f.write(f"  Median: {df_annotators['time_spent_minutes'].median():.2f}\n")

        print(f"Summary report saved to: {output_file}")

    def create_visualizations(self, output_dir: str = "analysis_plots"):
        """
        Create visualization plots for the analysis.

        Args:
            output_dir: Directory to save plots
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        stats = self.get_adjustment_statistics()
        df_strengths = self.analyze_strength_relationships()
        df_annotators = self.get_annotator_statistics()

        sns.set_style("whitegrid")

        # 1. Adjustment rate distribution
        plt.figure(figsize=(10, 6))
        plt.hist(stats['adjustment_rates'], bins=20, edgecolor='black', alpha=0.7)
        plt.xlabel('Adjustment Rate')
        plt.ylabel('Frequency')
        plt.title('Distribution of Adjustment Rates Across Annotations')
        plt.axvline(np.mean(stats['adjustment_rates']), color='red',
                   linestyle='--', label=f"Mean: {np.mean(stats['adjustment_rates']):.2%}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path / "adjustment_rate_distribution.png", dpi=300)
        plt.close()

        # 2. Improved Scatter Plot with Density and Regression
        _, axes = plt.subplots(1, 2, figsize=(16, 6))

        for idx, party in enumerate(['Party 1 (Prosecution)', 'Party 2 (Defense)']):
            party_data = df_strengths[df_strengths['party'] == party].copy()
            ax = axes[idx]

            # Calculate point density for color mapping
            xy = np.vstack([party_data['original_strength'], party_data['adjusted_strength']])
            try:
                z = gaussian_kde(xy)(xy)
                # Normalize z for better visualization
                z = (z - z.min()) / (z.max() - z.min())
            except:
                z = np.zeros(len(party_data))

            # Create scatter plot with density-based coloring and sizing
            scatter = ax.scatter(party_data['original_strength'],
                               party_data['adjusted_strength'],
                               c=z,
                               s=50 + 200 * z,  # Size based on density (larger for denser areas)
                               cmap='viridis',
                               alpha=0.6,
                               edgecolors='black',
                               linewidth=0.5)

            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Density', fontsize=11, fontweight='bold')

            # Perform linear regression using numpy
            X = party_data['original_strength'].values
            y = party_data['adjusted_strength'].values

            # Linear regression: y = mx + b
            coeffs = np.polyfit(X, y, 1)
            m, b = coeffs[0], coeffs[1]

            # Calculate R²
            y_pred = m * X + b
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

            # Plot regression line
            x_line = np.linspace(0, 1, 100)
            y_line = m * x_line + b
            # ax.plot(x_line, y_line, 'r-', linewidth=2.5,
            #        label=f'Regression: y={m:.3f}x+{b:.3f}\n$R^2$={r2:.3f}')
            ax.plot(x_line, y_line, 'r-', linewidth=2.5,
                   label=f'y={m:.3f}x+{b:.3f}')

            # Reference line (y=x)
            ax.plot([0, 1], [0, 1], 'k--', linewidth=2, alpha=0.5)

            # Calculate Pearson correlation
            from scipy import stats as scipy_stats
            corr, _ = scipy_stats.pearsonr(party_data['original_strength'],
                                           party_data['adjusted_strength'])

            ax.set_xlabel('Original', fontsize=13, fontweight='bold')
            ax.set_ylabel('Adjusted', fontsize=13, fontweight='bold')
            title = "Prosecution" if "Prosecution" in party else "Defense"
            ax.set_title(f'{title}', fontsize=14, fontweight='bold')
            ax.legend(fontsize=10, loc='upper left')
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.05, 1.05)
            ax.set_aspect('equal')

            # Add text box with statistics
            # textstr = f'N = {len(party_data)}\nMean Δ = {party_data["delta"].mean():.3f}\nStd Δ = {party_data["delta"].std():.3f}'
            # props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
            # ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            #        verticalalignment='top', bbox=props)

        plt.tight_layout()
        plt.savefig(output_path / "strength_comparison_scatter_density.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("Created improved scatter plot with density visualization and regression")

        # 3. Delta distribution
        _, axes = plt.subplots(1, 2, figsize=(16, 6))

        for idx, (party_key, title) in enumerate([('party_1', 'Party 1 (Prosecution)'),
                                                   ('party_2', 'Party 2 (Defense)')]):
            if stats['strength_deltas'][party_key]:
                ax = axes[idx]
                deltas = stats['strength_deltas'][party_key]

                ax.hist(deltas, bins=30, edgecolor='black', alpha=0.7)
                ax.axvline(0, color='red', linestyle='--', label='No Change')
                ax.axvline(np.mean(deltas), color='green', linestyle='--',
                          label=f"Mean: {np.mean(deltas):.3f}")
                ax.set_xlabel('Strength Delta (Adjusted - Original)')
                ax.set_ylabel('Frequency')
                ax.set_title(f'{title}\nStrength Change Distribution')
                ax.legend()
                ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path / "strength_delta_distribution.png", dpi=300)
        plt.close()

        # 4. Adjustment type breakdown
        plt.figure(figsize=(10, 6))
        adjustment_types = [
            'Party 1 Only',
            'Party 2 Only',
            'Both Parties'
        ]
        adjustment_counts = [
            stats['strength_adjustments']['party_1_only'],
            stats['strength_adjustments']['party_2_only'],
            stats['strength_adjustments']['both_parties']
        ]

        plt.bar(adjustment_types, adjustment_counts, edgecolor='black', alpha=0.7)
        plt.xlabel('Adjustment Type')
        plt.ylabel('Count')
        plt.title('Breakdown of Strength Adjustments by Type')
        plt.tight_layout()
        plt.savefig(output_path / "adjustment_type_breakdown.png", dpi=300)
        plt.close()

        # 5. Quality score distribution (if available)
        if stats['quality_scores']:
            plt.figure(figsize=(10, 6))
            plt.hist(stats['quality_scores'], bins=10, edgecolor='black', alpha=0.7)
            plt.xlabel('Quality Score')
            plt.ylabel('Frequency')
            plt.title('Distribution of Annotation Quality Scores')
            plt.axvline(np.mean(stats['quality_scores']), color='red',
                       linestyle='--', label=f"Mean: {np.mean(stats['quality_scores']):.2f}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_path / "quality_score_distribution.png", dpi=300)
            plt.close()

        # 6. Time spent distribution (if available)
        if df_annotators['time_spent_minutes'].notna().any():
            plt.figure(figsize=(10, 6))
            time_data = df_annotators['time_spent_minutes'].dropna()
            plt.hist(time_data, bins=20, edgecolor='black', alpha=0.7)
            plt.xlabel('Time Spent (minutes)')
            plt.ylabel('Frequency')
            plt.title('Distribution of Time Spent on Annotations')
            plt.axvline(time_data.mean(), color='red',
                       linestyle='--', label=f"Mean: {time_data.mean():.1f} min")
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_path / "time_spent_distribution.png", dpi=300)
            plt.close()

        print(f"Visualizations saved to: {output_path}")

    def export_detailed_data(self, output_dir: str = "analysis_data"):
        """
        Export detailed data tables for further analysis.

        Args:
            output_dir: Directory to save data files
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # Export strength relationships
        df_strengths = self.analyze_strength_relationships()
        df_strengths.to_csv(output_path / "strength_relationships.csv", index=False)

        # Export annotator statistics
        df_annotators = self.get_annotator_statistics()
        df_annotators.to_csv(output_path / "annotator_statistics.csv", index=False)

        # Export quality comments and validation notes
        df_comments = self.collect_quality_comments()
        df_comments.to_csv(output_path / "quality_comments.csv", index=False)

        # Export causal link comments
        df_causal = self.collect_causal_link_comments()
        if len(df_causal) > 0:
            df_causal.to_csv(output_path / "causal_link_comments.csv", index=False)

        # Export quality score analysis
        quality_analysis = self.analyze_quality_scores()
        if 'error' not in quality_analysis:
            with open(output_path / "quality_score_analysis.json", 'w') as f:
                json.dump(quality_analysis, f, indent=2)

        # Export adjustment statistics
        stats = self.get_adjustment_statistics()
        with open(output_path / "adjustment_statistics.json", 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            stats_serializable = {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in stats.items()
                if k not in ['strength_deltas']
            }
            # Handle nested strength_deltas
            stats_serializable['strength_deltas'] = {
                'party_1': stats['strength_deltas']['party_1'],
                'party_2': stats['strength_deltas']['party_2']
            }
            json.dump(stats_serializable, f, indent=2)

        print(f"Detailed data exported to: {output_path}")
        print(f"  - strength_relationships.csv")
        print(f"  - annotator_statistics.csv")
        print(f"  - quality_comments.csv (participant quality scores and validation notes)")
        print(f"  - causal_link_comments.csv (participant comments on causal links)")
        print(f"  - quality_score_analysis.json (statistical analysis of quality scores)")
        print(f"  - adjustment_statistics.json")


def main():
    """Main function to run the analysis."""
    import argparse

    parser = argparse.ArgumentParser(description='Analyze annotation results')
    parser.add_argument('--results-dir', default='../results/individual_results',
                       help='Directory containing annotation results (relative to script location)')
    parser.add_argument('--output-dir', default='../analysis_output',
                       help='Directory for output files (relative to script location)')
    parser.add_argument('--report', action='store_true',
                       help='Generate text summary report')
    parser.add_argument('--visualize', action='store_true',
                       help='Create visualizations')
    parser.add_argument('--export', action='store_true',
                       help='Export detailed data tables')
    parser.add_argument('--all', action='store_true',
                       help='Run all analysis options')

    args = parser.parse_args()

    # If no options specified, run all
    if not (args.report or args.visualize or args.export or args.all):
        args.all = True

    # Create analyzer
    analyzer = AnnotationAnalyzer(results_dir=args.results_dir)

    # Create output directory (relative to script location)
    script_dir = Path(__file__).parent
    output_path = (script_dir / args.output_dir).resolve()
    output_path.mkdir(exist_ok=True, parents=True)

    # Run requested analyses
    if args.report or args.all:
        print("\nGenerating summary report...")
        analyzer.generate_summary_report(
            output_file=str(output_path / "annotation_analysis_report.txt")
        )

    if args.visualize or args.all:
        print("\nCreating visualizations...")
        analyzer.create_visualizations(
            output_dir=str(output_path / "plots")
        )

    if args.export or args.all:
        print("\nExporting detailed data...")
        analyzer.export_detailed_data(
            output_dir=str(output_path / "data")
        )

    print("\nAnalysis complete!")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
