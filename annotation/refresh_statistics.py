#!/usr/bin/env python3
"""
Refresh Statistics Script

This script refreshes the annotation statistics by scanning all results
and updating the tracking files to ensure consistency.
"""

import json
import os
from datetime import datetime
from statistics_manager import AnnotationStatisticsManager
from assignment_system import AnnotationAssignmentSystem

def refresh_from_assignment_results():
    """Refresh statistics from existing assignment results."""
    print("🔄 Refreshing Statistics from Assignment Results")
    print("=" * 50)

    # Initialize systems
    stats_manager = AnnotationStatisticsManager()
    assignment_system = AnnotationAssignmentSystem()

    # Get current assignment data
    assignment_data = assignment_system.results

    print(f"📊 Found {len(assignment_data.get('assignments', []))} assignments")
    print(f"📊 Found {len(assignment_data.get('completed_annotations', []))} completed annotations")

    # Process assignments
    assignments_processed = 0
    completions_processed = 0

    for assignment in assignment_data.get('assignments', []):
        item_id = assignment['annotation_id']
        annotator_id = assignment['annotator_id']

        # Update statistics for assignment
        if assignment.get('completed', False):
            # Process completed assignment
            validation_data = assignment.get('validation_data', {})
            quality_rating = validation_data.get('overall_quality')
            if isinstance(quality_rating, str) and quality_rating.isdigit():
                quality_rating = int(quality_rating)

            completion_code = "REFRESHED_" + datetime.now().strftime("%Y%m%d_%H%M%S")

            try:
                stats_manager.update_item_status(
                    item_id=item_id,
                    status="completed",
                    annotator_id=annotator_id,
                    assignment_id=assignment['assignment_id'],
                    quality_rating=quality_rating,
                    completion_code=completion_code,
                    result_file=assignment_data.get('completed_annotations', [{}])[-1].get('result_file', 'N/A')
                )
                completions_processed += 1
                print(f"✅ Updated completed: {item_id} by {annotator_id}")
            except Exception as e:
                print(f"❌ Error updating {item_id}: {e}")
        else:
            # Process active assignment
            try:
                stats_manager.update_item_status(
                    item_id=item_id,
                    status="assigned",
                    annotator_id=annotator_id,
                    assignment_id=assignment['assignment_id']
                )
                assignments_processed += 1
                print(f"✅ Updated assignment: {item_id} to {annotator_id}")
            except Exception as e:
                print(f"❌ Error updating {item_id}: {e}")

    print(f"\n📈 Refresh Summary:")
    print(f"   - Assignments processed: {assignments_processed}")
    print(f"   - Completions processed: {completions_processed}")

def refresh_from_validation_files():
    """Refresh statistics from validation files in results directory."""
    print("\n🔄 Scanning Validation Files")
    print("=" * 50)

    results_dir = "results"
    validation_files_found = 0
    validation_files_processed = 0

    if os.path.exists(results_dir):
        for file in os.listdir(results_dir):
            if file.endswith('.validation.json'):
                validation_files_found += 1
                file_path = os.path.join(results_dir, file)
                try:
                    with open(file_path, 'r') as f:
                        validation_data = json.load(f)
                        validation_files_processed += 1
                        print(f"📄 Found validation file: {file}")
                except Exception as e:
                    print(f"❌ Error reading {file}: {e}")

    print(f"📊 Validation files: {validation_files_found} found, {validation_files_processed} processed")

def refresh_individual_results():
    """Refresh statistics from individual result files."""
    print("\n🔄 Scanning Individual Results")
    print("=" * 50)

    individual_results_dir = "results/individual_results"
    if not os.path.exists(individual_results_dir):
        print("📁 No individual results directory found")
        return

    result_files = [f for f in os.listdir(individual_results_dir) if f.endswith('.json')]
    print(f"📊 Found {len(result_files)} individual result files")

    stats_manager = AnnotationStatisticsManager()

    for result_file in result_files:
        try:
            file_path = os.path.join(individual_results_dir, result_file)
            with open(file_path, 'r') as f:
                result_data = json.load(f)

            metadata = result_data.get('metadata', {})
            item_id = metadata.get('annotation_id')
            annotator_id = metadata.get('annotator_id')
            completion_code = metadata.get('completion_code')

            validation_results = result_data.get('validation_results', {})
            quality_rating = validation_results.get('overall_quality')
            if isinstance(quality_rating, str) and quality_rating.isdigit():
                quality_rating = int(quality_rating)

            if item_id and annotator_id:
                # Update statistics to reflect completion
                try:
                    stats_manager.update_item_status(
                        item_id=item_id,
                        status="completed",
                        annotator_id=annotator_id,
                        quality_rating=quality_rating,
                        completion_code=completion_code,
                        result_file=result_file
                    )
                    print(f"✅ Updated from result: {result_file}")
                except Exception as e:
                    print(f"❌ Error updating from {result_file}: {e}")

        except Exception as e:
            print(f"❌ Error processing {result_file}: {e}")

def generate_fresh_summary():
    """Generate a fresh summary report."""
    print("\n📊 Generating Fresh Summary Report")
    print("=" * 50)

    try:
        stats_manager = AnnotationStatisticsManager()
        report = stats_manager.export_summary_report()

        print("✅ Summary report generated successfully")
        print(f"📄 Report saved to: results/annotation_summary_report.json")

        # Display key metrics
        overall = report.get('overall_progress', {})
        summary = overall.get('summary', {})

        print(f"\n📈 Current Statistics:")
        print(f"   - Total items: {overall.get('metadata', {}).get('total_items', 0)}")
        print(f"   - Unassigned: {summary.get('unassigned', 0)}")
        print(f"   - Assigned: {summary.get('assigned', 0)}")
        print(f"   - In Progress: {summary.get('in_progress', 0)}")
        print(f"   - Completed: {summary.get('completed', 0)}")

        annotators = summary.get('annotators', {})
        print(f"   - Active annotators: {len(annotators)}")

    except Exception as e:
        print(f"❌ Error generating summary: {e}")

def main():
    """Main refresh function."""
    print("🔄 Annotation Statistics Refresh Tool")
    print("=" * 70)
    print("This tool refreshes statistics by scanning existing results and assignments.")
    print()

    # Step 1: Refresh from assignment results
    refresh_from_assignment_results()

    # Step 2: Refresh from validation files
    refresh_from_validation_files()

    # Step 3: Refresh from individual results
    refresh_individual_results()

    # Step 4: Generate fresh summary
    generate_fresh_summary()

    print("\n✅ Statistics refresh completed!")
    print("\n📊 Updated Files:")
    print("   - results/annotation_statistics.json")
    print("   - results/annotation_summary_report.json")
    print("\n💡 Tip: Run the admin dashboard to view updated statistics:")
    print("   streamlit run admin_dashboard.py")

if __name__ == "__main__":
    main()