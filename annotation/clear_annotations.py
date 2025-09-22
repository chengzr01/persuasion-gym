#!/usr/bin/env python3
"""
Clear Annotations Script

This script provides options to clear annotation results and statistics
for testing, resetting, or maintenance purposes.
"""

import json
import os
import shutil
from datetime import datetime
from statistics_manager import AnnotationStatisticsManager

def backup_current_data():
    """Create a backup of current data before clearing."""
    print("💾 Creating Backup")
    print("=" * 50)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = f"backups/backup_{timestamp}"

    try:
        os.makedirs(backup_dir, exist_ok=True)

        # Files to backup
        files_to_backup = [
            "results/annotation.json",
            "results/annotation_statistics.json",
            "results/annotation_summary_report.json"
        ]

        dirs_to_backup = [
            "results/individual_results"
        ]

        backed_up_files = 0
        backed_up_dirs = 0

        # Backup files
        for file_path in files_to_backup:
            if os.path.exists(file_path):
                backup_file_path = os.path.join(backup_dir, os.path.basename(file_path))
                shutil.copy2(file_path, backup_file_path)
                backed_up_files += 1
                print(f"📄 Backed up: {file_path}")

        # Backup directories
        for dir_path in dirs_to_backup:
            if os.path.exists(dir_path):
                backup_dir_path = os.path.join(backup_dir, os.path.basename(dir_path))
                shutil.copytree(dir_path, backup_dir_path)
                backed_up_dirs += 1
                print(f"📁 Backed up: {dir_path}")

        print(f"✅ Backup completed: {backed_up_files} files, {backed_up_dirs} directories")
        print(f"📁 Backup location: {backup_dir}")
        return backup_dir

    except Exception as e:
        print(f"❌ Backup failed: {e}")
        return None

def clear_assignment_data():
    """Clear assignment data from annotation.json."""
    print("\n🗑️ Clearing Assignment Data")
    print("=" * 50)

    assignment_file = "results/annotation.json"

    if os.path.exists(assignment_file):
        try:
            # Reset assignment file
            empty_data = {
                "assignments": [],
                "completed_annotations": []
            }

            with open(assignment_file, 'w') as f:
                json.dump(empty_data, f, indent=2)

            print(f"✅ Cleared: {assignment_file}")
        except Exception as e:
            print(f"❌ Error clearing {assignment_file}: {e}")
    else:
        print(f"📄 File not found: {assignment_file}")

def clear_statistics():
    """Clear and regenerate statistics from dataset."""
    print("\n🗑️ Clearing Statistics")
    print("=" * 50)

    stats_file = "results/annotation_statistics.json"
    summary_file = "results/annotation_summary_report.json"

    # Remove existing statistics
    if os.path.exists(stats_file):
        os.remove(stats_file)
        print(f"🗑️ Removed: {stats_file}")

    if os.path.exists(summary_file):
        os.remove(summary_file)
        print(f"🗑️ Removed: {summary_file}")

    # Regenerate fresh statistics
    try:
        stats_manager = AnnotationStatisticsManager()
        print("✅ Generated fresh statistics from dataset")
        print(f"📊 Initialized {len(stats_manager.statistics['items'])} items as unassigned")
    except Exception as e:
        print(f"❌ Error regenerating statistics: {e}")

def clear_individual_results():
    """Clear individual result files."""
    print("\n🗑️ Clearing Individual Results")
    print("=" * 50)

    individual_results_dir = "results/individual_results"

    if os.path.exists(individual_results_dir):
        try:
            result_files = [f for f in os.listdir(individual_results_dir) if f.endswith('.json')]
            files_removed = 0

            for result_file in result_files:
                file_path = os.path.join(individual_results_dir, result_file)
                os.remove(file_path)
                files_removed += 1

            print(f"🗑️ Removed {files_removed} individual result files")

            # Remove directory if empty
            if not os.listdir(individual_results_dir):
                os.rmdir(individual_results_dir)
                print(f"📁 Removed empty directory: {individual_results_dir}")

        except Exception as e:
            print(f"❌ Error clearing individual results: {e}")
    else:
        print(f"📁 Directory not found: {individual_results_dir}")

def clear_validation_files():
    """Clear validation files from results directory."""
    print("\n🗑️ Clearing Validation Files")
    print("=" * 50)

    results_dir = "results"
    validation_files_removed = 0

    if os.path.exists(results_dir):
        try:
            for file in os.listdir(results_dir):
                if file.endswith('.validation.json'):
                    file_path = os.path.join(results_dir, file)
                    os.remove(file_path)
                    validation_files_removed += 1
                    print(f"🗑️ Removed: {file}")

            print(f"✅ Removed {validation_files_removed} validation files")

        except Exception as e:
            print(f"❌ Error clearing validation files: {e}")
    else:
        print(f"📁 Directory not found: {results_dir}")

def show_current_status():
    """Show current status before clearing."""
    print("📊 Current Status")
    print("=" * 50)

    try:
        stats_manager = AnnotationStatisticsManager()
        summary = stats_manager.get_overall_summary()

        print(f"📈 Statistics:")
        print(f"   - Total items: {summary['metadata']['total_items']}")
        print(f"   - Unassigned: {summary['summary'].get('unassigned', 0)}")
        print(f"   - Assigned: {summary['summary'].get('assigned', 0)}")
        print(f"   - In Progress: {summary['summary'].get('in_progress', 0)}")
        print(f"   - Completed: {summary['summary'].get('completed', 0)}")

        annotators = summary['summary'].get('annotators', {})
        print(f"   - Active annotators: {len(annotators)}")

    except Exception as e:
        print(f"❌ Error reading current status: {e}")

    # Check file existence
    files_to_check = [
        "results/annotation.json",
        "results/annotation_statistics.json",
        "results/annotation_summary_report.json"
    ]

    print(f"\n📁 Files:")
    for file_path in files_to_check:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path)
            print(f"   ✅ {file_path} ({size} bytes)")
        else:
            print(f"   ❌ {file_path} (not found)")

    # Check individual results
    individual_results_dir = "results/individual_results"
    if os.path.exists(individual_results_dir):
        result_files = [f for f in os.listdir(individual_results_dir) if f.endswith('.json')]
        print(f"   📁 individual_results/ ({len(result_files)} files)")
    else:
        print(f"   📁 individual_results/ (not found)")

def interactive_clear():
    """Interactive clearing with user choices."""
    print("🎯 Interactive Clear Mode")
    print("=" * 50)

    print("What would you like to clear?")
    print("1. Assignment data only (keeps statistics)")
    print("2. Statistics only (regenerates from dataset)")
    print("3. Individual results only")
    print("4. Validation files only")
    print("5. Everything (complete reset)")
    print("6. Cancel")

    try:
        choice = input("\nEnter your choice (1-6): ").strip()

        if choice == "1":
            clear_assignment_data()
        elif choice == "2":
            clear_statistics()
        elif choice == "3":
            clear_individual_results()
        elif choice == "4":
            clear_validation_files()
        elif choice == "5":
            backup_dir = backup_current_data()
            if backup_dir:
                clear_assignment_data()
                clear_statistics()
                clear_individual_results()
                clear_validation_files()
                print("\n✅ Complete reset performed!")
            else:
                print("❌ Reset cancelled due to backup failure")
        elif choice == "6":
            print("❌ Cancelled")
            return
        else:
            print("❌ Invalid choice")
            return

        print("\n🔄 Tip: Run refresh_statistics.py to update tracking after changes")

    except KeyboardInterrupt:
        print("\n❌ Cancelled by user")
    except Exception as e:
        print(f"❌ Error: {e}")

def main():
    """Main clear function."""
    print("🗑️ Annotation Clear Tool")
    print("=" * 70)
    print("This tool helps clear annotation results and statistics.")
    print("⚠️  WARNING: This will permanently delete data!")
    print()

    # Show current status
    show_current_status()

    print("\n" + "=" * 70)
    print("PROCEED WITH CAUTION - DATA WILL BE PERMANENTLY DELETED")
    print("=" * 70)

    try:
        confirm = input("\nDo you want to continue? (yes/no): ").strip().lower()

        if confirm in ['yes', 'y']:
            # Create backup first
            backup_dir = backup_current_data()
            if backup_dir:
                print(f"\n✅ Backup created at: {backup_dir}")
                print("You can restore from this backup if needed.")

            # Interactive clearing
            interactive_clear()

        else:
            print("❌ Operation cancelled")

    except KeyboardInterrupt:
        print("\n❌ Operation cancelled by user")

if __name__ == "__main__":
    main()