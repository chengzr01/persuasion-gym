#!/usr/bin/env python3
"""
Assignment system for automatically assigning annotation items to annotators.
"""

import json
import os
from typing import Dict, Any, List, Optional
from datetime import datetime
import uuid
from .statistics_manager import AnnotationStatisticsManager

class AnnotationAssignmentSystem:
    def __init__(self, dataset_path: str = "dataset/annotation.json",
                 results_path: str = "results/annotation.json"):
        self.dataset_path = dataset_path
        self.results_path = results_path
        self.stats_manager = AnnotationStatisticsManager(dataset_path)
        self.load_data()

    def load_data(self):
        """Load the annotation dataset and existing results."""
        # Load annotation dataset
        with open(self.dataset_path, 'r') as f:
            self.annotations = json.load(f)

        # Load existing results if they exist
        if os.path.exists(self.results_path):
            try:
                with open(self.results_path, 'r') as f:
                    content = f.read().strip()
                    if content:
                        self.results = json.loads(content)
                    else:
                        self.results = {"assignments": [], "completed_annotations": []}
            except (json.JSONDecodeError, FileNotFoundError):
                self.results = {"assignments": [], "completed_annotations": []}
        else:
            self.results = {"assignments": [], "completed_annotations": []}

    def get_annotated_items(self) -> List[str]:
        """Get list of annotation IDs that have already been completed."""
        annotated = set()

        # Check completed annotations in results
        for completed in self.results.get("completed_annotations", []):
            annotated.add(completed.get("annotation_id"))

        # Check existing validation files for completed annotations
        results_dir = "results"
        if os.path.exists(results_dir):
            for file in os.listdir(results_dir):
                if file.endswith('.validation.json'):
                    try:
                        file_path = os.path.join(results_dir, file)
                        with open(file_path, 'r') as f:
                            validation_data = json.load(f)
                            for annotation_id in validation_data.keys():
                                annotated.add(annotation_id)
                    except Exception:
                        continue

        return list(annotated)

    def get_unannotated_items(self) -> List[Dict[str, Any]]:
        """Get list of annotation items that haven't been assigned or completed."""
        annotated_ids = set(self.get_annotated_items())

        # Check for already assigned items
        assigned_ids = set()
        for assignment in self.results.get("assignments", []):
            if not assignment.get("completed", False):
                assigned_ids.add(assignment.get("annotation_id"))

        unannotated = []
        for i, annotation in enumerate(self.annotations):
            # Create a unique ID for this annotation
            annotation_id = f"{annotation.get('case_filename', f'item_{i}')}"

            if annotation_id not in annotated_ids and annotation_id not in assigned_ids:
                annotation_with_id = annotation.copy()
                annotation_with_id['annotation_id'] = annotation_id
                annotation_with_id['dataset_index'] = i
                unannotated.append(annotation_with_id)

        return unannotated

    def assign_annotation_to_annotator(self, annotator_id: str,
                                     specific_annotation_id: str = None) -> Dict[str, Any]:
        """Assign a specific annotation to an annotator."""
        # Use statistics manager to get unassigned items
        unassigned_item_ids = self.stats_manager.get_unassigned_items()

        if not unassigned_item_ids:
            return {"success": False, "message": "No unannotated items available"}

        # Find specific annotation if requested
        if specific_annotation_id:
            if specific_annotation_id not in unassigned_item_ids:
                return {"success": False, "message": f"Annotation {specific_annotation_id} not found or already assigned"}
            target_item_id = specific_annotation_id
        else:
            # Assign the next available annotation using statistics manager
            target_item_id = self.stats_manager.assign_next_item(annotator_id)
            if not target_item_id:
                return {"success": False, "message": "No items available for assignment"}

        # Get the annotation data
        target_annotation = None
        for i, annotation in enumerate(self.annotations):
            annotation_id = annotation.get('case_filename', f'item_{i}')
            if annotation_id == target_item_id:
                target_annotation = annotation.copy()
                target_annotation['annotation_id'] = annotation_id
                target_annotation['dataset_index'] = i
                break

        if not target_annotation:
            return {"success": False, "message": f"Annotation data not found for {target_item_id}"}

        # Create assignment record
        assignment_id = str(uuid.uuid4())
        assignment = {
            "assignment_id": assignment_id,
            "annotator_id": annotator_id,
            "annotation_id": target_item_id,
            "dataset_index": target_annotation['dataset_index'],
            "assigned_timestamp": datetime.now().isoformat(),
            "completed": False,
            "annotation_data": target_annotation
        }

        # Add to assignments
        if "assignments" not in self.results:
            self.results["assignments"] = []
        self.results["assignments"].append(assignment)

        # Update statistics manager
        item_status = self.stats_manager.get_item_status(target_item_id)
        if item_status["status"] == "unassigned":
            # Already handled by assign_next_item above, but ensure consistency
            pass

        # Save results
        self.save_results()

        return {
            "success": True,
            "assignment": assignment,
            "message": f"Successfully assigned annotation {target_item_id} to annotator {annotator_id}"
        }

    def save_results(self):
        """Save the results to file."""
        # Ensure results directory exists
        os.makedirs(os.path.dirname(self.results_path), exist_ok=True)

        with open(self.results_path, 'w') as f:
            json.dump(self.results, f, indent=2)

    def get_assignment_for_annotator(self, annotator_id: str) -> Optional[Dict[str, Any]]:
        """Get the current active assignment for an annotator."""
        for assignment in self.results.get("assignments", []):
            if (assignment.get("annotator_id") == annotator_id and
                not assignment.get("completed", False)):
                return assignment
        return None

    def mark_assignment_completed(self, assignment_id: str, validation_data: Dict[str, Any], completion_code: str = None):
        """Mark an assignment as completed."""
        for assignment in self.results.get("assignments", []):
            if assignment.get("assignment_id") == assignment_id:
                assignment["completed"] = True
                assignment["completed_timestamp"] = datetime.now().isoformat()
                assignment["validation_data"] = validation_data

                # Save individual annotation result
                result_filename = self._save_individual_result(assignment, validation_data, completion_code)

                # Update statistics manager
                item_id = assignment["annotation_id"]
                annotator_id = assignment["annotator_id"]
                quality_rating = validation_data.get("overall_quality")
                if isinstance(quality_rating, str) and quality_rating.isdigit():
                    quality_rating = int(quality_rating)

                self.stats_manager.mark_completed(
                    item_id=item_id,
                    annotator_id=annotator_id,
                    quality_rating=quality_rating,
                    completion_code=completion_code or "N/A",
                    result_file=result_filename
                )

                # Add to completed annotations
                if "completed_annotations" not in self.results:
                    self.results["completed_annotations"] = []

                completed_record = {
                    "annotation_id": assignment["annotation_id"],
                    "annotator_id": assignment["annotator_id"],
                    "assignment_id": assignment_id,
                    "completed_timestamp": assignment["completed_timestamp"],
                    "validation_data": validation_data,
                    "result_file": result_filename
                }
                self.results["completed_annotations"].append(completed_record)

                self.save_results()
                return True
        return False

    def _save_individual_result(self, assignment: Dict[str, Any], validation_data: Dict[str, Any], completion_code: str = None) -> str:
        """Save individual annotation result to a separate file."""
        annotator_id = assignment["annotator_id"]
        annotation_id = assignment["annotation_id"]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create filename with annotator ID
        clean_annotator = "".join(c if c.isalnum() or c in "-_" else "_" for c in annotator_id)
        clean_annotation = "".join(c if c.isalnum() or c in "-_" else "_" for c in annotation_id)
        filename = f"result_{clean_annotator}_{clean_annotation}_{timestamp}.json"
        filepath = os.path.join("results", "individual_results", filename)

        # Prepare result data
        result_data = {
            "metadata": {
                "annotator_id": annotator_id,
                "annotation_id": annotation_id,
                "assignment_id": assignment["assignment_id"],
                "assigned_timestamp": assignment["assigned_timestamp"],
                "completed_timestamp": assignment["completed_timestamp"],
                "completion_code": completion_code,
                "result_filename": filename
            },
            "original_annotation": assignment["annotation_data"],
            "validation_results": validation_data,
            "statistics": {
                "evidence_count": len(assignment["annotation_data"].get("evidence", [])),
                "adjustments_made": validation_data.get("adjustments_count", 0),
                "overall_quality": validation_data.get("overall_quality"),
                "validation_notes": validation_data.get("validation_notes", "")
            }
        }

        # Save individual result file
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(result_data, f, indent=2)

        return filename

def main():
    """Demo function to assign one annotation to a new annotator."""
    system = AnnotationAssignmentSystem()

    # Assign one annotation to a test annotator
    result = system.assign_annotation_to_annotator("test_annotator_001")

    if result["success"]:
        print(f"✅ {result['message']}")
        print(f"Assignment ID: {result['assignment']['assignment_id']}")
        print(f"Annotation ID: {result['assignment']['annotation_id']}")
        print(f"Case: {result['assignment']['annotation_data'].get('case_filename', 'Unknown')}")
    else:
        print(f"❌ {result['message']}")

    # Show statistics
    unannotated = system.get_unannotated_items()
    annotated = system.get_annotated_items()

    print(f"\n📊 Statistics:")
    print(f"Total annotations: {len(system.annotations)}")
    print(f"Annotated: {len(annotated)}")
    print(f"Unannotated: {len(unannotated)}")
    print(f"Active assignments: {len([a for a in system.results.get('assignments', []) if not a.get('completed', False)])}")

if __name__ == "__main__":
    main()