#!/usr/bin/env python3
"""
Statistics Manager for tracking annotation progress and status.
"""

import json
import os
from typing import Dict, List, Any, Optional
from datetime import datetime
import uuid

class AnnotationStatisticsManager:
    """Manages annotation statistics and tracking."""

    def __init__(self,
                 dataset_path: str = "dataset/annotation.json",
                 stats_file: str = "results/annotation_statistics.json"):
        self.dataset_path = dataset_path
        self.stats_file = stats_file
        self.load_or_create_statistics()

    def load_or_create_statistics(self):
        """Load existing statistics or create new ones from dataset."""
        if os.path.exists(self.stats_file):
            with open(self.stats_file, 'r') as f:
                self.statistics = json.load(f)
        else:
            self.statistics = self.create_initial_statistics()
            self.save_statistics()

    def create_initial_statistics(self) -> Dict[str, Any]:
        """Create initial statistics from dataset."""
        # Load dataset
        with open(self.dataset_path, 'r') as f:
            dataset = json.load(f)

        statistics = {
            "metadata": {
                "total_items": len(dataset),
                "created_timestamp": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
                "dataset_source": self.dataset_path
            },
            "items": {},
            "summary": {
                "unassigned": len(dataset),
                "assigned": 0,
                "in_progress": 0,
                "completed": 0,
                "quality_distribution": {},
                "annotators": {}
            }
        }

        # Initialize all items as unassigned
        for i, item in enumerate(dataset):
            item_id = item.get('case_filename', f'item_{i}')
            statistics["items"][item_id] = {
                "dataset_index": i,
                "annotation_id": item_id,
                "case_filename": item.get('case_filename', f'item_{i}'),
                "status": "unassigned",  # unassigned, assigned, in_progress, completed
                "assigned_to": None,
                "assigned_timestamp": None,
                "started_timestamp": None,
                "completed_timestamp": None,
                "assignment_id": None,
                "quality_rating": None,
                "completion_code": None,
                "result_file": None
            }

        return statistics

    def update_item_status(self, item_id: str, status: str,
                          annotator_id: str = None, assignment_id: str = None,
                          quality_rating: int = None, completion_code: str = None,
                          result_file: str = None):
        """Update the status of a specific annotation item."""
        if item_id not in self.statistics["items"]:
            raise ValueError(f"Item {item_id} not found in statistics")

        item = self.statistics["items"][item_id]
        old_status = item["status"]

        # Update item details
        item["status"] = status
        item["last_updated"] = datetime.now().isoformat()

        if annotator_id:
            item["assigned_to"] = annotator_id

        if assignment_id:
            item["assignment_id"] = assignment_id

        if quality_rating:
            item["quality_rating"] = quality_rating

        if completion_code:
            item["completion_code"] = completion_code

        if result_file:
            item["result_file"] = result_file

        # Update timestamps based on status
        now = datetime.now().isoformat()
        if status == "assigned" and not item["assigned_timestamp"]:
            item["assigned_timestamp"] = now
        elif status == "in_progress" and not item["started_timestamp"]:
            item["started_timestamp"] = now
        elif status == "completed" and not item["completed_timestamp"]:
            item["completed_timestamp"] = now

        # Update summary counts
        self._update_summary_counts(old_status, status, annotator_id, quality_rating)

        # Save changes
        self.save_statistics()

    def _update_summary_counts(self, old_status: str, new_status: str,
                              annotator_id: str = None, quality_rating: int = None):
        """Update summary counts when item status changes."""
        summary = self.statistics["summary"]

        # Update status counts
        if old_status in summary:
            summary[old_status] = max(0, summary.get(old_status, 0) - 1)
        summary[new_status] = summary.get(new_status, 0) + 1

        # Update annotator tracking
        if annotator_id:
            if annotator_id not in summary["annotators"]:
                summary["annotators"][annotator_id] = {
                    "assigned": 0,
                    "in_progress": 0,
                    "completed": 0,
                    "first_assignment": datetime.now().isoformat(),
                    "last_activity": datetime.now().isoformat()
                }

            annotator_stats = summary["annotators"][annotator_id]
            annotator_stats["last_activity"] = datetime.now().isoformat()

            if new_status in annotator_stats:
                annotator_stats[new_status] += 1
            if old_status in annotator_stats and annotator_stats[old_status] > 0:
                annotator_stats[old_status] -= 1

        # Update quality distribution
        if quality_rating:
            quality_key = str(quality_rating)
            summary["quality_distribution"][quality_key] = \
                summary["quality_distribution"].get(quality_key, 0) + 1

        # Update metadata
        self.statistics["metadata"]["last_updated"] = datetime.now().isoformat()

    def get_item_status(self, item_id: str) -> Optional[Dict[str, Any]]:
        """Get the status of a specific item."""
        return self.statistics["items"].get(item_id)

    def get_annotator_statistics(self, annotator_id: str) -> Optional[Dict[str, Any]]:
        """Get statistics for a specific annotator."""
        return self.statistics["summary"]["annotators"].get(annotator_id)

    def get_unassigned_items(self) -> List[str]:
        """Get list of unassigned item IDs."""
        return [item_id for item_id, item in self.statistics["items"].items()
                if item["status"] == "unassigned"]

    def get_items_by_status(self, status: str) -> List[Dict[str, Any]]:
        """Get all items with a specific status."""
        return [item for item in self.statistics["items"].values()
                if item["status"] == status]

    def get_items_by_annotator(self, annotator_id: str) -> List[Dict[str, Any]]:
        """Get all items assigned to a specific annotator."""
        return [item for item in self.statistics["items"].values()
                if item["assigned_to"] == annotator_id]

    def get_overall_summary(self) -> Dict[str, Any]:
        """Get overall statistics summary."""
        return {
            "metadata": self.statistics["metadata"],
            "summary": self.statistics["summary"],
            "progress_percentage": {
                "assigned": (self.statistics["summary"].get("assigned", 0) +
                           self.statistics["summary"].get("in_progress", 0) +
                           self.statistics["summary"].get("completed", 0)) /
                          self.statistics["metadata"]["total_items"] * 100,
                "completed": self.statistics["summary"].get("completed", 0) /
                           self.statistics["metadata"]["total_items"] * 100
            }
        }

    def assign_next_item(self, annotator_id: str) -> Optional[str]:
        """Assign the next available item to an annotator."""
        unassigned = self.get_unassigned_items()
        if not unassigned:
            return None

        item_id = unassigned[0]  # Take first available
        assignment_id = str(uuid.uuid4())

        self.update_item_status(
            item_id=item_id,
            status="assigned",
            annotator_id=annotator_id,
            assignment_id=assignment_id
        )

        return item_id

    def mark_in_progress(self, item_id: str, annotator_id: str):
        """Mark an item as in progress."""
        self.update_item_status(
            item_id=item_id,
            status="in_progress",
            annotator_id=annotator_id
        )

    def mark_completed(self, item_id: str, annotator_id: str,
                      quality_rating: int, completion_code: str,
                      result_file: str):
        """Mark an item as completed."""
        self.update_item_status(
            item_id=item_id,
            status="completed",
            annotator_id=annotator_id,
            quality_rating=quality_rating,
            completion_code=completion_code,
            result_file=result_file
        )

    def save_statistics(self):
        """Save statistics to file."""
        os.makedirs(os.path.dirname(self.stats_file), exist_ok=True)
        with open(self.stats_file, 'w') as f:
            json.dump(self.statistics, f, indent=2)

    def export_summary_report(self, output_file: str = "results/annotation_summary_report.json"):
        """Export a comprehensive summary report."""
        report = {
            "generation_timestamp": datetime.now().isoformat(),
            "overall_progress": self.get_overall_summary(),
            "annotator_details": {},
            "quality_analysis": self._analyze_quality_distribution(),
            "timeline_analysis": self._analyze_timeline()
        }

        # Add detailed annotator information
        for annotator_id, stats in self.statistics["summary"]["annotators"].items():
            annotator_items = self.get_items_by_annotator(annotator_id)
            report["annotator_details"][annotator_id] = {
                "summary": stats,
                "items": annotator_items,
                "average_quality": self._calculate_average_quality(annotator_items),
                "completion_rate": stats["completed"] / max(1, stats["assigned"]) * 100
            }

        # Save report
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)

        return report

    def _analyze_quality_distribution(self) -> Dict[str, Any]:
        """Analyze quality rating distribution."""
        distribution = self.statistics["summary"]["quality_distribution"]
        if not distribution:
            return {"message": "No quality data available yet"}

        total_ratings = sum(distribution.values())
        average_quality = sum(int(rating) * count for rating, count in distribution.items()) / total_ratings

        return {
            "distribution": distribution,
            "total_rated": total_ratings,
            "average_quality": round(average_quality, 2),
            "quality_breakdown": {
                rating: {
                    "count": count,
                    "percentage": round(count / total_ratings * 100, 1)
                } for rating, count in distribution.items()
            }
        }

    def _analyze_timeline(self) -> Dict[str, Any]:
        """Analyze completion timeline."""
        completed_items = self.get_items_by_status("completed")
        if not completed_items:
            return {"message": "No completed items yet"}

        # Extract completion times
        completion_times = []
        for item in completed_items:
            if item.get("assigned_timestamp") and item.get("completed_timestamp"):
                start = datetime.fromisoformat(item["assigned_timestamp"])
                end = datetime.fromisoformat(item["completed_timestamp"])
                duration = (end - start).total_seconds() / 60  # minutes
                completion_times.append(duration)

        if completion_times:
            return {
                "average_completion_time_minutes": round(sum(completion_times) / len(completion_times), 2),
                "fastest_completion_minutes": round(min(completion_times), 2),
                "slowest_completion_minutes": round(max(completion_times), 2),
                "total_completed": len(completion_times)
            }
        else:
            return {"message": "No completion time data available"}

    def _calculate_average_quality(self, items: List[Dict[str, Any]]) -> float:
        """Calculate average quality rating for items."""
        ratings = [item["quality_rating"] for item in items
                  if item.get("quality_rating") is not None]
        return round(sum(ratings) / len(ratings), 2) if ratings else 0.0