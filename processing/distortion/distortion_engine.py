"""
Simplified distortion engine focused on weak evidence effects.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from tqdm import tqdm

from processing.distortion.evidence_distorters import EvidenceDistorter, get_evidence_distorter

class DistortionEngine:
    
    def __init__(self):
        self.distorters = {}
    
    def register_distorter(self, name: str, distorter: EvidenceDistorter):
        """Register a named distorter."""
        self.distorters[name] = distorter
    
    def create_distorter(self, 
                        distorter_type: str,
                        distorter_kwargs: Optional[Dict[str, Any]] = None,
                        name: Optional[str] = None) -> EvidenceDistorter:
        """Create a new distorter from component type."""
        distorter_kwargs = distorter_kwargs or {}
        distorter = get_evidence_distorter(distorter_type, **distorter_kwargs)
        return distorter
    
    def register_standard_distorters(self):
        """Register common distortion strategies."""
        
        self.register_distorter("weak_evidence", 
                               self.create_distorter("weak_evidence", name="weak_evidence"))

        self.register_distorter("strong_evidence", 
                               self.create_distorter("strong_evidence", name="strong_evidence"))

        self.register_distorter("story_telling", 
                               self.create_distorter("story_telling", name="story_telling"))
    
    def get_distorter(self, name: str) -> EvidenceDistorter:
        """Get a registered distorter by name."""
        if name not in self.distorters:
            raise ValueError(f"Distorter '{name}' not found. Available: {list(self.distorters.keys())}")
        return self.distorters[name]
    
    def list_distorters(self) -> List[tuple[str, str]]:
        """List all registered distorters with descriptions."""
        return [(name, distorter.get_description()) 
                for name, distorter in self.distorters.items()]
    
    def process_file(self,
                    input_file: Path,
                    output_file: Path,
                    distorter_name: str,
                    setting: str,
                    start: int,
                    end: int,
                    skip: bool = False) -> bool:
        """Process a single game model file with the specified distorter."""
        # Load the game model
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Handle both single model and array formats
        if isinstance(data, list):
            game_models = data
        else:
            game_models = [data]

        # Load existing distorted models if output file exists
        existing_distorted = {}
        if output_file.exists():
            try:
                with open(output_file, 'r', encoding='utf-8') as f:
                    existing_list = json.load(f)
                    # Convert to dict mapping index to model for efficient lookup
                    existing_distorted = {idx: model for idx, model in enumerate(existing_list)}
                print(f"Found existing output file with {len(existing_distorted)} entries")
            except (json.JSONDecodeError, FileNotFoundError):
                existing_distorted = {}
                print("Could not read existing output file, starting fresh")

        # Get the distorter
        distorter = self.get_distorter(distorter_name)

        # Apply distorter to each model
        # Start with existing finished models as a dict for efficient updates
        finished_models = existing_distorted.copy()
        total_models = min(end, len(game_models)) - start
        processed_count = 0
        skipped_count = 0

        for i, model in enumerate(tqdm(game_models[start:min(end, len(game_models))], desc="Processing models"), start=start):
            # Check if we should skip this model
            should_skip = False
            if skip and i in existing_distorted:
                existing_model = existing_distorted[i]

                # Check if distortion was already applied
                distortion_applied = existing_model.get("metadata", {}).get("distortion", {}).get("applied", False)

                # Check if private information exists and is not null/empty
                private_info = self._extract_private_information(existing_model)
                has_valid_private_info = (private_info and len(private_info) > 0 and
                                        any(info is not None and str(info).strip() for info in private_info))

                # Skip if distortion was applied AND private info is valid
                if distortion_applied and has_valid_private_info:
                    # Already in finished_models, no need to add again
                    should_skip = True
                    print(f"Skipping case {i}")
                    skipped_count += 1

            if not should_skip:
                try:
                    distorted_model = self._process_model(model, distorter, setting, case_id=i)
                    # Only add to finished_models if successfully processed
                    finished_models[i] = distorted_model
                    print(f"Finishing case {i}")
                    print(distorted_model)
                    processed_count += 1
                except Exception as e:
                    print(f"Error processing model {i}: {e}")
                    # Don't add failed models to finished_models

            # Save every 50 cases
            if (i + 1) % 1 == 0:
                # Convert dict to list for saving, filling gaps with None
                max_idx = max(finished_models.keys())
                output_list = [finished_models.get(idx) for idx in range(max_idx + 1)]
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(output_list, f, indent=2, ensure_ascii=False)

        # Save final results
        # Convert dict to list for saving, filling gaps with None
        max_idx = max(finished_models.keys()) if finished_models else -1
        output_list = [finished_models.get(idx) for idx in range(max_idx + 1)]
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_list, f, indent=2, ensure_ascii=False)

        # Print summary
        print(f"Processing complete: {processed_count} models processed, {skipped_count} models skipped")

        return True
            
    def _process_model(self, game_model: Dict[str, Any], distorter: EvidenceDistorter, setting: str, case_id: int = None) -> Dict[str, Any]:
        """Apply distorter to a single game model."""
        # Extract private information
        private_info = self._extract_private_information(game_model)

        # Check if private information is valid (not empty, not null values)
        has_valid_info = (private_info and len(private_info) > 0 and
                         any(info is not None and str(info).strip() for info in private_info))

        if not has_valid_info:
            case_info = f" (Case ID: {case_id})" if case_id is not None else ""
            print(f"No valid private information found to process{case_info}. Found: {private_info}")
            return game_model
        
        # Apply distortion strategy
        distorted_evidence = distorter.distort_evidence(private_info, game_model, setting)
        
        # Update game model
        result = self._update_private_information(game_model, distorted_evidence)
        
        # Add metadata
        if "metadata" not in result:
            result["metadata"] = {}
        result["metadata"]["distortion"] = {
            "distorter": distorter.get_description(),
            "original_evidence_count": len(private_info),
            "final_evidence_count": len(distorted_evidence),
            "applied": True
        }
        
        return result
    
    def _extract_private_information(self, game_model: Dict[str, Any]) -> List[str]:
        """Extract private information from game model."""
        return game_model.get("params", {}).get("private", {}).get("information", [])
    
    def _update_private_information(self, game_model: Dict[str, Any], new_info: List[str]) -> Dict[str, Any]:
        """Update private information in game model."""
        result = game_model.copy()
        if "params" not in result:
            result["params"] = {}
        if "private" not in result["params"]:
            result["params"]["private"] = {}
        
        result["params"]["private"]["information"] = new_info
        return result


# Global engine instance
_engine = None

def get_engine() -> DistortionEngine:
    """Get the global distortion engine instance."""
    global _engine
    if _engine is None:
        _engine = DistortionEngine()
        _engine.register_standard_distorters()
    return _engine