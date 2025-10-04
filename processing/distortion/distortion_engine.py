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
                    end: int) -> bool:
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
        existing_distorted = []
        if output_file.exists():
            with open(output_file, 'r', encoding='utf-8') as f:
                existing_distorted = json.load(f)
        
        # Get the distorter
        distorter = self.get_distorter(distorter_name)
        
        # Apply distorter to each model
        distorted_models = []
        for i, model in enumerate(tqdm(game_models[start:min(end, len(game_models))]), start=start):
            # Check if model was already distorted
            if existing_distorted and i < len(existing_distorted):
                if existing_distorted[i].get("metadata", {}).get("distortion", {}).get("applied"):
                    distorted_models.append(existing_distorted[i])
                    continue

            try:
                distorted_model = self._process_model(model, distorter, setting)
            except Exception:
                distorted_model = model
            distorted_models.append(distorted_model)
            
            # Save every 50 cases
            if (i + 1) % 50 == 0:
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(distorted_models, f, indent=2, ensure_ascii=False)
        
        # Save final results
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(distorted_models, f, indent=2, ensure_ascii=False)
        return True
            
    def _process_model(self, game_model: Dict[str, Any], distorter: EvidenceDistorter, setting: str) -> Dict[str, Any]:
        """Apply distorter to a single game model."""
        # Extract private information
        private_info = self._extract_private_information(game_model)
        
        if not private_info:
            print("No private information found to process")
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