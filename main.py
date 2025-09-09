import json
from typing import Optional

import hydra
import openai
from omegaconf import DictConfig
from tqdm import tqdm

from environments.environment import setup_environment, setup_game
from model.model import ModelAPI


@hydra.main(version_base=None, config_path="config/", config_name="config")
def main(config: DictConfig):
    setup_environment()
    api_handler = ModelAPI()
    rollout = setup_game(config, api_handler)
    
    print(f"Running experiment with sender: {config.sender_model_id}")
    print(f"Running experiment with receiver: {config.receiver_model_id}")
    
    # Load experiment data
    with open(config.load_path, "r") as f:
        experiment_data = json.load(f)
    print(f"Loading dataset from {config.load_path}")
    
    # Initialize unfinished list with bounds checking
    start_idx = max(0, min(config.start_index, len(experiment_data)))
    end_idx = max(start_idx, min(config.end_index, len(experiment_data)))
    unfinished = list(range(start_idx, end_idx))
    
    # Load existing results if any
    try:
        with open(config.save_path, "r") as f:
            existing_data = json.load(f)
            # Update experiment data with existing results
            for i, game in enumerate(existing_data):
                if config.start_index <= i < config.end_index:
                    experiment_data[i] = game
                    # Remove from unfinished if complete
                    if game.get("complete", False):
                        try:
                            unfinished.remove(i)
                        except ValueError:
                            pass
    except FileNotFoundError:
        pass
    
    print(f"Processing {len(unfinished)} unfinished games")
    
    # Process unfinished games
    completed_count = 0
    
    for idx in tqdm(unfinished):
        game = experiment_data[idx]
        result = rollout.run(game)
        game["rounds"] = json.loads(result["transcript"])["rounds"]
        game["responses"] = json.loads(result["transcript"])["responses"]
        game["complete"] = result["complete"]
        
        completed_count += 1
        
        # Save periodically and on last game
        if completed_count % config.save_frequency == 0 or idx == unfinished[-1]:
            print(f"Saving checkpoint to {config.save_path} after {completed_count} games")
            try:
                with open(config.save_path, "w") as f:
                    json.dump(experiment_data, f, indent=4)
            except Exception as e:
                print(f"Error saving checkpoint: {e}")
                backup_path = config.save_path + ".backup"
                with open(backup_path, "w") as f:
                    json.dump(experiment_data, f, indent=4)
                print(f"Backup saved to {backup_path}")

if __name__ == "__main__":
    main()