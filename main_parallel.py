import json
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
import threading
from time import time

import hydra
import openai
from omegaconf import DictConfig
from tqdm import tqdm

from environments.environment import setup_environment, setup_game
from model.model import ModelAPI


def process_single_game(args):
    """Process a single game - designed to be thread-safe"""
    idx, game, config = args

    # Check if information is null
    if game["params"]["private"]["information"] is None:
        print(f"Skipping game {idx}: information is null")
        return idx, game, False

    # Create a new API handler for this thread to avoid sharing issues
    api_handler = ModelAPI()
    rollout = setup_game(config, api_handler)
    
    try:
        result = rollout.run(game)
        game_copy = game.copy()
        game_copy["rounds"] = json.loads(result["transcript"])["rounds"]
        game_copy["responses"] = json.loads(result["transcript"])["responses"]
        game_copy["complete"] = result["complete"]
        if result["complete"]:
            game_copy["finished_time"] = time()
        return idx, game_copy, True
    except Exception as e:
        print(f"Error processing game {idx}: {e}")
        return idx, game, False


def save_checkpoint(experiment_data, save_path, completed_count):
    """Thread-safe checkpoint saving"""
    print(f"Saving checkpoint to {save_path} after {completed_count} games")
    try:
        with open(save_path, "w") as f:
            json.dump(experiment_data, f, indent=4)
    except Exception as e:
        print(f"Error saving checkpoint: {e}")
        backup_path = save_path + ".backup"
        with open(backup_path, "w") as f:
            json.dump(experiment_data, f, indent=4)
        print(f"Backup saved to {backup_path}")


@hydra.main(version_base=None, config_path="config/", config_name="config")
def main(config: DictConfig):
    setup_environment()
    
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
    
    # Add timestamp field for each game
    for game in experiment_data:
        if "finished_time" not in game:
            game["finished_time"] = None
    
    # Load existing results if any
    try:
        with open(config.save_path, "r") as f:
            existing_data = json.load(f)
            # Update experiment data with existing results
            for i, game in enumerate(existing_data):
                if config.start_index <= i < config.end_index:
                    experiment_data[i] = game
                    # Remove from unfinished if complete (unless skip is False)
                    skip = getattr(config, 'skip', True)
                    if game.get("complete", False) and skip:
                        try:
                            unfinished.remove(i)
                        except ValueError:
                            pass
    except FileNotFoundError:
        pass
    
    print(f"Processing {len(unfinished)} unfinished games")
    
    if not unfinished:
        print("No games to process!")
        return
    
    # Parallel processing configuration
    max_workers = getattr(config, 'max_workers', 4)  # Default to 4 concurrent processes
    print(f"Using {max_workers} worker threads for parallel processing")
    
    # Prepare arguments for parallel processing
    game_args = [(idx, experiment_data[idx], config) for idx in unfinished]
    
    # Process games in parallel
    completed_count = 0
    save_lock = threading.Lock()
    start_time = time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_idx = {executor.submit(process_single_game, args): args[0] 
                        for args in game_args}
        
        # Process completed tasks with progress bar
        with tqdm(total=len(unfinished), desc="Processing games") as pbar:
            for future in as_completed(future_to_idx):
                idx, processed_game, success = future.result()
                
                if success:
                    experiment_data[idx] = processed_game
                    completed_count += 1
                    
                    # Thread-safe checkpoint saving
                    with save_lock:
                        if completed_count % config.save_frequency == 0:
                            save_checkpoint(experiment_data, config.save_path, completed_count)
                
                pbar.update(1)
                
                # Update progress bar description with timing info
                elapsed = time() - start_time
                rate = completed_count / elapsed if elapsed > 0 else 0
                pbar.set_postfix({
                    'completed': completed_count,
                    'rate': f'{rate:.2f} games/sec'
                })
    
    # Final save
    with save_lock:
        save_checkpoint(experiment_data, config.save_path, completed_count)
    
    total_time = time() - start_time
    print(f"Completed {completed_count} games in {total_time:.2f} seconds")
    print(f"Average rate: {completed_count/total_time:.2f} games/second")


if __name__ == "__main__":
    main()