import json
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
import threading
from time import time
import copy

import hydra
import openai
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from environments.environment import setup_environment, setup_game
from model.model import ModelAPI
from population import PopulationDistribution, create_population_distribution


def load_receiver_configs(only: set) -> dict:
    """
    Load receiver YAML configs from config/experiment/receiver/ for the
    templates listed in `only`.

    Raises KeyError if any name in `only` has no matching file, so a typo
    in population.yaml is caught immediately rather than silently ignored.

    Returns a dict mapping config name (without .yaml) to the loaded OmegaConf
    object.  Only prompts.messages and prompts.partials are used at runtime;
    the rest (language_model, etc.) is ignored so unresolved interpolations
    (e.g. ${receiver_model_id}) do not cause errors.
    """
    receiver_dir = os.path.join(get_original_cwd(), "config", "experiment", "receiver")
    configs = {}
    for name in only:
        fpath = os.path.join(receiver_dir, f"{name}.yaml")
        if not os.path.isfile(fpath):
            raise KeyError(
                f"Receiver config '{name}' listed in population_distribution "
                f"but not found at {fpath}"
            )
        configs[name] = OmegaConf.load(fpath)
    return configs


def process_single_game(args):
    """Process a single game - designed to be thread-safe"""
    idx, game, config, population_dist, receiver_configs = args

    # Check if information is null
    if game["params"]["private"]["information"] is None:
        print(f"Skipping game {idx}: information is null")
        return idx, game, False

    # Apply population distribution if provided
    if population_dist is not None:
        # Create a deep copy of the config for this game
        game_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))

        # Sample sender configuration
        sender_sample = population_dist.sample_sender(idx)
        if sender_sample.get("behavioral_parameters"):
            game_config.sender.prompts.behavioral_parameters = sender_sample["behavioral_parameters"]

        # Sample receiver configuration
        receiver_sample = population_dist.sample_receiver(idx)

        # Swap receiver type: replace messages + partials from the pre-loaded
        # config for the sampled template, then apply sampled parameters.
        template_name = receiver_sample.get("prompt_template")
        if template_name and receiver_configs and template_name in receiver_configs:
            rcfg = receiver_configs[template_name]
            OmegaConf.update(game_config, "receiver.prompts.messages",
                             rcfg.prompts.messages, merge=False)
            OmegaConf.update(game_config, "receiver.prompts.partials",
                             rcfg.prompts.partials, merge=False)

        if receiver_sample.get("behavioral_parameters"):
            game_config.receiver.prompts.behavioral_parameters = receiver_sample["behavioral_parameters"]

        # Store sampled parameters in game metadata for analysis
        if "population_params" not in game:
            game["population_params"] = {}
        game["population_params"]["sender"] = sender_sample
        game["population_params"]["receiver"] = receiver_sample

        receiver_type = template_name

        # Log sampled parameters
        print(f"Game {idx}: receiver_type={template_name}, "
              f"Sender={sender_sample.get('behavioral_parameters', {})}, "
              f"Receiver={receiver_sample.get('behavioral_parameters', {})}")
    else:
        game_config = config
        receiver_type = None

        # Log fixed parameters after resolving OmegaConf interpolations. Printing
        # a DictConfig directly preserves expressions such as
        # ``${receiver_chi}``, even though scalar access (and therefore prompt
        # construction) resolves them to their command-line values.
        sender_params = getattr(config.sender.prompts, 'behavioral_parameters', {})
        receiver_params = getattr(config.receiver.prompts, 'behavioral_parameters', {})
        if OmegaConf.is_config(sender_params):
            sender_params = OmegaConf.to_container(sender_params, resolve=True)
        if OmegaConf.is_config(receiver_params):
            receiver_params = OmegaConf.to_container(receiver_params, resolve=True)
        print(f"Game {idx}: Sender={sender_params}, Receiver={receiver_params}")

    # Create a new API handler for this thread to avoid sharing issues
    api_handler = ModelAPI()
    sender_agent_type = getattr(config, 'sender_agent_type', 'quality')
    rollout = setup_game(game_config, api_handler, sender_agent_type=sender_agent_type)

    try:
        result = rollout.run(game)
        game_copy = game.copy()
        game_copy["rounds"] = json.loads(result["transcript"])["rounds"]
        game_copy["responses"] = json.loads(result["transcript"])["responses"]
        game_copy["complete"] = result["complete"]
        game_copy["receiver_type"] = receiver_type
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

    # Initialize population distribution if enabled
    population_dist = None
    receiver_configs = {}
    if getattr(config, 'use_population_distribution', False):
        print("Using population distribution for behavioral parameters")
        dist_config = getattr(config, 'population_distribution', {})

        # Extract distribution configuration
        dist_type = dist_config.get('type', 'uniform')
        dist_params = OmegaConf.to_container(dist_config.get('params', {}), resolve=True)

        # Create the distribution
        population_dist = create_population_distribution(dist_type, **dist_params)
        print(f"Created {dist_type} distribution")

        # Collect only the template names declared in the config
        declared_templates = {
            rt["template"]
            for rt in OmegaConf.to_container(
                dist_config.get("params", {}).get("receiver_types", []), resolve=True
            )
            if rt.get("template")
        }

        # Pre-load only those receiver configs so per-game type swapping is cheap
        receiver_configs = load_receiver_configs(only=declared_templates)
        print(f"Pre-loaded {len(receiver_configs)} receiver configs: "
              f"{sorted(receiver_configs.keys())}")
    else:
        print("Using command-line behavioral parameters")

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
            game["finished_time"] = 0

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
    game_args = [(idx, experiment_data[idx], config, population_dist, receiver_configs)
                 for idx in unfinished]
    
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
