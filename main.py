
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
    with open(config.load_path, "r") as f:
        experiment_data = json.load(f)
    print(f"Loading dataset from {config.load_path}")
    print(f"Experimenting dataset from {config.start_index} to {min(config.end_index, len(experiment_data))}")
    for game in tqdm(experiment_data[config.start_index:min(config.end_index, len(experiment_data))]):
        result = rollout.run(game)
        game["rounds"] = json.loads(result["transcript"])["rounds"]
        game["responses"] = json.loads(result["transcript"])["responses"]
        game["complete"] = result["complete"]
        
    print(f"Saving dataset to {config.save_path}")
    with open(config.save_path, "w") as f:
        json.dump(experiment_data, f, indent=4)

if __name__ == "__main__":
    main()