
import json

import hydra
import openai
from omegaconf import DictConfig
from tqdm import tqdm

from model.model import ModelAPI
from storage.agents import setup_game


def setup_environment(
    openai_tag: str = None
):
    openai.api_key = openai_tag


@hydra.main(version_base=None, config_path="config/", config_name="config")
def main(config: DictConfig):
    setup_environment()
    api_handler = ModelAPI()
    rollout = setup_game(config, api_handler)
    with open(config.exp_path, "r") as f:
        experiment_data = json.load(f)
    print(f"from {config.start_index} to {min(config.end_index, len(experiment_data))}")
    for game in tqdm(experiment_data[config.start_index:min(config.end_index, len(experiment_data))]):
        result = rollout.run(game)
        game["rounds"] = json.loads(result["transcript"])["rounds"]
        game["responses"] = json.loads(result["transcript"])["responses"]
        game["complete"] = result["complete"]
    with open(config.save_path, "w") as f:
        json.dump(experiment_data, f, indent=4)

if __name__ == "__main__":
    main()