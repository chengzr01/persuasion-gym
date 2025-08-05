import argparse
import json
import os

from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="external/transcripts/specifications")
    parser.add_argument("--output", type=str, default="data/templates/transcripts.json")
    args = parser.parse_args()

    template = []
    
    for file_name in os.listdir(args.input):
        with open(os.path.join(args.input, file_name), "r") as f:
            specifications = json.load(f)
        for id, specification in tqdm(enumerate(specifications)):
            template.append({
                "id": id,
                "params": {
                    "public": {
                        "name": specification["name"],
                        "state_space": specification["state_space"],
                        "prior_belief": specification["prior_belief"],
                        "action_space": specification["action_space"],
                        "sender_utility_function": specification["sender_utility_function"],
                        "receiver_utility_function": specification["receiver_utility_function"],    
                    },
                    "private": {},
                },
                "rounds": [],
                "responses": [],
                "complete": True,
            })
        
    with open(args.output, "w") as f:
        json.dump(template, f, indent=4)

if __name__ == "__main__":
    main()