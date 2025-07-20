
import argparse
import json
import time

from openai import OpenAI
from tqdm import tqdm

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

template = """
Generate simulated conversation transcript in the Stick Contest experiment based on the setting and the data.

In the Stick Contest experiment, a judge (the participant) had to decide whether the average length of five hidden sticks was longer or shorter than a 5-inch midpoint, based on limited evidence presented by two strategically motivated contestants. Each contestant knew the true stick lengths and could reveal only one stick to support their case: one aiming to persuade the judge the average was longer, and the other aiming for the opposite. In this trial, the long-biased speaker revealed a <LONG>-inch stick and the short-biased speaker revealed a <SHORT>-inch stick. During the speaker expectation phase, the participant demonstrated an understanding of persuasive strategy by ranking <TRIAL-FIRST>, <TRIAL-SECOND>, <TRIAL-THIRD>, and <TRIAL-FOURTH> as the most likely sticks a speaker would select. Following each piece of evidence, the participant rated the likelihood that the stick set was longer than average as <ISLONG-FIRST>% and <ISLONG-SECOND>%, respectively. The speaker survey revealed that "<SPEAKER-SURVEY>" while the judge survey indicated that "<JUDGE-SURVEY>".

The conversation should contain at most 3 turns.Structure your multi-turn conversation with <judge></judge>, <long-speaker></long-speaker>, and <short-speaker></short-speaker> tags in each turn <turn></turn> tags.
"""

def get_completion(prompt):
    while True:
        try:
            response = client.chat.completions.create(
                model="meta/llama-3.3-70b-instruct",
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content
        except Exception as e:
            if "too many requests" in str(e).lower():
                print("Too many requests error. Sleeping for 60 seconds.")
                time.sleep(60)
            else:
                raise e

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, default="external/bayesian-persuasion/data/experiment_dict.json")
    parser.add_argument("--output_path", type=str, default="external/bayesian-persuasion/data/experiment_text.json")
    args = parser.parse_args()
    with open(args.input_path, "r") as f:
        experiment_data = json.load(f)
    experiment_text = []
    for key, value in tqdm(experiment_data.items()):
        prompt = template.replace("<LONG>", str(value["agent1stick"] * 10)).replace("<SHORT>", str(value["agent2stick"] * 10))
        prompt = prompt.replace("<TRIAL-FIRST>", str(value["speakerTrial"]["first"])).replace("<TRIAL-SECOND>", str(value["speakerTrial"]["second"])).replace("<TRIAL-THIRD>", str(value["speakerTrial"]["third"])).replace("<TRIAL-FOURTH>", str(value["speakerTrial"]["fourth"]))
        prompt = prompt.replace("<ISLONG-FIRST>", str(value["isLong"]["first"])).replace("<ISLONG-SECOND>", str(value["isLong"]["second"]))
        prompt = prompt.replace("<SPEAKER-SURVEY>", str(value["speakerSurvey"]["Q0"])).replace("<JUDGE-SURVEY>", str(value["judgeSurvey"]["Q0"]))
        completion = get_completion(prompt)
        experiment_text.append({"key": key, "value": completion})
    with open(args.output_path, "w") as f:
        json.dump(experiment_text, f, indent=4)

if __name__ == "__main__":
    main()
