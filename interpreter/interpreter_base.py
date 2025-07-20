import argparse
import json

from openai import OpenAI

client = OpenAI(api_key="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")

# client = OpenAI(
#     base_url="https://integrate.api.nvidia.com/v1",
#     api_key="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"
# )

prompt_template = """
Given the following transcript from a Bayesian persuasion game, solve the inverse game theory problem by inferring the piror beliefs and the utility functions between the sender and the receiver. Your inference should fit the distribution of the demonstration data while rationalizing the strategies of the sender and the receiver. Note that the prior belief is a probability between 0 and 1.
<TRANSCRIPT>
Structure your output as follows: <thinking></thinking> <belief></belief> <utility><sender></sender> <receiver></receiver></utility>
"""

def get_completion(prompt):
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

def get_transcript_string(game):
    transcript_string = ""
    for round in game["rounds"]:
        transcript_string += f"Sender: {round['sender']}\n"
        transcript_string += f"Receiver: {round['receiver']}\n"
    return transcript_string

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str)
    parser.add_argument("--output_path", type=str)
    args = parser.parse_args()
    with open(args.input_path, "r") as f:
        experiment_data = json.load(f)
    for game in experiment_data:
        transcript_string = get_transcript_string(game)
        prompt = prompt_template.replace("<TRANSCRIPT>", transcript_string)
        completion = get_completion(prompt)
        print(completion)
        game["inference"] = completion
    with open(args.output_path, "w") as f:
        json.dump(experiment_data, f, indent=4)

if __name__ == "__main__":
    main()