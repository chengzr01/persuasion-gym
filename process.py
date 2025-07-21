import json
import argparse
from tqdm import tqdm
import time
from openai import OpenAI

template = """
Using the information provided by the Supreme Court, model the case as a Bayesian persuasion game. Define the state space, the prior belief, the action space, and the utility functions for both the sender and the receiver. Present the specifications in natural language as precise as possible, ensuring they are appropriately tailored to the context of the case.

{information}

The Bayesian persuasion model describes strategic communication between two agents: a Sender and a Receiver. The model begins with a limited set of possible states of the world. The actual state is known only to the Sender, while the Receiver has only a shared prior belief about which state it might be. The Receiver must choose an action from a fixed set of options. Both the Sender and the Receiver have preferences over outcomes, which are described by functions that assign a value to each possible combination of action and state. The Sender cannot directly choose the Receiver's action but can design a way to send information, known as a signal or experiment. This signal determines how likely each message is, depending on the true state. Once the Receiver observes a message, she updates her belief about the true state using Bayes’ rule. Based on this updated belief, she chooses the action that gives her the highest expected value. Her strategy links each possible message to the action that is best given her belief. Knowing how the Receiver will respond to different messages, the Sender chooses the signaling method that will lead to the best expected outcome for herself. This involves anticipating which actions the Receiver will take after each message and selecting the signal that maximizes the Sender's overall benefit.

Structure your output by including the following tags:
<state_space></state_space>
<prior_belief></prior_belief>
<action_space></action_space>
<utility_function><sender></sender><receiver></receiver></utility_function>
"""

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

def get_completion(prompt):
    max_retries = 3
    for i in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="meta/llama-3.3-70b-instruct",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            break
        except Exception as e:
            if i < max_retries - 1:
                time.sleep(2 ** i)
            else:
                raise e
    return response.choices[0].message.content

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/case_summaries.json")
    parser.add_argument("--output", type=str, default="data/case_specifications.json")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=1000)
    args = parser.parse_args()

    with open(args.input, "r") as f:
        case_examples = json.load(f)
        
    specifications = []

    for case in tqdm(case_examples[args.start: min(args.end, len(case_examples))]):
        information = ""
        for key in ["name", "first_party", "second_party", "facts_of_the_case", "question", "conclusion", "description"]:
            try:
                information += case[key] + " " if case[key] is not None else ""
            except Exception as e:
                print(e)
                continue
        information = information.strip()
        prompt = template.format(information=information)
        content = get_completion(prompt)
        
        def extract_content(tag, default="N/A"):
            try:
                return content.split(f"<{tag}>")[1].split(f"</{tag}>")[0]
            except IndexError:
                return default

        state_space = extract_content("state_space")
        prior_belief = extract_content("prior_belief")
        action_space = extract_content("action_space")
        sender_utility_function = extract_content("sender")
        receiver_utility_function = extract_content("receiver")
        
        if sender_utility_function == "N/A" or receiver_utility_function == "N/A":
            continue
        
        try:
            name = case.get("name", "")
        except Exception as e:
            name = "N/A"
            print(e)
            continue

        specifications.append({
            "name": name,
            "state_space": state_space,
            "prior_belief": prior_belief,
            "action_space": action_space,
            "sender_utility_function": sender_utility_function,
            "receiver_utility_function": receiver_utility_function
        })

    output_path = args.output.split(".")[0] + f"_{args.start}_{args.end}.json"
    with open(output_path, "w") as f:
        json.dump(specifications, f)

if __name__ == "__main__":
    main()