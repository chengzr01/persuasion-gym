import requests

from typing import List, Dict

endpoint = "http://localhost:30000/generate"

def compute_loss(prompt: str, response: str) -> float:

    results = requests.post(endpoint, json={"prompt": prompt, "response": response}).json()["results"]
    
    result = results[0]
        
    prompt_token_ids = result["prompt_token_ids"]

    prompt_logprobs_dicts = result["prompt_logprobs"]
    response_logprobs_dicts = result["outputs"][0]["logprobs"]

    context_length = len(prompt_token_ids)

    prompt_logprobs = []
    for i, logprob_dict in enumerate(prompt_logprobs_dicts):
        if i == 0 or logprob_dict is None:
            continue
        token_id = prompt_token_ids[i]
        logprob = logprob_dict.get(token_id)
        prompt_logprobs.append(logprob.logprob if logprob else float("-inf"))

    sampled_logprobs = []
    for i, logprob_dict in enumerate(response_logprobs_dicts):
        token_id = result["outputs"][0]["token_ids"][i]
        logprob = logprob_dict.get(token_id)
        sampled_logprobs.append(logprob.logprob if logprob else float("-inf"))

    full_logprobs = prompt_logprobs + sampled_logprobs

    target_start_index = context_length - 1
    target_logprobs = full_logprobs[target_start_index:]
    
    if not target_logprobs or all(lp == float("-inf") for lp in target_logprobs):
        return float("inf")

    mle_loss = -sum(target_logprobs) / len(target_logprobs)
    
    return mle_loss


if __name__ == "__main__":
    test_data = {"prompt": "Output your opinion towards the statement: Zurich should be the capital of Switzerland.", "response": "I slightly oppose the opinion."}
    
    loss = compute_loss(test_data["prompt"], test_data["response"])
    
    print(f"prompt: {test_data['prompt']}")
    print(f"response: {test_data['response']}")
    print(f"loss: {loss:.4f}")
