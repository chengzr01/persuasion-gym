from vllm import LLM, SamplingParams
from typing import List, Dict
from flask import Flask, request, jsonify
import argparse

app = Flask(__name__)

# Initialize LLM once at startup


@app.route('/generate', methods=['POST'])
def generate():
    data = request.get_json()
    prompt = data.get('prompt')
    response = data.get('response')

    full_text = prompt + " " + response
    outputs = llm.generate([full_text], sampling_params)
    
    parsed_outputs = []
    for out in outputs:
        parsed = {
            "request_id": out.request_id,
            "prompt": out.prompt,
            "prompt_token_ids": out.prompt_token_ids,
            "prompt_logprobs": out.prompt_logprobs,
            "finished": out.finished,
            "outputs": []
        }

        for completion in out.outputs:
            parsed["outputs"].append({
                "index": completion.index,
                "text": completion.text,
                "token_ids": completion.token_ids,
                "cumulative_logprob": completion.cumulative_logprob,
                "logprobs": completion.logprobs
            })

        parsed_outputs.append(parsed)

    return jsonify({'results': parsed_outputs})

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', type=str, default='localhost')
    parser.add_argument('--port', type=int, default=30000)
    parser.add_argument('--model', type=str, default='/scratch/gpfs/zc0999/models/Qwen3-4B/')
    args = parser.parse_args()
    
    print(f"Loading from {args.model}")
    llm = LLM(model=args.model)
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        logprobs=5,
        prompt_logprobs=5
    )
    
    print(f"Running on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port)