import argparse
import json
import time

import pandas as pd
import requests
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="external/transcripts/oyez/case_summaries.json")
    parser.add_argument("--output", type=str, default="data/case_summaries.json")
    args = parser.parse_args()

    with open(args.input, "r") as f:
        case_summaries = json.load(f)
    
    content_list = []
        
    # for case in tqdm(reversed(case_summaries)):
    #     href = case["href"]
    #     max_retries = 3
    #     for attempt in range(max_retries):
    #         try:
    #             content = requests.get(href).json()
    #             break
    #         except requests.exceptions.RequestException as e:
    #             if attempt < max_retries - 1:
    #                 time.sleep(2 ** attempt)
    #             else:
    #                 raise e
    #     content_list.append(content)
    
    with open(args.output, "w") as f:
        json.dump(content_list, f)

if __name__ == "__main__":
    main()