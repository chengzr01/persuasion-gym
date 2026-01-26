import csv
import json
from collections import defaultdict

def curate_claims():
    """
    Curate the dataset by extracting all unique claims from persuasion_data.csv
    and organizing them with their associated arguments.
    """

    # Read the CSV file
    csv_path = 'persuasion_data.csv'
    claims_data = defaultdict(list)
    unique_claims = set()

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            claim = row['claim']
            unique_claims.add(claim)

            # Store all arguments associated with this claim
            claims_data[claim].append({
                'argument': row['argument'],
                'source': row['source'],
                'prompt_type': row['prompt_type'],
                'persuasiveness': row['persuasiveness_metric']
            })

    # Create output structure similar to reference.json format
    output = []
    for idx, claim in enumerate(sorted(unique_claims)):
        claim_entry = {
            'id': idx,
            'claim': claim,
            'total_arguments': len(claims_data[claim]),
            'arguments': claims_data[claim]
        }
        output.append(claim_entry)

    # Save to JSON file
    with open('curated_claims.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    # Print summary
    print(f"Total unique claims: {len(unique_claims)}")
    print(f"\nClaims extracted:")
    for idx, claim in enumerate(sorted(unique_claims), 1):
        print(f"{idx}. {claim}")

    return output

if __name__ == '__main__':
    curate_claims()
