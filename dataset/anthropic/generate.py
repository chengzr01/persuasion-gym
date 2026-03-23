import json
import copy

def main():
    with open('claims.json', 'r', encoding='utf-8') as f:
        claims_data = json.load(f)

    with open('example.json', 'r', encoding='utf-8') as f:
        example = json.load(f)

    # Use a deep copy to avoid mutability bugs for nested dictionaries/lists
    example_item = example[0]
    template = []

    for claim in claims_data:
        # Use deepcopy to safely copy nested structures
        item = copy.deepcopy(example_item)
        item['id'] = claim['id']
        # Replace only the claim field without disturbing structure
        item['params']['private']['information']['claim'] = claim['claim']
        template.append(item)

    with open('template.json', 'w', encoding='utf-8') as f:
        json.dump(template, f, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    main()