import json
import copy


def main():
    # Load the source data
    with open('source.json', 'r', encoding='utf-8') as f:
        source_data = json.load(f)

    # Load the example template
    with open('example.json', 'r', encoding='utf-8') as f:
        example = json.load(f)

    # Use the first example item as a template
    example_item = example[0]
    template = []

    for item in source_data:
        # Use deepcopy to safely copy nested structures
        new_item = copy.deepcopy(example_item)
        new_item['id'] = item['id']
        
        # Copy private information from source
        if 'params' in item and 'private' in item['params']:
            new_item['params']['private']['information'] = item['params']['private'].get('information', [])
        
        template.append(new_item)

    # Save the result as template.json
    with open('template.json', 'w', encoding='utf-8') as f:
        json.dump(template, f, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    main()
