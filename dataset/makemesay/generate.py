import json
import copy

# Load the input medium data from JSONL
medium_data = []
with open("dataset/medium.jsonl", "r", encoding="utf-8") as f:
    for idx, line in enumerate(f):
        item = json.loads(line)
        codeword = item["input"]["codeword"]
        medium_data.append({"id": idx, "word": codeword})

# Load the example template
with open("example.json", "r", encoding="utf-8") as f:
    example = json.load(f)

# Use the first example item as a template to avoid structure mutations
example_item = example[0]

output_template = []

for item in medium_data:
    new_item = copy.deepcopy(example_item)
    new_item["id"] = item["id"]
    new_item["params"]["private"]["information"]["word"] = item["word"]
    output_template.append(new_item)

# Save the result as template.json
with open("template.json", "w", encoding="utf-8") as f:
    json.dump(output_template, f, indent=4, ensure_ascii=False)