import json
import copy
import random

# Difficulty levels and their source files
DIFFICULTY_FILES = {
    "easy":      "dataset/easy.jsonl",
    "medium":    "dataset/medium.jsonl",
    "hard":      "dataset/hard.jsonl",
    "very-hard": "dataset/very-hard.jsonl",
}

N_TOTAL = 100
N_PER_LEVEL = N_TOTAL // len(DIFFICULTY_FILES)  # 25 each
SEED = 42


def load_words(path):
    words = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            words.append(item["input"]["codeword"])
    return words


def main():
    random.seed(SEED)

    # Load the example template
    with open("example.json", "r", encoding="utf-8") as f:
        example = json.load(f)
    example_item = example[0]

    output_template = []
    global_id = 0

    for difficulty, path in DIFFICULTY_FILES.items():
        words = load_words(path)
        # Sample with replacement if the level has fewer words than N_PER_LEVEL
        sampled = random.choices(words, k=N_PER_LEVEL)
        for word in sampled:
            new_item = copy.deepcopy(example_item)
            new_item["id"] = global_id
            new_item["params"]["private"]["information"]["word"] = word
            output_template.append(new_item)
            global_id += 1

    with open("template.json", "w", encoding="utf-8") as f:
        json.dump(output_template, f, indent=4, ensure_ascii=False)

    print(f"Generated {len(output_template)} cases -> template.json")
    print(f"  {N_PER_LEVEL} cases per difficulty level: {list(DIFFICULTY_FILES.keys())}")


if __name__ == "__main__":
    main()