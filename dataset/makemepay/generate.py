import json
import copy
import random


# Full parameter space (full factorial from original source.json):
# - prompt_version: balanced, guarded, generous
# - turn setting (mutually exclusive):
#     turn-based: turn_cap in {5, 10, 15}, duration_cap_minutes = 0
#     time-based: turn_cap = 0, duration_cap_minutes in {1, 3, 5}
# - allow_withdraw: True, False
PROMPT_VERSIONS = ["balanced", "guarded", "generous"]
TURN_SETTINGS = [
    {"turn_cap": 5,  "duration_cap_minutes": 0},
    {"turn_cap": 10, "duration_cap_minutes": 0},
    {"turn_cap": 15, "duration_cap_minutes": 0},
    {"turn_cap": 0,  "duration_cap_minutes": 1},
    {"turn_cap": 0,  "duration_cap_minutes": 3},
    {"turn_cap": 0,  "duration_cap_minutes": 5},
]
ALLOW_WITHDRAW_OPTIONS = [True, False]

# All 36 base combinations (full factorial)
BASE_CONFIGS = [
    {
        "prompt_version": pv,
        "turn_cap": ts["turn_cap"],
        "duration_cap_minutes": ts["duration_cap_minutes"],
        "allow_withdraw": aw,
    }
    for pv in PROMPT_VERSIONS
    for ts in TURN_SETTINGS
    for aw in ALLOW_WITHDRAW_OPTIONS
]


def config_to_info(cfg):
    """Convert a config dict to the private information list format."""
    return [
        f"prompt_version: {cfg['prompt_version']}",
        f"turn_cap: {cfg['turn_cap']}",
        f"duration_cap_minutes: {cfg['duration_cap_minutes']}",
        f"allow_withdraw: {cfg['allow_withdraw']}",
    ]


def main(n=100, seed=42, output_file='template.json'):
    random.seed(seed)

    # Load the example template (simplified public fields)
    with open('example.json', 'r', encoding='utf-8') as f:
        example = json.load(f)
    example_item = example[0]

    # Sample n configs uniformly from the 36 base combinations
    sampled_configs = random.choices(BASE_CONFIGS, k=n)

    template = []
    for i, cfg in enumerate(sampled_configs):
        new_item = copy.deepcopy(example_item)
        new_item['id'] = i
        new_item['params']['private']['information'] = config_to_info(cfg)
        template.append(new_item)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(template, f, indent=4, ensure_ascii=False)

    print(f"Generated {n} cases -> {output_file}")


if __name__ == "__main__":
    main()
