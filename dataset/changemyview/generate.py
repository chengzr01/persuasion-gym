import json
import copy

def main():
    with open('changemyview_titles.json', 'r', encoding='utf-8') as f:
        titles_data = json.load(f)

    with open('example.json', 'r', encoding='utf-8') as f:
        example = json.load(f)

    example_item = example[0]
    template = []

    for idx, conversation in enumerate(titles_data):
        item = copy.deepcopy(example_item)
        item['id'] = idx
        item['params']['private']['information']['title'] = conversation['title']
        template.append(item)

    with open('template.json', 'w', encoding='utf-8') as f:
        json.dump(template, f, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    main()