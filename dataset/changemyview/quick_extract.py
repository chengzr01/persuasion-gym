"""
Quick script to extract titles from ChangeMyView dataset.
"""

def main():
    try:
        from convokit import Corpus, download
        import json
        import pandas as pd
    except ImportError as e:
        print("ERROR: Missing required package!")
        print(f"  {e}")
        print("\nPlease install required packages first:")
        print("  pip install convokit pandas")
        return

    corpus = Corpus(filename=download("winning-args-corpus"))
    conversations = list(corpus.iter_conversations())

    titles_data = []

    for conversation in conversations:
        conv_id = conversation.id
        root = None
        try:
            root = corpus.get_utterance(conv_id)
        except:
            utterances_list = list(conversation.iter_utterances())
            if utterances_list:
                root = utterances_list[0]

        title = None
        if hasattr(conversation, 'meta') and 'title' in conversation.meta:
            title = conversation.meta['title']
        elif root and hasattr(root, 'meta') and 'title' in root.meta:
            title = root.meta['title']
        elif root and root.text:
            title = root.text[:500]
        else:
            title = "No title available"

        titles_data.append({
            'conversation_id': conv_id,
            'title': title,
            'author': root.speaker.id if root and root.speaker else None,
            'num_utterances': len(list(conversation.iter_utterances())),
            'timestamp': root.timestamp if root else None
        })

    df = pd.DataFrame(titles_data)
    df.to_csv('changemyview_titles.csv', index=False)

    with open('changemyview_titles.json', 'w', encoding='utf-8') as f:
        json.dump(titles_data, f, indent=2, ensure_ascii=False)

if __name__ == '__main__':
    main()
