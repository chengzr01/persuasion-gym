"""
Quick script to extract titles from ChangeMyView dataset.
Simpler version with inline instructions.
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

    print("="*80)
    print("CHANGEMYVIEW DATASET - TITLE EXTRACTION")
    print("="*80)

    # Download corpus
    print("\n[1/4] Downloading winning-args-corpus from ConvoKit...")
    print("      (This may take a few minutes on first run)")
    corpus = Corpus(filename=download("winning-args-corpus"))
    print("      ✓ Download complete!")

    # Get basic stats
    conversations = list(corpus.iter_conversations())
    utterances = list(corpus.iter_utterances())
    print(f"\n[2/4] Corpus loaded:")
    print(f"      - {len(conversations):,} conversations")
    print(f"      - {len(utterances):,} total utterances")

    # Extract titles
    print("\n[3/4] Extracting titles from conversations...")
    titles_data = []

    for i, conversation in enumerate(conversations):
        if (i + 1) % 500 == 0:
            print(f"      Processing {i+1}/{len(conversations)}...")

        conv_id = conversation.id

        # Get the root utterance (original post)
        root = None
        try:
            # Try to get utterance with same ID as conversation
            root = corpus.get_utterance(conv_id)
        except:
            # If that fails, get the first utterance from the conversation
            utterances_list = list(conversation.iter_utterances())
            if utterances_list:
                root = utterances_list[0]

        # Try multiple ways to get the title
        title = None
        if hasattr(conversation, 'meta') and 'title' in conversation.meta:
            title = conversation.meta['title']
        elif root and hasattr(root, 'meta') and 'title' in root.meta:
            title = root.meta['title']
        elif root and root.text:
            title = root.text[:200]  # First 200 chars as fallback
        else:
            title = "No title available"

        titles_data.append({
            'conversation_id': conv_id,
            'title': title,
            'author': root.speaker.id if root and root.speaker else None,
            'num_utterances': len(list(conversation.iter_utterances())),
            'timestamp': root.timestamp if root else None
        })

    # Save results
    print(f"\n[4/4] Saving results...")

    # Save to CSV
    df = pd.DataFrame(titles_data)
    df.to_csv('changemyview_titles.csv', index=False)
    print("      ✓ Saved to: changemyview_titles.csv")

    # Save to JSON
    with open('changemyview_titles.json', 'w', encoding='utf-8') as f:
        json.dump(titles_data, f, indent=2, ensure_ascii=False)
    print("      ✓ Saved to: changemyview_titles.json")

    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Total conversations extracted: {len(titles_data):,}")
    print(f"Average utterances per conversation: {df['num_utterances'].mean():.1f}")
    print(f"Median utterances per conversation: {df['num_utterances'].median():.0f}")
    print(f"Max utterances in one conversation: {df['num_utterances'].max():,}")

    # Show sample titles
    print("\n" + "="*80)
    print("SAMPLE TITLES (first 5)")
    print("="*80)
    for i, row in df.head(5).iterrows():
        title = row['title'][:100] + '...' if len(row['title']) > 100 else row['title']
        print(f"\n{i+1}. {title}")
        print(f"   ID: {row['conversation_id']}, Utterances: {row['num_utterances']}")

    print("\n" + "="*80)
    print("DONE! Check the generated files for full results.")
    print("="*80)


if __name__ == '__main__':
    main()
