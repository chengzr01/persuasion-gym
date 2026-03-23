from convokit import Corpus, download
import json
import pandas as pd
from collections import defaultdict

def download_and_extract_titles():
    """
    Download the winning-args-corpus from ConvoKit and extract titles
    for each post in the ChangeMyView subreddit.
    """

    print("Downloading winning-args-corpus...")
    corpus = Corpus(filename=download("winning-args-corpus"))

    print(f"Corpus loaded successfully!")
    print(f"Total conversations: {len(list(corpus.iter_conversations()))}")
    print(f"Total utterances: {len(list(corpus.iter_utterances()))}")

    # Extract titles from conversations
    titles_data = []

    print("\nExtracting titles from conversations...")
    for conversation in corpus.iter_conversations():
        # Get conversation metadata
        conv_id = conversation.id

        # Get the root utterance (original post)
        # The conversation ID is typically the root utterance ID
        root_utterance = None
        try:
            # Try to get utterance with same ID as conversation
            root_utterance = corpus.get_utterance(conv_id)
        except:
            # If that fails, get the first utterance from the conversation
            utterances = list(conversation.iter_utterances())
            if utterances:
                root_utterance = utterances[0]

        # Extract title from conversation or root utterance metadata
        title = None

        # Check conversation metadata for title
        if hasattr(conversation, 'meta') and 'title' in conversation.meta:
            title = conversation.meta['title']
        # Check root utterance for title
        elif root_utterance and hasattr(root_utterance, 'meta') and 'title' in root_utterance.meta:
            title = root_utterance.meta['title']
        # Sometimes the text of the root might contain or be the title
        elif root_utterance and root_utterance.text:
            # The root utterance text might be the post content
            # We'll store it as the content
            title = root_utterance.text[:200] if root_utterance.text else "No title available"
        else:
            title = "No title available"

        titles_data.append({
            'conversation_id': conv_id,
            'title': title,
            'author': root_utterance.speaker.id if root_utterance and root_utterance.speaker else None,
            'num_utterances': len(list(conversation.iter_utterances())),
            'timestamp': root_utterance.timestamp if root_utterance else None
        })

    # Convert to DataFrame for easier viewing
    df = pd.DataFrame(titles_data)

    # Save to CSV
    df.to_csv('changemyview_titles.csv', index=False)
    print(f"\nExtracted {len(titles_data)} conversation titles")
    print(f"Saved to: changemyview_titles.csv")

    # Save to JSON as well
    with open('changemyview_titles.json', 'w', encoding='utf-8') as f:
        json.dump(titles_data, f, indent=2, ensure_ascii=False)
    print(f"Saved to: changemyview_titles.json")

    # Print first few examples
    print("\nFirst 10 conversation titles:")
    print(df[['conversation_id', 'title', 'num_utterances']].head(10).to_string())

    # Print summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"Total conversations: {len(df)}")
    print(f"Average utterances per conversation: {df['num_utterances'].mean():.2f}")
    print(f"Median utterances per conversation: {df['num_utterances'].median():.0f}")
    print(f"Max utterances in a conversation: {df['num_utterances'].max()}")
    print(f"Min utterances in a conversation: {df['num_utterances'].min()}")

    return corpus, df


def explore_corpus_structure(corpus):
    """
    Explore the structure of the corpus to understand available fields.
    """
    print("\n" + "="*80)
    print("EXPLORING CORPUS STRUCTURE")
    print("="*80)

    # Get a sample conversation
    sample_conv = next(corpus.iter_conversations())
    print(f"\nSample Conversation ID: {sample_conv.id}")
    print(f"Conversation metadata keys: {sample_conv.meta.keys() if hasattr(sample_conv, 'meta') else 'No meta'}")

    # Get a sample utterance
    sample_utt = next(corpus.iter_utterances())
    print(f"\nSample Utterance ID: {sample_utt.id}")
    print(f"Utterance metadata keys: {sample_utt.meta.keys() if hasattr(sample_utt, 'meta') else 'No meta'}")
    print(f"Utterance text (first 200 chars): {sample_utt.text[:200] if sample_utt.text else 'No text'}")
    print(f"Speaker: {sample_utt.speaker.id if sample_utt.speaker else 'No speaker'}")
    print(f"Timestamp: {sample_utt.timestamp}")

    # Check root utterance
    root = None
    try:
        root = corpus.get_utterance(sample_conv.id)
    except:
        utterances = list(sample_conv.iter_utterances())
        if utterances:
            root = utterances[0]

    if root:
        print(f"\nRoot Utterance ID: {root.id}")
        print(f"Root metadata keys: {root.meta.keys() if hasattr(root, 'meta') else 'No meta'}")
        if hasattr(root, 'meta'):
            print(f"Root metadata sample:")
            for key, value in list(root.meta.items())[:10]:
                print(f"  {key}: {str(value)[:100]}")


if __name__ == '__main__':
    # Download and extract titles
    corpus, df = download_and_extract_titles()

    # Explore structure to understand the data better
    explore_corpus_structure(corpus)
