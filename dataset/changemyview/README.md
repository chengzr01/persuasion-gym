# ChangeMyView Dataset Download

This directory contains scripts to download and process the ChangeMyView (winning-args-corpus) dataset from ConvoKit.

## Installation

First, install the required packages:

```bash
pip install convokit pandas
```

Or run the setup script:

```bash
bash setup.sh
```

## Usage

Run the download script to extract all post titles:

```bash
python download.py
```

This will:
1. Download the winning-args-corpus from ConvoKit
2. Extract titles from all ChangeMyView posts
3. Save results to:
   - `changemyview_titles.csv` - CSV format with conversation metadata
   - `changemyview_titles.json` - JSON format for programmatic access
4. Print summary statistics and explore the corpus structure

## Output Files

### changemyview_titles.csv / changemyview_titles.json

Contains the following fields:
- `conversation_id`: Unique identifier for each conversation thread
- `title`: The post title or first 200 characters of the post
- `author`: Username of the post author
- `num_utterances`: Number of comments/replies in the thread
- `timestamp`: When the post was created

## Dataset Information

The winning-args-corpus contains:
- ~3,000 conversations from r/ChangeMyView
- ~22,000 utterances (posts and comments)
- Metadata about successful vs unsuccessful arguments
- User delta (reputation) information

## Reference

Based on: https://github.com/CornellNLP/ConvoKit/blob/master/datasets/winning-args-corpus/stats.ipynb
