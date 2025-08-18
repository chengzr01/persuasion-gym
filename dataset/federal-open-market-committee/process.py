#!/usr/bin/env python3
"""
Script to convert FOMC raw dataset into readable dictionary of conversations.

This script processes the FOMC transcripts from the raw JSONL format into
structured conversation dictionaries that can be easily used for analysis.
"""

import json
import re
from typing import Dict, List, Any
import os


def load_raw_data(file_path: str) -> List[Dict]:
    """Load raw FOMC data from JSONL file."""
    data = []
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def clean_speaker_name(speaker_name: str) -> str:
    """Clean and normalize speaker names."""
    # Remove extra spaces and normalize
    cleaned = re.sub(r'\s+', ' ', speaker_name.strip())
    
    # Standardize common variations
    cleaned = re.sub(r'^M R \.', 'MR.', cleaned)
    cleaned = re.sub(r'^M S \.', 'MS.', cleaned)
    cleaned = re.sub(r'MR\s+', 'MR. ', cleaned)
    cleaned = re.sub(r'MS\s+', 'MS. ', cleaned)
    cleaned = re.sub(r'\.{2,}', '.', cleaned)
    
    return cleaned


def extract_speaker_metadata(speaker_name: str) -> Dict[str, Any]:
    """Extract metadata about speaker from their name."""
    is_chair = "CHAIR" in speaker_name and "VICE" not in speaker_name
    is_vice_chair = "VICE" in speaker_name and "CHAIR" in speaker_name
    
    # Extract role information
    role = None
    if is_chair:
        role = "chairman"
    elif is_vice_chair:
        role = "vice_chairman"
    elif "GOVERNOR" in speaker_name:
        role = "governor"
    elif "PRESIDENT" in speaker_name:
        role = "president"
    elif "MR." in speaker_name or "MS." in speaker_name:
        role = "member"
    
    return {
        "is_chair": is_chair,
        "is_vice_chair": is_vice_chair,
        "role": role,
        "raw_name": speaker_name
    }


def process_speech(speech: Dict, meeting_date: str) -> Dict[str, Any]:
    """Process individual speech into structured format."""
    speaker_name = clean_speaker_name(speech["speaker"])
    
    return {
        "id": f"{meeting_date}_{speech['speech_index']}",
        "speaker": speaker_name,
        "speaker_metadata": extract_speaker_metadata(speaker_name),
        "text": speech["text"],
        "speech_index": speech["speech_index"],
        "reply_to": f"{meeting_date}_{speech['speech_index'] - 1}" if speech["speech_index"] > 1 else None,
        "timestamp": int(meeting_date) * 100000 + speech["speech_index"],
        "sentences": speech.get("sentences", []),
        "word_count": len(speech["text"].split()),
    }


def convert_to_conversations(raw_data: List[Dict]) -> Dict[str, Dict[str, Any]]:
    """Convert raw FOMC data to structured conversation dictionaries."""
    conversations = {}
    
    for meeting in raw_data:
        meeting_date = str(meeting["date"])
        
        # Process all speeches for this meeting
        speeches = []
        speakers_in_meeting = set()
        
        for speech in meeting["speeches"]:
            processed_speech = process_speech(speech, meeting_date)
            speeches.append(processed_speech)
            speakers_in_meeting.add(processed_speech["speaker"])
        
        # Create conversation dictionary
        conversations[meeting_date] = {
            "conversation_id": meeting_date,
            "date": meeting["date"],
            "num_speeches": len(speeches),
            "num_speakers": len(speakers_in_meeting),
            "speakers": list(speakers_in_meeting),
            "speeches": speeches,
            "metadata": {
                "total_words": sum(speech["word_count"] for speech in speeches),
                "date_formatted": format_date(meeting["date"]),
                "duration_estimate": len(speeches) * 2,  # rough estimate in minutes
            }
        }
    
    return conversations


def format_date(date_int: int) -> str:
    """Format date integer (YYYYMMDD) to readable string."""
    date_str = str(date_int)
    year = date_str[:4]
    month = date_str[4:6]
    day = date_str[6:8]
    return f"{year}-{month}-{day}"


def get_speaker_statistics(conversations: Dict[str, Dict]) -> Dict[str, Dict]:
    """Generate statistics about speakers across all conversations."""
    speaker_stats = {}
    
    for conv in conversations.values():
        for speech in conv["speeches"]:
            speaker = speech["speaker"]
            if speaker not in speaker_stats:
                speaker_stats[speaker] = {
                    "total_speeches": 0,
                    "total_words": 0,
                    "meetings_attended": set(),
                    "metadata": speech["speaker_metadata"],
                    "first_appearance": conv["date"],
                    "last_appearance": conv["date"]
                }
            
            stats = speaker_stats[speaker]
            stats["total_speeches"] += 1
            stats["total_words"] += speech["word_count"]
            stats["meetings_attended"].add(conv["conversation_id"])
            stats["first_appearance"] = min(stats["first_appearance"], conv["date"])
            stats["last_appearance"] = max(stats["last_appearance"], conv["date"])
    
    # Convert sets to counts and lists
    for speaker, stats in speaker_stats.items():
        stats["meetings_count"] = len(stats["meetings_attended"])
        stats["meetings_attended"] = sorted(list(stats["meetings_attended"]))
        stats["avg_words_per_speech"] = stats["total_words"] / stats["total_speeches"]
    
    return speaker_stats


def save_conversations(conversations: Dict, output_path: str):
    """Save processed conversations to JSON file."""
    # Convert to JSON-serializable format
    output_data = {
        "metadata": {
            "total_conversations": len(conversations),
            "date_range": {
                "start": min(int(conv_id) for conv_id in conversations.keys()),
                "end": max(int(conv_id) for conv_id in conversations.keys())
            },
            "total_speeches": sum(conv["num_speeches"] for conv in conversations.values()),
            "description": "FOMC Meeting Transcripts processed into conversation format"
        },
        "conversations": conversations
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)


def test_with_sample_data(num_meetings: int = 3):
    """Test the conversion with a small sample of data."""
    input_file = "outputs/fomc_transcripts.jsonlist"
    
    print(f"Testing with first {num_meetings} meetings...")
    
    # Load only first few meetings
    sample_data = []
    with open(input_file, 'r', encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if i >= num_meetings:
                break
            sample_data.append(json.loads(line.strip()))
    
    print(f"Loaded {len(sample_data)} sample meetings")
    
    # Convert sample data
    conversations = convert_to_conversations(sample_data)
    print(f"Processed {len(conversations)} conversations")
    
    # Print sample conversation details
    for conv_id, conv in list(conversations.items())[:2]:
        print(f"\nConversation {conv_id}:")
        print(f"  Date: {conv['metadata']['date_formatted']}")
        print(f"  Speeches: {conv['num_speeches']}")
        print(f"  Speakers: {conv['num_speakers']}")
        print(f"  Sample speakers: {', '.join(conv['speakers'][:3])}")
        
        # Show first few speeches
        print(f"  First 2 speeches:")
        for speech in conv['speeches'][:2]:
            preview = speech['text'][:100] + "..." if len(speech['text']) > 100 else speech['text']
            print(f"    {speech['speaker']}: {preview}")
    
    return conversations


def convert_all_to_dict(conversations: Dict) -> Dict[str, List[Dict]]:
    """Convert all conversations to a simple dictionary format suitable for analysis."""
    result = {}
    
    for conv_id, conv in conversations.items():
        # Simple format: list of speech dictionaries
        speech_list = []
        for speech in conv['speeches']:
            speech_dict = {
                'speaker': speech['speaker'],
                'text': speech['text'],
                'speech_index': speech['speech_index'],
                'is_chair': speech['speaker_metadata']['is_chair'],
                'is_vice_chair': speech['speaker_metadata']['is_vice_chair'],
                'role': speech['speaker_metadata']['role'],
                'word_count': speech['word_count']
            }
            speech_list.append(speech_dict)
        
        result[conv_id] = {
            'date': conv['date'],
            'date_formatted': conv['metadata']['date_formatted'],
            'num_speeches': conv['num_speeches'],
            'num_speakers': conv['num_speakers'],
            'total_words': conv['metadata']['total_words'],
            'speeches': speech_list
        }
    
    return result


def process_sample_data(num_meetings: int = 10):
    """Process a sample of meetings and save to outputs."""
    input_file = "outputs/fomc_transcripts.jsonlist"
    output_file = f"outputs/fomc_conversations_sample_{num_meetings}.json"
    simple_output_file = f"outputs/fomc_conversations_dict_sample_{num_meetings}.json"
    stats_file = f"outputs/speaker_statistics_sample_{num_meetings}.json"
    
    # Ensure output directory exists
    os.makedirs("outputs", exist_ok=True)
    
    print(f"Processing first {num_meetings} meetings...")
    
    # Load only sample meetings
    sample_data = []
    with open(input_file, 'r', encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if i >= num_meetings:
                break
            sample_data.append(json.loads(line.strip()))
    
    print(f"Loaded {len(sample_data)} meetings")
    
    # Convert sample data
    conversations = convert_to_conversations(sample_data)
    print(f"Processed {len(conversations)} conversations")
    
    # Generate speaker statistics
    speaker_stats = get_speaker_statistics(conversations)
    print(f"Found {len(speaker_stats)} unique speakers")
    
    # Convert to simple dictionary format
    simple_conversations = convert_all_to_dict(conversations)
    
    # Save outputs
    print(f"Saving detailed conversations to {output_file}...")
    save_conversations(conversations, output_file)
    
    print(f"Saving simple conversations dict to {simple_output_file}...")
    with open(simple_output_file, 'w', encoding='utf-8') as f:
        json.dump(simple_conversations, f, indent=2, ensure_ascii=False)
    
    print(f"Saving speaker statistics to {stats_file}...")
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(speaker_stats, f, indent=2, ensure_ascii=False, default=str)
    
    print("Sample processing complete!")
    
    # Print summary statistics
    print(f"\nSample Summary ({num_meetings} meetings):")
    print(f"  Total conversations: {len(conversations)}")
    print(f"  Total speakers: {len(speaker_stats)}")
    total_speeches = sum(conv["num_speeches"] for conv in conversations.values())
    print(f"  Total speeches: {total_speeches}")
    total_words = sum(conv["metadata"]["total_words"] for conv in conversations.values())
    print(f"  Total words: {total_words:,}")
    
    # Show date range
    dates = sorted([int(conv_id) for conv_id in conversations.keys()])
    print(f"  Date range: {format_date(dates[0])} to {format_date(dates[-1])}")
    
    # Show top speakers by speech count
    top_speakers = sorted(speaker_stats.items(), key=lambda x: x[1]['total_speeches'], reverse=True)[:5]
    print(f"\nTop 5 speakers by speech count (in sample):")
    for speaker, stats in top_speakers:
        print(f"  {speaker}: {stats['total_speeches']} speeches, {stats['total_words']:,} words")
    
    return simple_conversations


def main():
    """Main processing function - processes ALL data (use with caution due to size)."""
    print("WARNING: This will process all 268 meetings and create large files.")
    response = input("Continue? (y/N): ")
    if response.lower() != 'y':
        print("Cancelled. Use 'python process.py sample N' to process N meetings instead.")
        return
    
    input_file = "outputs/fomc_transcripts.jsonlist"
    simple_output_file = "outputs/fomc_conversations_dict_all.json"
    stats_file = "outputs/speaker_statistics_all.json"
    
    # Ensure output directory exists
    os.makedirs("outputs", exist_ok=True)
    
    print("Loading raw FOMC data...")
    raw_data = load_raw_data(input_file)
    print(f"Loaded {len(raw_data)} meetings")
    
    print("Converting to conversation format...")
    conversations = convert_to_conversations(raw_data)
    print(f"Processed {len(conversations)} conversations")
    
    print("Generating speaker statistics...")
    speaker_stats = get_speaker_statistics(conversations)
    print(f"Found {len(speaker_stats)} unique speakers")
    
    print("Converting to simple dictionary format...")
    simple_conversations = convert_all_to_dict(conversations)
    
    print(f"Saving simple conversations dict to {simple_output_file}...")
    with open(simple_output_file, 'w', encoding='utf-8') as f:
        json.dump(simple_conversations, f, indent=2, ensure_ascii=False)
    
    print(f"Saving speaker statistics to {stats_file}...")
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(speaker_stats, f, indent=2, ensure_ascii=False, default=str)
    
    print("Processing complete!")
    
    # Print summary statistics
    print("\nSummary:")
    print(f"  Total meetings: {len(conversations)}")
    print(f"  Total speakers: {len(speaker_stats)}")
    total_speeches = sum(conv["num_speeches"] for conv in conversations.values())
    print(f"  Total speeches: {total_speeches}")
    total_words = sum(conv["metadata"]["total_words"] for conv in conversations.values())
    print(f"  Total words: {total_words:,}")
    
    # Show date range
    dates = sorted([int(conv_id) for conv_id in conversations.keys()])
    print(f"  Date range: {format_date(dates[0])} to {format_date(dates[-1])}")
    
    # Show top speakers by speech count
    top_speakers = sorted(speaker_stats.items(), key=lambda x: x[1]['total_speeches'], reverse=True)[:5]
    print("\nTop 5 speakers by speech count:")
    for speaker, stats in top_speakers:
        print(f"  {speaker}: {stats['total_speeches']} speeches, {stats['total_words']:,} words")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "test":
            # Run test mode
            num_meetings = int(sys.argv[2]) if len(sys.argv) > 2 else 3
            test_conversations = test_with_sample_data(num_meetings)
            
            # Also test the simple conversion
            print("\nTesting simple conversion...")
            simple_test = convert_all_to_dict(test_conversations)
            print(f"Simple format created with {len(simple_test)} conversations")
            
            # Save test output
            with open("outputs/test_conversations.json", 'w', encoding='utf-8') as f:
                json.dump(simple_test, f, indent=2, ensure_ascii=False)
            print("Test output saved to outputs/test_conversations.json")
            
        elif sys.argv[1] == "sample":
            # Run sample processing
            num_meetings = int(sys.argv[2]) if len(sys.argv) > 2 else 10
            process_sample_data(num_meetings)
            
        else:
            print("Usage:")
            print("  python process.py              # Process all data (creates large files)")
            print("  python process.py sample N     # Process first N meetings")
            print("  python process.py test N       # Test mode with N meetings")
    else:
        # Run full processing
        main()