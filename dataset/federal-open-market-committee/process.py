#!/usr/bin/env python3

import json
import re
from typing import Dict, List, Any, Optional
import os
import argparse


def load_raw_data(file_path: str) -> List[Dict]:
    """Load raw FOMC data from JSONL file."""
    data = []
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def clean_speaker_name(speaker_name: str) -> str:
    """Clean and normalize speaker names."""
    cleaned = re.sub(r'\s+', ' ', speaker_name.strip())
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


def format_date(date_int: int) -> str:
    """Format date integer (YYYYMMDD) to readable string."""
    date_str = str(date_int)
    return f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"


def convert_to_conversations(raw_data: List[Dict]) -> Dict[str, Dict[str, Any]]:
    """Convert raw FOMC data to structured conversation dictionaries."""
    conversations = {}
    
    for meeting in raw_data:
        meeting_date = str(meeting["date"])
        speeches = []
        speakers_in_meeting = set()
        
        for speech in meeting["speeches"]:
            processed_speech = process_speech(speech, meeting_date)
            speeches.append(processed_speech)
            speakers_in_meeting.add(processed_speech["speaker"])
        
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


def convert_all_to_dict(conversations: Dict) -> Dict[str, List[Dict]]:
    """Convert all conversations to a simple dictionary format suitable for analysis."""
    result = {}
    
    for conv_id, conv in conversations.items():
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


def process_data(input_file: str, output_dir: str, num_meetings: Optional[int] = None):
    """Process FOMC data and save outputs."""
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading raw FOMC data...")
    raw_data = load_raw_data(input_file)
    if num_meetings:
        raw_data = raw_data[:num_meetings]
    print(f"Loaded {len(raw_data)} meetings")
    
    print("Converting to conversation format...")
    conversations = convert_to_conversations(raw_data)
    print(f"Processed {len(conversations)} conversations")
    
    print("Converting to simple dictionary format...")
    simple_conversations = convert_all_to_dict(conversations)
    
    # Save output
    output_file = os.path.join(output_dir, "aggregated.json")
    print(f"Saving conversations to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(simple_conversations, f, indent=2, ensure_ascii=False)
    
    print("Processing complete!")


def main():
    parser = argparse.ArgumentParser(description="Process FOMC transcripts into conversation format")
    parser.add_argument("--input-dir", default="raw", help="Directory containing FOMC transcripts file")
    parser.add_argument("--output-dir", default="ready", help="Directory to save processed outputs")
    parser.add_argument("--num-meetings", type=int, help="Number of meetings to process (optional)")
    
    args = parser.parse_args()
    
    input_file = os.path.join(args.input_dir, "fomc_transcripts.jsonlist")
    process_data(input_file, args.output_dir, args.num_meetings)


if __name__ == "__main__":
    main()