#!/usr/bin/env python3

import json
import argparse
import os
from pathlib import Path
from typing import Dict, List, Any


def process_qa_pairs(input_dir: Path, output_dir: Path) -> List[Dict[str, Any]]:
    """Process question-answer pairs from input files"""
    
    # Load utterances and speakers
    utterances_file = input_dir / "utterances.jsonl"
    speakers_file = input_dir / "speakers.json"
    
    if not utterances_file.exists():
        raise FileNotFoundError(f"Utterances file not found: {utterances_file}")
        
    # Load speakers
    speakers = {}
    if speakers_file.exists():
        with open(speakers_file, 'r', encoding='utf-8') as f:
            speakers_data = json.load(f)
            for speaker_id, data in speakers_data.items():
                speakers[speaker_id] = data['meta']
                
    # Load utterances and create Q&A pairs
    utterances = {}
    questions = []
    
    with open(utterances_file, 'r', encoding='utf-8') as f:
        for line in f:
            utterance = json.loads(line.strip())
            utterances[utterance['id']] = utterance
            
            if utterance['meta'].get('is_question', False) and utterance['meta'].get('next_id'):
                questions.append(utterance)
                
    qa_pairs = []
    processed = 0
    
    for question in questions:
        answer_id = question['meta']['next_id']
        if answer_id in utterances:
            answer = utterances[answer_id]
            
            if answer['meta'].get('is_answer', False):
                # Get speaker info
                q_speaker = speakers.get(question['speaker'], {})
                a_speaker = speakers.get(answer['speaker'], {})
                
                qa_pair = {
                    'pair_id': processed,
                    'conversation_id': question['conversation_id'],
                    'question': {
                        'id': question['id'],
                        'text': question['text'],
                        'timestamp': question['timestamp'],
                        'speaker': {
                            'id': question['speaker'],
                            'name': q_speaker.get('name', ''),
                            'party': question['meta'].get('party', '')
                        }
                    },
                    'answer': {
                        'id': answer['id'], 
                        'text': answer['text'],
                        'timestamp': answer['timestamp'],
                        'speaker': {
                            'id': answer['speaker'],
                            'name': a_speaker.get('name', ''),
                            'party': answer['meta'].get('party', '')
                        }
                    }
                }
                
                qa_pairs.append(qa_pair)
                processed += 1
                
                if processed % 100 == 0:
                    print(f"Processed {processed} question-answer pairs...")
                    
    print(f"Successfully extracted {len(qa_pairs)} question-answer pairs")
    return qa_pairs


def main():
    parser = argparse.ArgumentParser(description='Process Parliament Question Dataset')
    parser.add_argument('--input-dir', type=str, default="raw",
                      help='Input directory containing transcripts for parliament questions')
    parser.add_argument('--output-dir', type=str, default="ready", 
                      help='Output directory for processed files')
    
    args = parser.parse_args()
    
    input_path = Path(args.input_dir)
    output_path = Path(args.output_dir)
    output_path.mkdir(exist_ok=True)
    
    try:
        # Process QA pairs
        qa_pairs = process_qa_pairs(input_path, output_path)
        
        # Save results
        output_file = output_path / f"aggregated.json"
        print(f"Saving {len(qa_pairs)} question-answer pairs to {output_file}")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(qa_pairs, f, indent=2, ensure_ascii=False)
            
        print(f"\nProcessing complete. Output saved to: {output_file}")
        
    except Exception as e:
        print(f"Error during processing: {e}")
        return 1
        
    return 0


if __name__ == "__main__":
    exit(main())