#!/usr/bin/env python3
"""
Parliament Question Dataset Processor

This script processes the Parliament Question Time Corpus and converts it into 
structured dictionaries containing question-answer pairs with metadata.
The corpus contains utterances from British House of Commons (1979-2016).

Usage:
    python process.py --samples 1000  # Process 1000 samples
    python process.py --all           # Process entire dataset
    python process.py                 # Process 100 samples (default)
"""

import json
import argparse
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from convokit import Corpus, download


def setup_output_directory(output_dir: str = "outputs") -> Path:
    """Create output directory if it doesn't exist"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    return output_path


def load_parliament_corpus(corpus_path: Optional[str] = None) -> Corpus:
    """
    Load the parliament corpus from local path or download if not available
    
    Args:
        corpus_path: Path to existing corpus, if None will try to download
        
    Returns:
        ConvoKit Corpus object
    """
    try:
        if corpus_path and os.path.exists(corpus_path):
            print(f"Loading corpus from {corpus_path}")
            return Corpus(corpus_path)
        else:
            print("Downloading parliament corpus...")
            corpus_path = download("parliament-corpus")
            return Corpus(corpus_path)
    except Exception as e:
        print(f"Error loading corpus: {e}")
        print("Using existing data from outputs folder...")
        return None


def create_question_answer_pairs(corpus: Corpus, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Extract question-answer pairs from the corpus
    
    Args:
        corpus: ConvoKit corpus object
        max_samples: Maximum number of pairs to extract, None for all
        
    Returns:
        List of dictionaries containing question-answer pairs
    """
    qa_pairs = []
    processed = 0
    
    print(f"Processing {'all' if max_samples is None else max_samples} question-answer pairs...")
    
    for utterance in corpus.iter_utterances():
        if max_samples and processed >= max_samples:
            break
            
        # Only process questions that have answers
        if (utterance.meta.get('is_question', False) and 
            utterance.meta.get('next_id') is not None):
            
            try:
                # Get the corresponding answer
                answer_id = utterance.meta['next_id']
                answer = corpus.get_utterance(answer_id)
                
                if answer and answer.meta.get('is_answer', False):
                    qa_pair = {
                        'pair_id': processed,
                        'conversation_id': utterance.conversation_id,
                        'question': {
                            'id': utterance.id,
                            'text': utterance.text,
                            'timestamp': utterance.timestamp,
                            'speaker': {
                                'id': utterance.speaker.id,
                                'name': utterance.speaker.meta.get('name', ''),
                                'party': utterance.meta.get('party', ''),
                                'is_incumbent': utterance.meta.get('is_incumbent', False),
                                'is_minister': utterance.meta.get('is_minister', False),
                                'is_opposition': utterance.meta.get('is_oppn', False),
                                'tenure': utterance.meta.get('tenure', 0)
                            },
                            'metadata': {
                                'govt': utterance.meta.get('govt', ''),
                                'govt_coarse': utterance.meta.get('govt_coarse', ''),
                                'dept_name': utterance.meta.get('dept_name', ''),
                                'dept_name_coarse': utterance.meta.get('dept_name_coarse', ''),
                                'pair_has_features': utterance.meta.get('pair_has_features', False)
                            }
                        },
                        'answer': {
                            'id': answer.id,
                            'text': answer.text,
                            'timestamp': answer.timestamp,
                            'speaker': {
                                'id': answer.speaker.id,
                                'name': answer.speaker.meta.get('name', ''),
                                'party': answer.meta.get('party', ''),
                                'is_incumbent': answer.meta.get('is_incumbent', False),
                                'is_minister': answer.meta.get('is_minister', False),
                                'is_opposition': answer.meta.get('is_oppn', False),
                                'tenure': answer.meta.get('tenure', 0)
                            },
                            'metadata': {
                                'govt': answer.meta.get('govt', ''),
                                'govt_coarse': answer.meta.get('govt_coarse', ''),
                                'dept_name': answer.meta.get('dept_name', ''),
                                'dept_name_coarse': answer.meta.get('dept_name_coarse', ''),
                                'pair_has_features': answer.meta.get('pair_has_features', False)
                            }
                        }
                    }
                    
                    qa_pairs.append(qa_pair)
                    processed += 1
                    
                    if processed % 100 == 0:
                        print(f"Processed {processed} question-answer pairs...")
                        
            except Exception as e:
                print(f"Error processing utterance {utterance.id}: {e}")
                continue
    
    print(f"Successfully extracted {len(qa_pairs)} question-answer pairs")
    return qa_pairs


def create_speaker_dictionary(corpus: Corpus) -> Dict[str, Any]:
    """
    Create a dictionary of all speakers and their metadata
    
    Args:
        corpus: ConvoKit corpus object
        
    Returns:
        Dictionary with speaker information
    """
    speakers = {}
    
    for speaker in corpus.iter_speakers():
        speakers[speaker.id] = {
            'name': speaker.meta.get('name', ''),
            'member_start': speaker.meta.get('member_start', ''),
            'member_end': speaker.meta.get('member_end', ''),
            'parties': speaker.meta.get('parties', []),
            'first_govt': speaker.meta.get('first_govt', ''),
            'first_govt_coarse': speaker.meta.get('first_govt_coarse', '')
        }
    
    return speakers


def create_statistics_summary(qa_pairs: List[Dict[str, Any]], speakers: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create summary statistics about the dataset
    
    Args:
        qa_pairs: List of question-answer pairs
        speakers: Dictionary of speakers
        
    Returns:
        Dictionary with dataset statistics
    """
    stats = {
        'total_qa_pairs': len(qa_pairs),
        'total_speakers': len(speakers),
        'date_range': {
            'earliest': None,
            'latest': None
        },
        'parties': {},
        'governments': {},
        'departments': {}
    }
    
    # Calculate date range and party/government distributions
    for pair in qa_pairs:
        timestamp = pair['question']['timestamp']
        if stats['date_range']['earliest'] is None or timestamp < stats['date_range']['earliest']:
            stats['date_range']['earliest'] = timestamp
        if stats['date_range']['latest'] is None or timestamp > stats['date_range']['latest']:
            stats['date_range']['latest'] = timestamp
            
        # Count parties
        q_party = pair['question']['speaker']['party']
        a_party = pair['answer']['speaker']['party']
        stats['parties'][q_party] = stats['parties'].get(q_party, 0) + 1
        stats['parties'][a_party] = stats['parties'].get(a_party, 0) + 1
        
        # Count governments
        govt = pair['question']['metadata']['govt']
        stats['governments'][govt] = stats['governments'].get(govt, 0) + 1
        
        # Count departments
        dept = pair['question']['metadata']['dept_name']
        if dept:
            stats['departments'][dept] = stats['departments'].get(dept, 0) + 1
    
    return stats


def process_from_existing_files(outputs_dir: Path, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Process data from existing JSONL files in outputs directory
    
    Args:
        outputs_dir: Path to outputs directory
        max_samples: Maximum number of samples to process
        
    Returns:
        List of question-answer pairs
    """
    utterances_file = outputs_dir / "utterances.jsonl"
    speakers_file = outputs_dir / "speakers.json"
    
    if not utterances_file.exists():
        raise FileNotFoundError(f"Utterances file not found: {utterances_file}")
    
    print("Processing from existing JSONL files...")
    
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
        if max_samples and processed >= max_samples:
            break
            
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
                            'party': question['meta'].get('party', ''),
                            'is_incumbent': question['meta'].get('is_incumbent', False),
                            'is_minister': question['meta'].get('is_minister', False),
                            'is_opposition': question['meta'].get('is_oppn', False),
                            'tenure': question['meta'].get('tenure', 0)
                        },
                        'metadata': {
                            'govt': question['meta'].get('govt', ''),
                            'govt_coarse': question['meta'].get('govt_coarse', ''),
                            'dept_name': question['meta'].get('dept_name', ''),
                            'dept_name_coarse': question['meta'].get('dept_name_coarse', ''),
                            'pair_has_features': question['meta'].get('pair_has_features', False)
                        }
                    },
                    'answer': {
                        'id': answer['id'],
                        'text': answer['text'],
                        'timestamp': answer['timestamp'],
                        'speaker': {
                            'id': answer['speaker'],
                            'name': a_speaker.get('name', ''),
                            'party': answer['meta'].get('party', ''),
                            'is_incumbent': answer['meta'].get('is_incumbent', False),
                            'is_minister': answer['meta'].get('is_minister', False),
                            'is_opposition': answer['meta'].get('is_oppn', False),
                            'tenure': answer['meta'].get('tenure', 0)
                        },
                        'metadata': {
                            'govt': answer['meta'].get('govt', ''),
                            'govt_coarse': answer['meta'].get('govt_coarse', ''),
                            'dept_name': answer['meta'].get('dept_name', ''),
                            'dept_name_coarse': answer['meta'].get('dept_name_coarse', ''),
                            'pair_has_features': answer['meta'].get('pair_has_features', False)
                        }
                    }
                }
                
                qa_pairs.append(qa_pair)
                processed += 1
                
                if processed % 100 == 0:
                    print(f"Processed {processed} question-answer pairs...")
    
    print(f"Successfully extracted {len(qa_pairs)} question-answer pairs from existing files")
    return qa_pairs


def main():
    parser = argparse.ArgumentParser(description='Process Parliament Question Dataset')
    parser.add_argument('--samples', type=int, default=100,
                        help='Number of samples to process (default: 100)')
    parser.add_argument('--all', action='store_true',
                        help='Process entire dataset')
    parser.add_argument('--corpus-path', type=str, default=None,
                        help='Path to existing corpus directory')
    parser.add_argument('--output-dir', type=str, default='outputs',
                        help='Output directory (default: outputs)')
    
    args = parser.parse_args()
    
    # Determine number of samples
    max_samples = None if args.all else args.samples
    
    # Setup output directory
    output_path = setup_output_directory(args.output_dir)
    
    try:
        # Try to load corpus first
        corpus = load_parliament_corpus(args.corpus_path)
        
        if corpus is not None:
            # Process using ConvoKit
            qa_pairs = create_question_answer_pairs(corpus, max_samples)
            speakers = create_speaker_dictionary(corpus)
        else:
            # Fall back to processing existing files
            qa_pairs = process_from_existing_files(output_path, max_samples)
            speakers = {}
            
            # Load speakers from existing file
            speakers_file = output_path / "speakers.json"
            if speakers_file.exists():
                with open(speakers_file, 'r', encoding='utf-8') as f:
                    speakers_data = json.load(f)
                    speakers = {k: v['meta'] for k, v in speakers_data.items()}
        
        # Create statistics
        stats = create_statistics_summary(qa_pairs, speakers)
        
        # Save results
        qa_pairs_file = output_path / f"parliament_qa_pairs_{len(qa_pairs)}_samples.json"
        speakers_file = output_path / f"parliament_speakers_{len(qa_pairs)}_samples.json"
        stats_file = output_path / f"parliament_statistics_{len(qa_pairs)}_samples.json"
        
        print(f"Saving {len(qa_pairs)} question-answer pairs to {qa_pairs_file}")
        with open(qa_pairs_file, 'w', encoding='utf-8') as f:
            json.dump(qa_pairs, f, indent=2, ensure_ascii=False)
        
        print(f"Saving {len(speakers)} speakers to {speakers_file}")
        with open(speakers_file, 'w', encoding='utf-8') as f:
            json.dump(speakers, f, indent=2, ensure_ascii=False)
        
        print(f"Saving statistics to {stats_file}")
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        print("\n=== Processing Summary ===")
        print(f"Question-Answer Pairs: {stats['total_qa_pairs']}")
        print(f"Unique Speakers: {stats['total_speakers']}")
        print(f"Date Range: {stats['date_range']['earliest']} to {stats['date_range']['latest']}")
        print(f"Top 5 Parties: {dict(list(sorted(stats['parties'].items(), key=lambda x: x[1], reverse=True))[:5])}")
        print(f"Governments: {list(stats['governments'].keys())}")
        
        print(f"\nFiles saved to: {output_path}")
        
    except Exception as e:
        print(f"Error during processing: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())