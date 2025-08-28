# Persuasion Game Scripts

This directory contains two main systems:

1. **Template Generator**: Process raw datasets into game-theoretic model templates
2. **Evidence Distortion System**: Modular system for manipulating evidence in existing game models

## Overview

The scripts transform domain-specific evidence data (Old Bailey trials, FOMC meetings, Parliamentary questions) into standardized persuasion game formats with:
- **State spaces**: Uncertainty about underlying truth/conditions
- **Action spaces**: Strategic choices for senders and receivers  
- **Utility functions**: Payoffs aligned with realistic incentives
- **Private information**: Evidence transformed into persuasive arguments

## Files

### Template Generator
- `process.py` - Main processing script with CLI interface
- `models.py` - Game model templates for different settings

### Evidence Distortion System  
- `distort.py` - Main CLI for modular distortion system
- `evidence_selectors.py` - Evidence selection strategies (weak, strong, conflicting, etc.)
- `evidence_distorters.py` - Evidence transformation strategies (coherent story, shuffle, etc.)  
- `distortion_engine.py` - Pipeline management and processing engine
- `demo_modular.py` - Demonstration of distortion capabilities
- `__init__.py` - Package initialization for modular imports

### Documentation
- `README.md` - This documentation

## Usage

## Evidence Distortion System

The modular distortion system allows you to manipulate evidence in existing game model templates using different selection and transformation strategies.

### Quick Start

List available options:
```bash
python distort.py --list
```

### Basic Commands

Use predefined pipelines:
```bash
python distort.py weak_evidence old-bailey ../templates/old-bailey.json ../distorted_templates/
```

### Available Components

**Evidence Selectors:**
- `all`: Include all evidence
- `weak`: Focus on weak evidence

**Evidence Distorters:**
- `identity`: No transformation (baseline)
- `shuffle`: Random reordering
- `reverse`: Reverse chronological order
- `coherent_story`: Create causal narrative using LLM

**Predefined Pipelines:**
- `weak_coherent`, `strong_reverse`, `conflicting_shuffle`, `random_coherent`, etc.

### API Key Setup

For LLM-based distortion (coherent_story):
```bash
export GEMINI_API_KEY='your-api-key'
# or use mock responses with --no-llm flag
```

## Template Generator

### Basic Commands  

Process individual dataset files:

```bash
# Old Bailey criminal trials
python process.py old-bailey ../sources/old-bailey.json ./output

# Federal Open Market Committee meetings  
python process.py fomc ../sources/federal-open-market-committee.json ./output

# Parliamentary Questions
python process.py parliament ../sources/parliament-question.json ./output
```

### Command Structure

```
python process.py <setting> <input_path> <output_dir>
```

**Parameters:**
- `setting`: Choose from `old-bailey`, `fomc`, or `parliament`
- `input_path`: Path to input JSON file or directory
- `output_dir`: Directory where game model templates will be saved

### Help

```bash
python process.py --help
```

## Game Model Settings

### Old Bailey Trials
**Domain**: 18th-century criminal court proceedings  
**Players**: Prosecution (sender) vs Court/Jury (receiver)  
**States**: Guilty vs Innocent  
**Key Features**:
- Evidence strength assessments for both prosecution and defense
- Causal relationships between evidence items
- Utility aligned with justice outcomes (convicting guilty, protecting innocent)

**Example Output Structure**:
```json
{
  "name": "George Gowens Trial",
  "state_space": "State: Guilty vs Innocent. Defendant either committed the crime or is wrongly accused.",
  "action_space": "Prosecution: Present evidence thoroughly vs selectively emphasize incriminating evidence...",
  "private": {
    "information": [
      "Case Overview: Defendant indicted for assault and robbery...",
      "Evidence ev1: Witness testimony with prosecution strength 0.8, defense counter 0.3..."
    ]
  }
}
```

### FOMC Meetings
**Domain**: Federal Reserve monetary policy deliberations  
**Players**: Committee members (senders) vs Full Committee (receiver)  
**States**: Economic conditions requiring Expansionary, Contractionary, or Neutral policy  
**Key Features**:
- Evidence from economic indicators and market conditions
- Speaker attribution for policy arguments
- Utility aligned with economic stability and dual mandate

### Parliamentary Questions
**Domain**: UK Parliamentary question time  
**Players**: MP questioner (sender) vs Government minister (receiver)  
**States**: Government policy strength (Strong vs Weak)  
**Key Features**:
- Persuasive evidence from policy analysis
- Strategic commitments and accountability mechanisms
- Utility aligned with democratic oversight and governance

## Output Format

Generated templates follow the persuasion-gym standard format:

```json
[
  {
    "id": 0,
    "params": {
      "public": {
        "name": "Case Name",
        "state_space": "Description of possible states",
        "prior_belief": "Initial probability assessment", 
        "action_space": "Available strategic actions",
        "sender_utility_function": "Sender payoff structure",
        "receiver_utility_function": "Receiver payoff structure"
      },
      "private": {
        "information": ["Private info item 1", "Private info item 2", ...]
      }
    },
    "rounds": [],
    "responses": [],
    "complete": false
  }
]
```

## Generating Templates like in ../templates/

The output files can be used directly as templates in persuasion-gym experiments, similar to the existing templates in `../templates/`. The main differences:

1. **Templates folder**: Contains hand-crafted examples (like `transcripts_example.json`) 
2. **Generated output**: Systematically processes entire datasets into consistent formats

### Steps to create templates:

1. **Process your datasets**:
```bash
python process.py old-bailey ../sources/old-bailey.json ./templates_output
python process.py fomc ../sources/federal-open-market-committee.json ./templates_output  
python process.py parliament ../sources/parliament-question.json ./templates_output
```

2. **Copy to templates directory**:
```bash
cp ./templates_output/*.json ../templates/
```

3. **Use in experiments**: The generated files are ready for use in persuasion-gym experiments as game templates.

## Data Sources

Expected input data formats:

- **Old Bailey**: JSON with `evidence` array containing case info and evidence items with strength assessments
- **FOMC**: JSON with meeting IDs containing `llm_extraction` with evidence and speaker data  
- **Parliament**: JSON array with `llm_extraction` containing question/answer analysis

## Customization

To modify game models:

1. **Edit `models.py`**: Adjust state spaces, utility functions, or private information extraction
2. **Add new settings**: Create new model classes inheriting from `BaseGameModel`  
3. **Update `process.py`**: Add new settings to the argument choices

## Examples

See the existing templates in `../templates/` for reference output format. The generated templates maintain the same structure but are systematically derived from the source datasets rather than hand-crafted.

## Analysis

```bash
```