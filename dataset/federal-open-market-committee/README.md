# Federal Open Market Committee (FOMC) Corpus

Transcripts of recurring meetings of the Federal Reserve's Open Market Committee (FOMC), where important aspects of U.S. monetary policy are decided, covering the period 1977-2008. (108,504 conversational exchanges between 364 speakers of FOMC board members in 268 meetings).

Distributed together with: Talk it up or play it down? (Un)expected correlations between (de-)emphasis and recurrence of discussion points in consequential U.S. economic policy meetings. Chenhao Tan and Lillian Lee. Presented in Text As Data 2016.

Please cite this paper when using FOMC corpus in your research.

## Processing Scripts

This repository includes two main scripts for processing the FOMC data:

### 1. `process.py` - Convert Raw Transcripts to Conversation Dictionaries

Converts the raw FOMC transcript data (`outputs/fomc_transcripts.jsonlist`) into structured conversation dictionaries suitable for analysis.

#### Usage:

```bash
# Process sample of N meetings (recommended for testing)
python process.py sample 5

# Test mode with N meetings
python process.py test 3

# Process ALL 268 meetings (creates large files - use with caution)
python process.py
```

#### Output Files:

- `fomc_conversations_dict_sample_N.json` - Structured conversation data
- `fomc_conversations_sample_N.json` - Detailed conversation format with metadata  
- `speaker_statistics_sample_N.json` - Speaker statistics and roles

#### Data Structure:

Each conversation dictionary contains:
- **Basic info**: date, formatted date, speech counts, word counts
- **Speeches**: List of speeches with speaker metadata (role, chair status, word count)
- **Speaker metadata**: Extracted roles (chairman, vice_chairman, governor, president, member)

### 2. `parse.py` - LLM-Based Evidence Extraction

Uses Gemini LLM to extract key evidence for monetary policy decision-making from the conversation dictionaries.

#### Prerequisites:

```bash
pip install google-generativeai
export GEMINI_API_KEY="your-api-key-here"
```

#### Usage:

```bash
# Extract evidence from entire meetings (default)
python parse.py outputs/fomc_conversations_dict_sample_5.json

# Extract evidence from key speakers only (chairs, governors)
python parse.py speaker outputs/fomc_conversations_dict_sample_5.json

# Extract evidence by meeting segments
python parse.py segment outputs/fomc_conversations_dict_sample_5.json

# Auto-detect conversation files and use specified granularity
python parse.py meeting
```

#### Granularity Options:

- **`meeting`** - Extract evidence from entire meeting transcript (default)
- **`speaker`** - Extract evidence only from key speakers (chairs, vice chairs, governors)
- **`segment`** - Extract evidence from meeting segments (every 10 speeches)

#### Output Files:

- `*_parsed_llm_{granularity}.json` - Extracted evidence with LLM analysis
- `*_parsed_llm_{granularity}_summary.json` - Summary statistics

#### Evidence Structure:

Each evidence item includes:
- **ID and description** - Concise summary of the evidence
- **Type** - economic_data, policy_position, argument, market_condition, disagreement
- **Speaker** - Who presented this evidence
- **Importance** - Score (0.1-1.0) for decision-making relevance
- **Reasoning** - Why this evidence matters for monetary policy
- **Text excerpt** - Relevant quote from transcript

#### Sample Results:

- **Regex-based approach** (deprecated): 656 evidence items per meeting
- **LLM "meeting" granularity**: ~17 high-quality evidence items per meeting
- **LLM "speaker" granularity**: ~11 focused evidence items from key officials

## Example Workflow

```bash
# 1. Convert raw data to conversation format (5 meetings sample)
python process.py sample 5

# 2. Extract evidence using LLM with speaker-level granularity
python parse.py speaker outputs/fomc_conversations_dict_sample_5.json

# 3. Analyze results
python -c "
import json
with open('outputs/fomc_conversations_dict_sample_5_parsed_llm_speaker.json') as f:
    data = json.load(f)
    
conv = data['19770118']
print(f'Meeting: {conv[\"date_formatted\"]}')
print(f'Summary: {conv[\"llm_extraction\"][\"meeting_summary\"]}')
print(f'Evidence items: {conv[\"statistics\"][\"evidence_count\"]}')
"
```