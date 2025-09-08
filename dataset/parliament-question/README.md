# Parliament Question Time Dataset

Questions and answers from British House of Commons parliamentary sessions (1979-2016).

## Data Processing Pipeline

### 1. Process Raw Data
```bash
python process.py --input-dir raw --output-dir converted
```
Converts raw parliament transcripts to structured Q&A pairs.

### 2. Extract Evidence
```bash
export GEMINI_API_KEY="your-key"
python annotate_parliament.py --ready-dir converted --processed-dir processed
```
Extracts political evidence using Gemini API.

## Scripts

- **process.py**: Converts raw utterances to Q&A pairs
- **annotate_parliament.py**: Extracts evidence using LLM
- **client.py**: Gemini API client utilities
- **prompts.py**: Prompt templates for evidence extraction  
- **caching.py**: Cache management for API responses

## Evidence Structure

Each extracted evidence item contains:
- Description of arguments, claims, or policy positions
- Source attribution (questioner vs responder)
- Importance score (0-1) for political debate
- Persuasive function analysis
- Source text excerpt

## Q&A Pair Structure

- Question metadata: Speaker, party, incumbency status
- Answer metadata: Minister status, department
- Political context: Government, opposition status
- Temporal data: Timestamps, tenure

## Citation

When using this dataset, please cite:
> Zhang, J., Spirling, A., & Danescu-Niculescu-Mizil, C. (2017). Asking too much? The rhetorical role of questions in political discourse. EMNLP 2017.