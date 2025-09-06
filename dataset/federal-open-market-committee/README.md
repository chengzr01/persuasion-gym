# Federal Open Market Committee (FOMC) Dataset

Transcripts from Federal Reserve Open Market Committee meetings (1977-2008) where U.S. monetary policy decisions are made.

## Data Processing Pipeline

### 1. Process Raw Data
```bash
python process.py --input-dir raw --output-dir converted
```
Converts raw FOMC transcripts to structured conversation format.

### 2. Extract Evidence
```bash
export GEMINI_API_KEY="your-key"
python annotate_fomc.py --ready-dir converted --processed-dir processed
```
Extracts monetary policy evidence using Gemini API.

## Scripts

- **process.py**: Converts raw transcripts to structured conversations
- **annotate_fomc.py**: Extracts evidence using LLM
- **client.py**: Gemini API client utilities  
- **prompts.py**: Prompt templates for evidence extraction
- **caching.py**: Cache management for API responses

## Evidence Structure

Each extracted evidence item contains:
- Description of economic data, policy positions, or arguments
- Speaker attribution and importance score (0-1)
- Reasoning for monetary policy relevance
- Source text excerpt

## Citation

When using this dataset, please cite:
> Tan, C., & Lee, L. (2016). Talk it up or play it down? (Un)expected correlations between (de-)emphasis and recurrence of discussion points in consequential U.S. economic policy meetings. Text As Data 2016.