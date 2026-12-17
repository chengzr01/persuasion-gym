# Oral Arguments Cognitive Model Dataset Tools

Tools for processing and annotating legal transcripts from:
- Old Bailey (18th-19th century trials)
- Supreme Court (modern oral arguments)

The tools follow a structured workflow: **Download → Process → Annotate**, where data is first obtained, then processed into structured format, and finally annotated with evidence extraction.

## Prerequisites

```bash
# Install required packages
pip install google-generativeai rich requests

# Set up API key
export GEMINI_API_KEY="<your-gemini-api-key>"
# OR
export GOOGLE_API_KEY="<your-google-api-key>"
```

## Old Bailey Workflow

### Multi-state / multi-action strong and weak evidence order

After generating `old_bailey_multi_states.json` and
`old_bailey_multi_actions.json`, reuse the evidence rankings from the existing
Old Bailey strong/weak manipulations:

```bash
python reuse_evidence_order.py
```

This creates strong-first and weak-first full templates plus their
description-only `*_revised.json` variants in `experiments/templates`. Only
private evidence order is transferred. Each target's multi-state or
multi-action public game settings, labels, and original evidence strings are
preserved. If an older ranking omitted an evidence ID, that item is appended
in its original order and the fallback count is recorded in metadata.

### Recommended: Structured Data Workflow

#### Step 1: Download and Process Data

```bash
python download_old_bailey.py --ready-dir raw/old_bailey
```

This command:
- Downloads the Old Bailey zip file if needed
- Processes XML files (18th-19th centuries) from the zip
- Extracts and structures transcript data
- Saves processed cases as JSON files in the ready directory

**Options:**
- `--zip-path`: Path where to save the zip file (default: `oldbailey.zip`)
- `--ready-dir`: Directory to save structured cases (default: `ready/old_bailey_cases`)
- `--force`: Re-download and re-process even if files exist

#### Step 2: Annotate Using Structured Data

```bash
python annotate_old_bailey.py \
  --ready-dir raw/old_bailey \
  --out-dir processed/old_bailey \
  --model gemini-2.5-pro \
  --limit 50
```

### Legacy: Direct Zip Processing

For backward compatibility, you can still process directly from zip:

```bash
# Step 1: Download zip only
python download_old_bailey.py --zip-path oldbailey.zip

# Step 2: Annotate directly from zip
python annotate_old_bailey.py \
  --zip-path oldbailey.zip \
  --out-dir outputs/old_bailey_evidence \
  --model gemini-2.5-pro \
  --limit 50
```

**Key Options:**
- `--ready-dir`: Use structured data (recommended)
- `--zip-path`: Use zip file directly (legacy mode)
- `--out-dir`: Output directory for evidence files
- `--backend`: API backend to use (`gemini` or `openrouter`, default: `gemini`)
- `--model`: Model name (Gemini: e.g. `gemini-2.5-pro`; OpenRouter: e.g. `openai/gpt-5`)
- `--limit`: Maximum number of cases to process in order (0 = no limit)
- `--sample`: Randomly sample N cases from all available cases
- `--seed`: Random seed for `--sample` reproducibility (default: 42)
- `--overwrite`: Reprocess existing files
- `--cache-file`: Path to cache API responses
- `--no-cache`: Disable caching

### OpenRouter Annotation (10% Random Sample with Alternative Models)

To annotate 123 cases (~10%) with alternative models via OpenRouter, first install the OpenAI package and set your key:

```bash
pip install openai
export OPENROUTER_API_KEY="<your-openrouter-api-key>"
```

Then run one command per model. Using the same `--seed` ensures all three models annotate the exact same 123 cases:

```bash
# GPT-5
python annotate_old_bailey.py \
  --backend openrouter \
  --model openai/gpt-5 \
  --sample 123 --seed 42 \
  --out-dir outputs/old_bailey_gpt5 \
  --cache-file cache/cache_gpt5.json \
  --progress-log cache/progress_gpt5.jsonl

# Claude Sonnet 4
python annotate_old_bailey.py \
  --backend openrouter \
  --model anthropic/claude-sonnet-4 \
  --sample 123 --seed 42 \
  --out-dir outputs/old_bailey_claude_sonnet4 \
  --cache-file cache/cache_claude_sonnet4.json \
  --progress-log cache/progress_claude_sonnet4.jsonl

# DeepSeek Chat v3.1
python annotate_old_bailey.py \
  --backend openrouter \
  --model deepseek/deepseek-chat-v3.1 \
  --sample 123 --seed 42 \
  --out-dir outputs/old_bailey_deepseek \
  --cache-file cache/cache_deepseek.json \
  --progress-log cache/progress_deepseek.jsonl
```

## Supreme Court Workflow

### Recommended: Structured Data Workflow

#### Step 1: Process Source Data into Structured Format

```bash
python download_supreme_court.py \
  --base-dir /path/to/oral-args-data-processing \
  --ready-dir ready/supreme_court_cases
```

This command:
- Verifies source data structure exists
- Processes case briefs and transcripts into structured format
- Combines related case briefs with their transcripts
- Saves processed cases as JSON files in the ready directory

**Required Source Data Structure:**
```
/path/to/oral-args-data-processing/
├── case_briefs/
│   ├── 1991.112_orig.json
│   ├── 1991.118_orig.json
│   └── ...
└── cleaned_transcripts/restructured_overlaps_removed/
    ├── 1991.112_orig-transcript.json
    ├── 1991.118_orig-transcript.json
    └── ...
```

#### Step 2: Annotate Using Structured Data

```bash
python annotate_supreme_court.py \
  --ready-dir ready/supreme_court_cases \
  --out-dir outputs/evidence_graphs \
  --model gemini-2.5-pro \
  --limit 50
```

### Legacy: Direct Source Processing

For backward compatibility, you can still process directly from source directories:

```bash
# Step 1: Verify source data structure
python download_supreme_court.py --base-dir /path/to/oral-args-data-processing

# Step 2: Annotate directly from source
python annotate_supreme_court.py \
  --base-dir /path/to/oral-args-data-processing \
  --briefs-dir case_briefs \
  --transcripts-dir cleaned_transcripts/restructured_overlaps_removed \
  --out-dir outputs/evidence_graphs \
  --model gemini-2.5-pro \
  --limit 50
```

**Key Options:**
- `--ready-dir`: Use structured data (recommended)
- `--base-dir`: Root directory with source data (legacy mode)
- `--briefs-dir`: Subdirectory with case brief JSON files
- `--transcripts-dir`: Subdirectory with transcript JSON files
- `--out-dir`: Output directory for evidence files
- `--force`: Re-process existing structured files
- Other options similar to Old Bailey script

## Output Format

Both annotation scripts produce JSON files containing:
- **Old Bailey:** Evidence extracted from trial transcripts
- **Supreme Court:** Evidence graphs from oral arguments and case briefs

Output files are named `<original-filename>.evidence.json` and contain:
- Structured evidence based on cognitive models
- Case summaries
- Processing metadata
- API response information

## File Organization

### Core Scripts
- `download_old_bailey.py` - Downloads and processes Old Bailey data
- `download_supreme_court.py` - Processes Supreme Court data into structured format
- `annotate_old_bailey.py` - Annotates Old Bailey transcripts
- `annotate_supreme_court.py` - Annotates Supreme Court cases
- `simplify_annotations.py` - Creates simplified versions of annotated evidence files

### Support Modules
- `file_utils.py` - File handling and data structure utilities
- `process_old_bailey.py` - Old Bailey specific processing logic (legacy)
- `process_old_bailey_structured.py` - Old Bailey processing for structured data
- `process_supreme_court.py` - Supreme Court specific processing logic (legacy)
- `process_supreme_court_structured.py` - Supreme Court processing for structured data
- `client.py` - API clients for Gemini and OpenRouter backends
- `caching.py` - Response caching utilities
- `prompts.py` - Prompt templates

### Data Directories
- `raw/` - Raw downloaded data
- `ready/` - Processed and organized data

## Caching and Progress Tracking

Both annotation scripts support:
- **API Response Caching:** Avoid re-calling APIs for same inputs
- **Progress Logging:** JSONL files track processing status
- **Idempotent Operation:** Skip existing outputs unless `--overwrite` is specified
- **Periodic Cache Saves:** Every 5 processed cases

## Error Handling

Scripts will skip cases with:
- Missing required fields (Supreme Court: facts, question, conclusion)
- Missing transcript files
- API failures
- Processing errors

All skipped cases are logged with reasons in the progress files.

## Evidence Simplification

After annotation, you can create simplified versions that keep only the most important evidence items:

### Step 3: Simplify Annotated Evidence

```bash
python simplify_annotations.py \
  --input-dir processed/old_bailey \
  --output-dir processed/old_bailey_simplified \
  --ratio 0.25
```

This creates simplified evidence files that:
- **Keep 25% of evidence items** (or specified ratio)
- **Select by importance** using maximum strength values across both parties
- **Preserve causal links** between kept evidence items
- **Maintain all metadata** (case summary, source info, etc.)
- **Add simplification tracking** showing original vs simplified counts

**Usage Examples:**

```bash
# Default 25% simplification
python simplify_annotations.py \
  --input-dir processed/old_bailey \
  --output-dir processed/old_bailey_simplified

# Keep 50% of evidence 
python simplify_annotations.py \
  --input-dir processed/supreme_court \
  --output-dir processed/supreme_court_half \
  --ratio 0.5 \
  --suffix "half"

# Overwrite existing files
python simplify_annotations.py \
  --input-dir processed/old_bailey \
  --output-dir processed/old_bailey_simplified \
  --overwrite
```

**Output Files:**
- Named with `.simplified.json` suffix by default (configurable with `--suffix`)
- Include `simplification_info` metadata with original/simplified counts
- Maintain same directory structure as input
