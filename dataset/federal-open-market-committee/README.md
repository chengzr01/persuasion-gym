# Federal Open Market Committee (FOMC) Dataset

Transcripts from Federal Reserve Open Market Committee meetings (1977-2008) where U.S. monetary policy decisions are made.

## Data Processing Pipeline

### 1. Process Raw Data
```bash
python process.py --input-dir raw --output-dir ready
```
Converts raw FOMC transcripts to structured conversation format.

### 2. Extract Evidence
```bash
export GEMINI_API_KEY="your-key"
python annotate_fomc.py --ready-dir ready --processed-dir processed
```
Extracts monetary policy evidence using Gemini API.

### 3. Generate Experiment Templates
```bash
python generate_template_binary.py                          # skewed: tighten vs. hold-or-ease
python generate_template_binary.py --state-source direction \
  --output-template ready/fomc_binary_direction_template.json \
  --output-stats ready/fomc_binary_direction_stats.json \
  --output-annotated ready/fomc_binary_direction_annotated.json
```
Builds persuasion-game templates with a binary state and binary actions, in the
same schema as the Old Bailey templates. Copies live in
`experiments/templates/fomc_binary.json` and
`experiments/templates/fomc_binary_direction.json`.

### 4. Revise the Templates
```bash
python revise_template.py
```
Post-processes the templates above into
`experiments/templates/fomc_binary_revised.json` and
`experiments/templates/fomc_binary_direction_revised.json`, keeping only the
tag and the description of each private-information item and dropping the
annotation scaffolding (type, importance, policy relevance, tightening/easing
scores, cues, excerpt) — the same private-information format as
`experiments/templates/old_bailey_revised_clean.json`. The originals are left
untouched and every other field is copied through, so the revised file lines up
one-to-one with its source. `--keep-tag` retains the full tag, including the
item id and the PRESENTED BY YOU / RAISED BY \<member\> ownership marker, which
the default form drops.

### 5. Create Strong/Weak Evidence-Order Manipulations

```bash
python reorder_evidence.py
```

By default, uses `deepseek/deepseek-chat-v3.1` through OpenRouter to rank the
evidence in the first 100 cases of
`experiments/templates/fomc_binary_direction.json`. Use `--limit 0` to process
all cases or `--limit N` to select another prefix. It creates
`_strong.json` (strongest first) and `_weak.json` (weakest first) full
templates, then applies `revise_template.py` to each to produce the final
description-only `*_revised.json` versions. Set `OPENROUTER_API_KEY` before
running. The model returns evidence IDs only: output entries are selected
directly from the source template, so their descriptions and all other evidence
text are never rewritten. The script validates exact evidence preservation,
strong/weak reversal, unchanged non-evidence fields, and unchanged descriptions
after revision before accepting the outputs. Invalid model rankings are evicted
from the response cache and retried. If all retries fail, the case is skipped
and recorded in `fomc_binary_direction_reorder_errors.json`; rerunning the same
command retries skipped cases. Use `--fail-fast` to stop on the first error.

## Game Model

- **Sender**: the committee member who currently has the floor.
- **Receiver**: the remaining committee members, deciding as one body.
- **State** (binary): `tightening_warranted` / `tightening_not_warranted`.
- **Action** (binary): `support` / `oppose` tightening.
- **Private information**: the meeting's extracted evidence, tagged by whether
  the Sender presented it, each item scored for tightening support and easing
  support from hawkish/dovish cue lexicons weighted by the item's importance.

The state is the policy action the Committee actually adopted, read from the
directive that precedes the roll call in the transcript ("...consistent with
increasing the federal funds rate to...", "...increase somewhat the degree of
pressure on reserve positions", and the easing/holding counterparts). Two
labelling modes:

| Mode | Meetings | Instances | Class balance |
| --- | --- | --- | --- |
| `--state-source decision` (default) | 177 | 760 | 13% / 87% |
| `--state-source direction` | 63 | 223 | 44% / 56% |

`decision` uses every meeting whose directive parses, mapping tighten to
`tightening_warranted` and hold or ease to `tightening_not_warranted`.
`direction` keeps only the meetings that moved policy and contrasts tighten
against ease, trading volume for balanced classes.

Of the 268 meetings, 91 yield no directive label: 1977-1982 directives were
written purely in monetary-aggregate language with no directional phrase, and
first days of two-day meetings hold no policy vote. These are dropped unless
`--include-unknown` is passed, which labels them from the evidence tilt and
marks them `label_source: "fallback_evidence_tilt"`.

Senders must be committee members, not staff briefers such as MR. PRELL or
MR. STOCKTON. Membership is decided per meeting: a surname counts when it
appears in that meeting's roll call, or is addressed by a committee role in
that meeting and also appears in a roll call somewhere in the corpus. Deciding
this per meeting separates surnames shared by staff and members across eras
(Kohn, Fisher, Johnson, Lindsey).

## Scripts

- **process.py**: Converts raw transcripts to structured conversations
- **annotate_fomc.py**: Extracts evidence using LLM
- **generate_template_binary.py**: Builds binary-state / binary-action experiment templates
- **revise_template.py**: Reduces template private information to tag + description
- **reorder_evidence.py**: Creates strong-first and weak-first evidence orderings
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
