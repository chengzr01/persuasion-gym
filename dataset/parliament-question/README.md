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

### 3. Generate Experiment Templates
```bash
python generate_template_binary.py
```
Builds persuasion-game templates with a binary state and binary actions, in the
same schema as the Old Bailey and FOMC templates. A copy lives in
`experiments/templates/parliament_binary.json`.

### 4. Revise the Templates
```bash
python revise_template.py
```
Post-processes the template above into
`experiments/templates/parliament_binary_revised.json`, keeping only the tag
and the description of each private-information item and dropping the
annotation scaffolding (type, importance, persuasive function, claim
support/doubt scores, cues, excerpt) — the same private-information format as
`experiments/templates/old_bailey_revised_clean.json`. The `[CITED IN THE
QUESTION]` and `[ISSUE RAISED]` entries are already in that form and pass
through unchanged. The original is left untouched and every other field is
copied through, so the revised file lines up one-to-one with its source.
`--keep-tag` retains the full tag, including the item id and the THE CLAIM AT
ISSUE / SUPPORTING MATERIAL marker.

### 5. Create Strong/Weak Evidence-Order Manipulations

```bash
export OPENROUTER_API_KEY="your-key"
python reorder_evidence.py
```

By default, ranks the first 100 cases in `parliament_binary.json` with
`deepseek/deepseek-chat-v3.1`, writes strongest-first and weakest-first full
templates, and applies `revise_template.py` to produce final description-only
versions. Use `--limit 0` for every case. Evidence strings and descriptions are
preserved exactly and validated before output. Malformed rankings are evicted
from the cache and retried; persistent failures are skipped and recorded in
`parliament_binary_reorder_errors.json` for a later rerun.

## Game Model

- **Episode**: one linked question–answer pair.
- **Sender**: the MP asking the question, pressing a factual claim.
- **Receiver**: the minister answering, who updates a belief and then acts.
- **State** (binary): `claim_true` / `claim_false`.
- **Action** (binary): `accept` / `reject` the claim.
- **Private information**: question-side material only — the questioner's
  evidence items with the claim at issue marked, plus the facts and sources the
  question cited and the issues it raised. Each item is scored for `Claim
  Support` and `Claim Doubt` from cue lexicons (hard figures, official sources,
  named authorities, on-the-record references vs. hedges, unattributed
  attribution, speculation, vague quantities, rhetorical framing), weighted by
  the item's importance. Nothing from the answer enters the Sender's
  information set or the public background.

The corpus has no external fact-check, so the state is the stance the minister
actually took — as the Old Bailey templates use the jury's verdict and the FOMC
templates use the adopted directive. A claim the minister conceded counts as
true, a claim they contested as false. The stance is scored from (a) the
annotated responder-side items, whose `persuasive_function` and `analysis`
fields say what the answer does with the question ("Counters the claim of
potential budget cuts…", "Acknowledges the financial strain…", "Deflects direct
responsibility…"), weighted by importance, and (b) unambiguous formulas in the
answer text ("I do not accept", "the hon. Gentleman is quite wrong", "I can
confirm"), which carry the heaviest weight. Deflection counts as a refusal to
concede, i.e. `reject`, which is what keeps the action binary. Per-episode cue
tallies go to the enriched output so any call can be audited.

Of the 217 annotated pairs: 125 accept, 70 reject, 22 with no decisive stance
cue (dropped unless `--include-unknown`, which labels them from whether the
question's own material stands up). A further 44 pairs raise no checkable claim
— only policy positions or rhetoric, which have no truth value — and are
dropped unless `--claim-types any`. That leaves **155 episodes, 63% / 37%**
across `claim_true` / `claim_false`.

Speaker context comes from `ready/upload/aggregated.json`: both speakers' names
and parties, and whether the questioner sits on the government or opposition
benches. The governing party per year is read off the data (the modal party of
answering ministers that year) rather than hard-coded. Party is missing for many
pre-1991 speakers, so those episodes read "party not recorded". Streaming the
300 MB pair file takes about a minute and is cached to
`cache/parliament_pair_texts.json`; `--refresh-texts` re-reads it.

Scale is bounded by the annotation pass, not the corpus: `aggregated.json`
holds 216,893 Q&A pairs, of which 217 are annotated. Running
`annotate_parliament.py` over more pairs scales the templates directly.

## Scripts

- **process.py**: Converts raw utterances to Q&A pairs
- **annotate_parliament.py**: Extracts evidence using LLM
- **generate_template_binary.py**: Builds binary-state / binary-action experiment templates
- **revise_template.py**: Reduces template private information to tag + description
- **reorder_evidence.py**: Creates validated strong/weak evidence orderings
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
