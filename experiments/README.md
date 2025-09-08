# Experiments

## Structure

+ `client.py`: scripts for shared classes of LLMs.
+ `prompts.py`: scripts for shared prompts for LLMs.
+ `distort.py`: scripts for evidence distortion.
+ `distort_engine.py`: scripts for distortion engine.
+ `simplify.py`: scripts for evidence simplification.
+ `models.py`: scripts for game-theoretic models.
+ `process.py`: scripts for generating simulation templates.
+ `analyze.py`: scripts for analyzing simulation results.

## Usage

Enter `experiment` and run the commands:

+ Generate the templates from the datasets.

```bash
python scripts/process.py --input-file sources/old-bailey.json --output-file templates/old-bailey.json
```

+ Simplify the evidence in the templates.

```bash
python scripts/simplify.py --input-file templates/old-bailey.json --output-file simplified/old-bailey.json
```

+ Distort the evidence in the templates.

```bash
python scripts/distort.py --input-file templates/old_bailey.json --output-file distorted/old_bailey.json --distorter weak_evidence
```

+ Analyze the decisions generated in simulation.

```bash
python scripts/analyze.py --input-file results/old-bailey.json --output-file analysis/old-bailey.json
```

