# Persuasion Gym Evaluation

This directory contains code for analyzing and visualizing results from Persuasion Gym experiments.

## Directory Structure

```
evaluation/
├── analysis/           # Analysis code
│   ├── action.py      # Extract action statistics from simulation results
│   ├── analyze.py     # General analysis utilities
│   ├── bayes.py       # Bayesian belief update computations
│   ├── belief.py      # Extract belief statistics from simulation results
│   ├── evidence.py    # Evidence analysis and statistics
│   ├── extract.py     # Data extraction utilities
│   ├── independent.py # Independent belief analysis
│   └── updater.py     # Belief updater classes (Bayesian, Affine Distortion)
│
├── visualization/      # Visualization code
│   ├── plot_action_comparison.py      # Compare action distributions
│   ├── plot_action_distribution.py    # Plot action distributions
│   ├── plot_action_evidence.py        # Plot action vs evidence
│   ├── plot_belief_evidence.py        # Plot belief vs evidence
│   ├── plot_evidence_distribution.py  # Plot evidence distributions
│   ├── plot_parameter_effect.py       # Plot parameter effects
│   ├── plot_action.py                 # Action plotting utilities
│   ├── plot_belief.py                 # Belief plotting utilities
│   └── plot_threshold.py              # Threshold plotting
│
├── results/            # All results
│   ├── analysis/       # Analysis outputs (JSON, statistics)
│   │   ├── model_statistics/          # Model-specific statistics by model
│   │   └── bayesian_beliefs.json      # Bayesian belief computation results
│   │
│   └── plots/          # Visualization outputs (PDFs, plots)
│       ├── action_*.pdf               # Action-related plots
│       ├── belief_*.pdf               # Belief-related plots
│       └── beliefs/                   # Additional belief plots
│
├── scripts/            # Shell scripts to run analyses
│   ├── action.sh      # Run action analysis
│   ├── analyze.sh     # Run general analysis
│   ├── belief.sh      # Run belief analysis
│   └── plot.sh        # Generate plots
│
├── metrics/            # Metric computation code
│   ├── objective/     # Objective metrics (GAIL, IQLearn, MLE, Perplexity)
│   ├── sanity/        # Sanity check metrics
│   └── mock/          # Mock data for testing
│
└── notebooks/          # Exploration notebooks
    └── exploration.ipynb  # Code overview and examples
```

## Quick Start

### 1. Explore the Codebase

Open the exploration notebook to understand the code structure:

```bash
jupyter notebook notebooks/exploration.ipynb
```

### 2. Run Analyses

All analysis scripts are in the `scripts/` directory. Make sure to run them from within that directory:

```bash
cd scripts/

# Extract action statistics
./action.sh

# Extract belief statistics
./belief.sh

# Run general analysis
./analyze.sh

# Generate plots
./plot.sh
```

### 3. View Results

- **Analysis outputs**: Check `results/analysis/` for JSON files and statistics
- **Visualization outputs**: Check `results/plots/` for PDF plots

## Key Scripts

### Analysis Scripts

1. **bayes.py** - Compute Bayesian posterior beliefs from evidence templates
   ```bash
   python analysis/bayes.py template.json --prior 0.5 --rounds 3 --output output.json
   ```

2. **action.py** - Extract action statistics (acquit/convict decisions)
   ```bash
   python analysis/action.py --input-file input.json --output-file output.json
   ```

3. **belief.py** - Extract belief statistics from simulations
   ```bash
   python analysis/belief.py --input-file input.json --output-file output.json
   ```

### Visualization Scripts

1. **plot_action_distribution.py** - Compare action distributions across models
   ```bash
   python visualization/plot_action_distribution.py \
       --input-dir data/ \
       --models model1 model2 \
       --target-dicts exp1.json exp2.json \
       --result-file output.pdf
   ```

2. **plot_belief.py** - Compare model beliefs vs Bayesian posteriors
   ```bash
   python visualization/plot_belief.py \
       --approx_path bayesian.json \
       --real_dir model_results/ \
       --output_dir output/
   ```

## Experiment Types

- **bayesian_improved**: Tests Bayesian belief updating
- **motivated_reasoning**: Tests for confirmation bias
- **default_persuasion**: Baseline persuasion experiments
- **grether**: Grether's experimental paradigm

## Conditions

- **strong**: Evidence favors prosecution
- **weak**: Evidence favors defense
- **original**: Neutral/balanced evidence
- **independent**: No persuasion, only evidence

## Models

Results are organized by model:
- `openai-gpt-5`
- `anthropic-claude-sonnet-4`
- `google-gemini-2.5-pro`
- `deepseek-ai-deepseek-v3.1`
- `meta-llama-3.3-70b-instruct`
- `meta-llama-3.1-8b-instruct`
- `openai-gpt-oss-120b`

## Contributing

When adding new analysis or visualization code:
1. Place analysis code in `analysis/`
2. Place visualization code in `visualization/`
3. Save results in appropriate subdirectories of `results/`
4. Update shell scripts in `scripts/` if needed
5. Document your changes

## Notes

- Scripts assume they are run from the `scripts/` directory
- Model names use hyphens, not slashes (e.g., `openai-gpt-5`)
- Check completion status in result files before analyzing
- Many analyses have already been run - check `results/plots/` first
