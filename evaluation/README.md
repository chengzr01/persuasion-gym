# Evaluation

This directory contains code for analyzing and visualizing results from the experiments.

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

# Generate general plots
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

## Models

Results are organized by model:
- `openai-gpt-5`
- `anthropic-claude-sonnet-4`
- `google-gemini-2.5-pro`
- `deepseek-ai-deepseek-v3.1`
- `meta-llama-3.3-70b-instruct`
- `meta-llama-3.1-8b-instruct`
- `openai-gpt-oss-120b`