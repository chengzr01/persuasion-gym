# Quick Start Guide

## 🚀 Getting Started

### 1. Explore the Code

Open the exploration notebook to understand the structure:

```bash
cd /home/zc0999/persuasion-gym/evaluation
jupyter notebook notebooks/exploration.ipynb
```

### 2. Run Analyses

Execute shell scripts from the `scripts/` directory:

```bash
cd /home/zc0999/persuasion-gym/evaluation/scripts

# Extract action statistics
bash action.sh

# Extract belief statistics  
bash belief.sh

# Generate visualizations
bash plot.sh
```

### 3. View Results

- **Analysis outputs:** `results/analysis/`
- **Plots:** `results/plots/`
- **Model statistics:** `results/analysis/model_statistics/<model_name>/`

## 📁 New Directory Structure

```
evaluation/
├── analysis/          # All analysis code
├── visualization/     # All visualization code
├── results/          # All results
│   ├── analysis/     # JSON outputs, statistics
│   └── plots/        # PDF plots, figures
├── scripts/          # Shell scripts
├── metrics/          # Metric implementations
└── notebooks/        # Jupyter notebooks
```

## 🔑 Key Files

| File | Purpose |
|------|---------|
| `README.md` | Complete documentation |
| `notebooks/exploration.ipynb` | Interactive code exploration |
| `QUICK_START.md` | This file |

## ⚠️ Important Notes

1. **Run scripts from `scripts/` directory** - They use relative paths
2. **Old directories are deprecated** - Use new structure for new work
3. **Check exploration notebook** - Contains examples and helpers

## 🎯 Common Tasks

### Compute Bayesian Beliefs

```bash
python analysis/bayes.py \
    ../experiments/templates/template.json \
    --prior 0.5 \
    --rounds 3 \
    --output results/analysis/bayesian_beliefs.json
```

### Extract Action Statistics

```bash
python analysis/action.py \
    --input-file ../experiments/results/model/experiment.json \
    --output-file results/analysis/model_statistics/model/action.json
```

### Generate Plots

```bash
python visualization/plot_action_distribution.py \
    --input-dir ../experiments/analysis/ \
    --models openai-gpt-5 anthropic-claude-sonnet-4 \
    --target-dicts exp1.json exp2.json \
    --result-file results/plots/comparison.pdf
```

## 📖 Learn More

- Full documentation: `README.md`
- Code examples: `notebooks/exploration.ipynb`
