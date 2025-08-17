# Stick Contest Dataset

This directory contains the dataset and analysis code for the Stick Contest experiment, implementing rational speech acts (RSA) models for human belief updating.

## Directory Structure

```
stick-contest/
├── src/                           # Source code
│   ├── common/                   # Shared utilities
│   │   ├── data_utils.py        # Data processing functions
│   │   ├── evaluation.py        # Statistical evaluation metrics
│   │   ├── llm_clients.py       # LLM client implementations
│   │   └── parsing.py           # Response parsing utilities
│   ├── models/                  # Cognitive models
│   │   └── rsa_model.py         # Rational Speech Acts implementation
│   ├── runners/                 # Simulation runners
│   │   ├── pragmatic_simulation.py    # Main RSA-based simulation
│   │   ├── binned_simulation.py       # Discrete bin predictions
│   │   └── adaptive_simulation.py     # Evidence-adaptive prompting
│   ├── analysis/                # Analysis tools
│   │   ├── prediction_processor.py   # Process prediction CSVs
│   │   └── reverse_update_analyzer.py # Analyze weak evidence effects
│   └── [legacy files]           # Backwards compatibility wrappers
│       ├── chat.py             # → common/llm_clients.py
│       ├── sim.py              # → runners/pragmatic_simulation.py
│       ├── sim_mc.py           # → runners/binned_simulation.py
│       ├── sim_split.py        # → runners/adaptive_simulation.py
│       ├── pred_csv.py         # → analysis/prediction_processor.py
│       └── count_reverse_updates.py # → analysis/reverse_update_analyzer.py
├── data/                        # Raw data files
│   ├── experiment_dict.json    # Main experiment data
│   └── raw/                    # Raw input files
│       ├── initial_sample.csv
│       ├── prolificData.csv
│       └── prolificData.json
├── predictions/                 # Model prediction outputs
│   ├── legacy/                 # Legacy prediction files
│   └── predictions_*.csv       # Current prediction files
└── README.md                   # This file
```

## Usage

### Running Simulations

**New modular interface (recommended):**
```bash
# Pragmatic simulation with RSA model
python -m src.runners.pragmatic_simulation --data data/experiment_dict.json --model gpt-4o --out predictions/predictions_gpt-4o.csv

# Binned responses (10-bin discrete)  
python -m src.runners.binned_simulation --data data/experiment_dict.json --model gpt-4o --out predictions/predictions_gpt-4o_binned.csv

# Adaptive prompting based on evidence
python -m src.runners.adaptive_simulation --data data/experiment_dict.json --model gpt-4o --out predictions/predictions_gpt-4o_adaptive.csv
```

**Legacy interface (backwards compatible):**
```bash
# Basic simulation
python src/sim.py --data data/experiment_dict.json --model gpt-4o --out predictions/predictions_gpt-4o.csv

# Monte Carlo binned simulation
python src/sim_mc.py --data data/experiment_dict.json --model gpt-4o --out predictions/predictions_gpt-4o_mc.csv

# Split simulation with adaptive prompts
python src/sim_split.py --data data/experiment_dict.json --model gpt-4o --out predictions/predictions_gpt-4o_split.csv
```

### Analysis Tools

```bash
# Process and evaluate existing predictions
python -m src.analysis.prediction_processor --data data/experiment_dict.json --pred_csv predictions/predictions_gemini-2.0.csv --out predictions/predictions_processed.csv

# Analyze reverse update patterns (weak evidence effects)
python -m src.analysis.reverse_update_analyzer --data data/experiment_dict.json --weak-only --include-second
```

## Key Components

### Modular Architecture

- **`common/`**: Shared utilities for data processing, evaluation, LLM clients, and parsing
- **`models/`**: Cognitive models including the RSA (Rational Speech Acts) implementation
- **`runners/`**: Different simulation strategies with clear, descriptive names
- **`analysis/`**: Tools for processing results and analyzing behavioral patterns

### RSA Model Implementation

The `models/rsa_model.py` implements the pragmatic reasoning framework from Barnett, Griffiths & Hawkins:

- **Literal Listener (L0)**: Treats evidence as unbiased samples
- **Pragmatic Speaker**: Chooses evidence to maximize persuasive utility  
- **Pragmatic Listener (J1)**: Inverts speaker model via Bayesian reasoning
- **Mixture Model**: Combines literal and pragmatic reasoning with participant-specific weights

### Simulation Types

1. **Pragmatic Simulation**: Main RSA model with formal mathematical framework
2. **Binned Simulation**: Discrete 10-bin responses for categorical analysis
3. **Adaptive Simulation**: Different prompts based on evidence classification (rational vs. irrational)

## Backwards Compatibility

All legacy file names are preserved and redirect to the new modular structure. Existing scripts and workflows continue to work without modification.

## Notes

- The experiment_dict.json file is large (598KB+) and contains the full experimental dataset
- Raw data files in `data/raw/` contain the original Prolific study data
- Prediction files use standardized naming: `predictions_<model-name>[_<variant>].csv`
- The RSA model parameters are fitted from the original paper (β=2.26, offset=-0.13)