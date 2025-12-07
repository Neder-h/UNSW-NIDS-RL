# UNSW-NB15 NIDS

A polished Network Intrusion Detection System built on the UNSW-NB15 attack dataset. It targets multi-class classification of `attack_cat` labels using both classical scikit-learn baselines (Random Forest, optional XGBoost) and a PyTorch `MultiClassNet`, all powered by a shared ColumnTransformer preprocessing workflow. Saved artifacts support downstream inference and evaluation, and the package layout makes it easy to layer reinforcement learning agents on top of classifier outputs in the future.

## Project Overview
- **Goal**: Classify flows into attack categories (`Normal`, `Fuzzers`, `DoS`, etc.) via supervised models, then extend results with an RL controller that decides allow/block/flag actions.
- **Approach**: Load the merged CSV (`data/raw/UNSW_NB15_full.csv`), use stratified splits for train/val/test, preprocess numerics/categoricals with `ColumnTransformer`, benchmark classical estimators, and train a MultiClassNet in PyTorch with metrics/plots recorded for each run.

## Project Structure
- `data/`: raw vs. processed directories for downloaded CSVs and cleaned artifacts.
- `notebooks/`: EDA and demo notebooks (e.g., `01_eda_unsw_nb15.ipynb`, `02_demo_inference.ipynb`).
- `src/unsw_nids/`: package modules including `config.py`, `data_utils.py`, `preprocess.py`, `baselines.py`, `nn_models.py`, `train_nn.py`, `eval_utils.py`, and the RL stub under `rl/`.
- `scripts/`: executable entry points such as `train_baselines.py`, `train_nn.py`, and `evaluate_nn.py` to orchestrate training and evaluation.
- `models/`, `reports/`: generated artifacts and plots (gitignored).

## Installation
```bash
git clone <repo-url>
cd unsw-nids-rl
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage
- `python scripts/train_baselines.py`
- `python scripts/train_nn.py`
- `python scripts/evaluate_nn.py`

Each script loads the default dataset path but accepts overrides via CLI flags (e.g., `--dataset`, `--model-dir`).

## Future Work
- Add a reinforcement learning component that observes classifier outputs and chooses allow/block/flag decisions with reward signals derived from detection accuracy and risk preferences.
