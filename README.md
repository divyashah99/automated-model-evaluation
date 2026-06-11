# Automated Model Evaluation and Cross-Validation

Reproducible model-evaluation harness that loads a public dataset, performs k-fold cross-validation, fits the model on the full training split, and reports test-set metrics.

## Contents

- `evaluate_model.py` — CLI script that runs the full pipeline and logs results.
- `evaluation_demo.ipynb` — Jupyter Notebook that executes the script and displays output.
- `requirements.txt` — Python dependencies.

## Dataset

[Iris](https://archive.ics.uci.edu/dataset/53/iris) — a small, well-known classification dataset from the UCI ML Repository, bundled with scikit-learn (no network download required).

## Model

`sklearn.ensemble.RandomForestClassifier` (200 trees).

## Pipeline

1. Load Iris (`load_iris()`).
2. Stratified train/test split (80/20).
3. 5-fold stratified cross-validation on the training set (accuracy).
4. Fit on the full training set.
5. Score the held-out test set: **accuracy, precision (macro), recall (macro), F1 (macro)** + per-class classification report.

## Usage

```bash
pip install -r requirements.txt

# Run with defaults
python evaluate_model.py

# Override hyperparameters and log to file
python evaluate_model.py --folds 10 --test-size 0.25 --log-file evaluation.log

# Or run the notebook
jupyter notebook evaluation_demo.ipynb
```

## Example output

```
CV fold accuracies: [0.9583, 1.0, 0.9583, 0.9167, 0.9167]
CV mean accuracy: 0.9500 (+/- 0.0312)
Test accuracy: 0.9000
Test precision_macro: 0.9024
Test recall_macro: 0.9000
Test f1_macro: 0.8997
```
