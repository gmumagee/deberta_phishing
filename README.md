# Phishing DeBERTa Experiment

Lightweight phishing email classification experiment with two models:

- TF-IDF + Logistic Regression baseline
- DeBERTa sequence classifier

The active project is intentionally small. It keeps only the code needed to load
the dataset, train both models, evaluate them on the same held-out test set, and
write the core metrics.

## Active File Structure

```text
689final/
├── README.md
├── requirements.txt
├── main.py
├── config.py
├── data_utils.py
├── baseline.py
├── transformer_experiment.py
├── data/
│   └── phishing_email.csv
├── models/
│   └── deberta_phishing_model/
└── results/
```

Archived files from the larger reporting/XAI version are kept with `.old`
extensions. They are not imported by the lightweight run.

## Dataset

Place the dataset at:

```text
data/phishing_email.csv
```

Expected columns:

- `Email Text`
- `Email Type`

Expected labels:

- `Safe Email`
- `Phishing Email`

## Install

From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Recommended Python version: `3.11` or `3.12`.

## Run

Run the full experiment:

```bash
python main.py
```

Run only the baseline:

```bash
python main.py --mode baseline
```

Run only DeBERTa:

```bash
python main.py --mode deberta
```

## Outputs

The lightweight run writes:

```text
results/model_comparison.csv
results/deberta_training_log.csv
```

`model_comparison.csv` contains accuracy, precision, recall, and F1 for the
baseline and DeBERTa. `deberta_training_log.csv` records per-epoch validation
metrics and the selected phishing threshold.

## What Was Removed From Runtime

The lightweight version does not generate prediction CSVs, confusion matrix
plots, markdown summaries, LIME files, LITA-inspired plots, or human explanation
reports. Those were useful presentation artifacts, but they are not necessary to
run the experiment or reproduce the headline metrics.

## Notes

`config.py` points to the local DeBERTa checkpoint at:

```text
models/deberta_phishing_model/
```

If that checkpoint is present, the run uses it and avoids downloading from
Hugging Face. If it is missing, the code falls back to
`microsoft/deberta-base`.
