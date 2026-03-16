# Healthcare Prediction (XAI Decision Support)

This project implements a practical, reproducible pipeline for healthcare risk prediction with explainability and reliability-aware outputs.

## Features
- Baseline binary risk prediction models (Logistic Regression, Random Forest).
- Global explanation (permutation importance).
- Local explanation (top feature contribution proxy).
- Explanation reliability score and band (High/Medium/Low).
- Counterfactual-style suggestions with target ranges.
- Disease-wise risk interpretation (Low/Medium/High) with reason text and advisory.

## Python Version
- Recommended: Python 3.11
- Supported: Python 3.10 to 3.12

## Setup
1. Create and activate virtual environment (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Input Data Modes
You can run the project in two modes via `config/default.yaml`:

- `data.mode: synthetic`
  - Generates synthetic patient records internally.
  - Uses `data.n_samples`.

- `data.mode: csv`
  - Reads patient records from `data.path`.
  - Example file included: `data/sample_patients.csv`.

## Required CSV Input Format
Your CSV must include exactly these required columns:

- `age`
- `systolic_bp`
- `diastolic_bp`
- `heart_rate`
- `glucose`
- `creatinine`
- `wbc`
- `spo2`
- `respiratory_rate`
- `temperature`
- `target`

Optional column:
- `name` (can be blank; blank names are allowed and kept blank in output)

Rules:
- All required columns must exist.
- Values must be numeric.
- `target` must be binary: `0` or `1`.
- No missing values in required columns.

## Example CSV Record
```csv
age,systolic_bp,diastolic_bp,heart_rate,glucose,creatinine,wbc,spo2,respiratory_rate,temperature,target
67,148,88,104,210,1.9,14.2,91,26,38.4,1
```

## How To Run
From project root (`healthcare_prediction`):

1. Train models:
   ```powershell
   python -m src.models.train --config config/default.yaml
   ```

2. Generate explanations:
   ```powershell
   python -m src.explain.run_explanations --config config/default.yaml
   ```

## Run Local UI
From project root (`healthcare_prediction`):

```powershell
streamlit run src/ui/app.py
```

What you can do in UI:
- Upload a patient CSV.
- Get predicted risk probability and risk level (Low/Medium/High).
- See possible disease risks based on patient vitals/labs (including hypotension/weakness style alerts for low BP).
- Download prediction output as CSV.

### Disease Prediction Modes in UI
- `Learned mode (recommended for reliability on unseen patterns)`:
  - Include disease label columns in CSV with prefix `disease_`.
  - Example: `disease_hypertension`, `disease_diabetes`, `disease_kidney`.
  - UI trains a multi-output model and predicts disease probabilities.
- `Rule fallback mode`:
  - If disease label columns are not provided, UI uses clinical rule interpretation only.

Sample file with disease labels:
- `data/sample_patients_with_disease_labels.csv`

## Large Dataset Setup (Synthea)
1. Download and extract Synthea CSV bundle:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/download_synthea_sample.ps1
   ```
2. Build model-ready disease-labeled dataset:
   ```powershell
   python -m src.data.prepare_synthea_dataset --synthea-csv-dir data/synthea_sample/unzipped/csv --out data/synthea_large_model_input.csv
   ```
3. Upload `data/synthea_large_model_input.csv` in the UI.

Optional: generate much larger synthetic cohorts (requires `git` + Java):
```powershell
powershell -ExecutionPolicy Bypass -File scripts/generate_synthea_population.ps1 -Population 50000
```
Then prepare model input from generated CSV folder using `prepare_synthea_dataset.py`.

Notes:
- This provides a larger development dataset with `disease_*` labels for learned disease prediction.
- For real-world publication-strength validation, use credentialed clinical datasets (MIMIC/eICU) listed in `DATASET_SOURCES.md`.

## Output Files
- `reports/metrics.json`
  - Model metrics (AUROC, AUPRC, Brier), selected best model, dataset metadata.
- `reports/explanations.json`
  - Global/local explanation, reliability score/band, and counterfactual suggestions.
  - Disease risk assessment for an explained sample patient.
  - Per-patient preview containing predicted risk probability and disease risk labels.

## Switching to CSV Input
In `config/default.yaml`:
```yaml
data:
  mode: csv
  path: data/sample_patients.csv

explain:
  preview_rows: 5
```

## Project Layout
- `src/data`: dataset generation/loading and split logic.
- `src/models`: model training and metric reporting.
- `src/explain`: explanation generation and reliability scoring.
- `config`: runtime configuration.
- `data`: input CSV files.
- `reports`: generated output files.
- `tests`: smoke tests.
