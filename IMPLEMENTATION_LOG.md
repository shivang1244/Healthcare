# Healthcare Prediction - Implementation Log

This document is updated side-by-side with implementation.

## Step 1 - Project Bootstrap (2026-03-16)
- Created project folder structure:
  - healthcare_prediction/src/data
  - healthcare_prediction/src/models
  - healthcare_prediction/src/explain
  - healthcare_prediction/config
  - healthcare_prediction/reports
  - healthcare_prediction/tests

## Step 2 - Scope Locked
- Domain: Healthcare (tabular EHR style workflow).
- Goal: Risk prediction with explainability and reliability-aware explanations.
- Baseline model: Logistic Regression + RandomForest.
- Initial dataset mode: Synthetic demo dataset (so project runs immediately).

## Step 3 - Core Configuration Added
- Added config/default.yaml with run, data, model, and explain sections.

## Step 4 - Data Pipeline Implemented
- Implemented synthetic EHR data generator with clinically meaningful risk signal.
- Implemented train/val/test stratified split utility.

## Step 5 - Model Training Implemented
- Added training script with Logistic Regression and RandomForest baselines.
- Added evaluation metrics: AUROC, AUPRC, Brier score.
- Added metrics export to reports/metrics.json.

## Step 6 - Explainability Implemented
- Added global feature explanation via permutation importance.
- Added local explanation proxy based on model importance and patient values.
- Added simple counterfactual suggestion generator.

## Step 7 - Reliability-Aware Explanations
- Added explanation reliability module with stability score and reliability bands.
- Integrated reliability output into final explanation report.

## Step 8 - Basic Tests Added
- Added smoke test for data generation and split integrity.
## Step 9 - Execution Validation
- Verified Python runtime: 3.13.6.
- Ran training command:
  - python -m src.models.train --config config/default.yaml
  - Result: Success, generated reports/metrics.json
- Ran explanation command:
  - python -m src.explain.run_explanations --config config/default.yaml
  - Result: Success, generated reports/explanations.json

## Step 10 - Test Runner Check
- Attempted: python -m pytest -q
- Result: Failed because pytest is not installed in current environment.
- Action required: install pytest (pip install pytest) before running tests.

## Step 11 - Current Status
- End-to-end prototype is implemented and runnable.
- Outputs are being generated in healthcare_prediction/reports.
- Live implementation log is this file and will continue to be updated in future iterations.
## Step 12 - Quality Refinements
- Adjusted synthetic risk intercept in src/data/dataset.py to improve label balance.
- Improved reliability logic in src/explain/reliability.py to compare top-k local contribution stability under perturbations.
- Improved counterfactual logic in src/explain/run_explanations.py:
  - Added normal ranges.
  - Added direction based on whether value is above/below normal range.
  - Added target_range in suggestion output.

## Step 13 - Re-Run After Refinements
- Re-ran training and explanation commands successfully.
- Updated reports generated:
  - healthcare_prediction/reports/metrics.json
  - healthcare_prediction/reports/explanations.json

## Step 14 - Current Results Snapshot
- Best model from current run: Logistic Regression.
- Test metrics (logreg):
  - AUROC: 0.8257
  - AUPRC: 0.5408
  - Brier: 0.1196
- Explanation report includes:
  - global_explanation
  - local_explanation
  - reliability (score + band)
  - counterfactual suggestions with target ranges

## Step 15 - Added CSV Input Mode
- Implemented a shared loader in src/data/dataset.py:
  - New function: load_input_data(cfg)
  - Supports data.mode = synthetic or csv
  - CSV validations added:
    - Required columns must exist
    - Numeric conversion enforced
    - No missing values in required columns
    - target must be binary (0/1)

## Step 16 - Training and Explanation Integration
- Updated src/models/train.py to use load_input_data(cfg).
- Updated src/explain/run_explanations.py to use load_input_data(cfg).
- Updated metrics payload to include dataset_mode, dataset_path, and n_samples.

## Step 17 - Config and Sample Data
- Updated config/default.yaml:
  - Added data.path: data/sample_patients.csv
- Created data/sample_patients.csv with required schema and example patient records.

## Step 18 - README Upgrade
- Expanded README.md with:
  - Supported Python versions
  - Setup and run steps
  - Input data modes (synthetic/csv)
  - Required CSV columns and validation rules
  - Example CSV row
  - Output file descriptions
  - How to switch config to CSV mode

## Step 19 - CSV Mode Validation
- Added config/csv_input.yaml for file-input runs.
- Executed:
  - python -m src.models.train --config config/csv_input.yaml
  - python -m src.explain.run_explanations --config config/csv_input.yaml
- Result: Both commands succeeded and regenerated reports outputs using CSV input.

## Step 20 - Disease-Wise Risk Prediction Added
- Added new module: src/explain/disease_risk.py
- Implemented rule-based disease risk assessment with Low/Medium/High levels for:
  - Diabetes / Hyperglycemia risk
  - Hypertension / cardiovascular risk
  - Kidney dysfunction risk
  - Respiratory compromise risk
  - Infection / sepsis-like risk
- Added reason text and advisory text for each disease risk output.

## Step 21 - Explanations Output Enhanced
- Updated src/explain/run_explanations.py:
  - Added disease_risk_assessment for the explained sample patient.
  - Added patient_risk_preview with per-patient:
    - predicted risk probability
    - predicted risk level (Low/Medium/High)
    - true target (for evaluation)
    - disease_risk_assessment list
- Added explain.preview_rows config usage to control preview patient count.

## Step 22 - Config and Docs Update
- Updated config/default.yaml: added explain.preview_rows.
- Updated README.md to document disease-wise risk outputs and preview rows.

## Step 23 - Validation
- Re-ran explanation pipeline on default config and csv_input config.
- reports/explanations.json now includes:
  - disease_risk_assessment
  - patient_risk_preview
## Step 24 - Local User Interface Added
- Added Streamlit UI at src/ui/app.py.
- UI supports:
  - CSV upload
  - Input validation for required columns
  - Risk prediction output per patient
  - Low/Medium/High risk labels
  - Disease-wise risk interpretation text
  - Downloadable results CSV

## Step 25 - UI Prediction Logic
- If uploaded CSV has `target`:
  - Trains Logistic Regression and RandomForest on uploaded data.
  - Selects best model by AUROC.
  - Predicts risk probability for each patient.
- If uploaded CSV has no `target`:
  - Uses risk proxy formula for probability scoring.
- For each patient:
  - Adds predicted_risk_probability
  - Adds predicted_risk_level
  - Adds possible_disease_risk summary

## Step 26 - UI Dependencies and Sample Input
- Updated requirements.txt with streamlit.
- Added sample unlabeled file: data/sample_patients_unlabeled.csv

## Step 27 - Documentation Update
- README updated with UI run command:
  - streamlit run src/ui/app.py
- README updated with UI capabilities.

## Step 28 - Validation
- Syntax check passed for UI module:
  - python -m py_compile src/ui/app.py
## Step 29 - Disease Mapping Improvement Requested
- Requirement captured: show not only risk level but also likely disease/condition and exact reason (e.g., high BP, high glucose, low BP weakness).

## Step 30 - New Clinical Rule Added
- Updated src/explain/disease_risk.py:
  - Added "Hypotension / weakness risk" rule.
  - Triggers on low BP (systolic < 90 or diastolic < 60) and compensatory tachycardia.
  - Returns advisory text for weakness/dizziness/perfusion concerns.

## Step 31 - UI Output Clarity Upgrade
- Updated src/ui/app.py:
  - Replaced generic disease label with structured per-row outputs:
    - primary_condition
    - possible_disease_risk
    - risk_drivers
  - Ordered result columns so these appear first.
  - Rounded predicted probabilities for readability.

## Step 32 - Docs and Validation
- Updated README.md to note low-BP weakness style alerts.
- Syntax validation passed:
  - python -m py_compile src/ui/app.py src/explain/disease_risk.py
## Step 33 - Hardcoded-only Concern Addressed
- Requirement captured: disease output should not rely only on fixed hardcoded rules for unseen data.

## Step 34 - Learned Disease Prediction Mode Added (UI)
- Updated src/ui/app.py to support optional disease label columns with prefix `disease_`.
- New mode when disease labels are present:
  - Trains multi-output RandomForest model for disease predictions.
  - Predicts per-disease probabilities.
  - Derives primary_condition and possible_disease_risk from learned probabilities.
- Retained rule-based mode as fallback only when disease labels are absent.

## Step 35 - Input/Validation Upgrade
- validate_input now accepts optional `disease_*` columns.
- Enforces binary values (0/1) for disease labels.
- UI displays disease prediction mode used for current upload.

## Step 36 - New Sample for Learned Disease Mode
- Added data/sample_patients_with_disease_labels.csv with `disease_*` columns.

## Step 37 - Documentation and Validation
- README updated with disease prediction modes and sample file reference.
- Syntax checks passed:
  - python -m py_compile src/ui/app.py src/explain/disease_risk.py
## Step 38 - Web Dataset Research + Source Catalog
- Added DATASET_SOURCES.md with dataset options and links:
  - MIMIC-IV
  - MIMIC-IV-ED
  - eICU-CRD
  - Synthea
  - NHANES

## Step 39 - Large Dataset Added to Workspace
- Added scripts/download_synthea_sample.ps1 to download/extract Synthea CSV bundle.
- Executed script successfully.
- Downloaded and extracted data under:
  - data/synthea_sample/unzipped/csv
- Largest files include observations.csv (~41 MB), encounters.csv (~15.7 MB).

## Step 40 - Build Disease-Labeled Training File
- Added src/data/prepare_synthea_dataset.py
  - Converts Synthea raw CSV into model-ready features.
  - Creates disease labels:
    - disease_hypertension
    - disease_diabetes
    - disease_kidney
    - disease_respiratory
    - disease_infection
    - disease_hypotension_weakness
  - Creates target label.
- Ran converter:
  - python -m src.data.prepare_synthea_dataset --synthea-csv-dir data/synthea_sample/unzipped/csv --out data/synthea_large_model_input.csv
- Output generated:
  - data/synthea_large_model_input.csv (1171 rows)

## Step 41 - Docs Updated
- README updated with large dataset setup commands and usage.
## Step 42 - Bigger Synthetic Population Option Added
- Added scripts/generate_synthea_population.ps1
  - Can generate large cohorts (e.g., 50,000 patients) using Synthea generator.
  - Requires git + Java installed on machine.
- Updated README with large-generation command.
## Step 43 - CSV Upload Error Fix (Single-Class Target)
- Issue observed in UI: training failed because uploaded file had only one `target` class.
- Root cause found: `data/synthea_large_model_input.csv` initially had target distribution {1: 1171}.

## Step 44 - UI Reliability Fix
- Updated src/ui/app.py:
  - Added guard in train_best_model for target class diversity.
  - If insufficient classes, UI now falls back to proxy risk scoring instead of crashing.
  - Added explicit mode captions:
    - risk_prediction_mode
    - disease_prediction_mode
  - Added warning note in UI when fallback is used.

## Step 45 - Dataset Generation Fix
- Updated src/data/prepare_synthea_dataset.py target logic to avoid all-positive labels.
- Regenerated dataset and verified target distribution is now balanced enough:
  - {0: 753, 1: 418}

## Step 46 - Validation
- Syntax check passed:
  - python -m py_compile src/ui/app.py src/data/prepare_synthea_dataset.py
## Step 47 - Optional Name Column Support Added
- Updated src/ui/app.py to support optional `name` column.
- Behavior:
  - If `name` exists and has values: values are carried to output.
  - If `name` exists but blank: no error; output keeps blank.
  - If `name` is missing: output still works and `name` is blank.
- Name is treated as text metadata and excluded from numeric validation.

## Step 48 - Large CSV Updated with Name Column
- Updated src/data/prepare_synthea_dataset.py to include `name` column in output.
- Regenerated data/synthea_large_model_input.csv.
- Verified header now starts with:
  - name,age,systolic_bp,...

## Step 49 - Docs + Validation
- README updated to document optional `name` column.
- Syntax checks passed:
  - python -m py_compile src/ui/app.py src/data/prepare_synthea_dataset.py
