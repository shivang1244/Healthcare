# Dataset Sources for Disease Prediction (Updated: 2026-03-16)

## 1) MIMIC-IV (Real Clinical Data, very large)
- Source: https://physionet.org/content/mimiciv/3.1/
- Size/coverage: 364k+ patients, 546k+ admissions (v3.0+ release notes)
- Labels: ICD diagnosis tables available.
- Access: Credentialed access + training + DUA required.
- Best use: strong research-grade disease prediction.

## 2) MIMIC-IV-ED (Real ED Data, large)
- Source: https://physionet.org/content/mimic-iv-ed/2.2/
- Size/coverage: ~425k ED stays.
- Labels: ED discharge diagnosis ICD codes.
- Access: Credentialed (PhysioNet).
- Best use: triage/risk and diagnosis modeling.

## 3) eICU-CRD (Real ICU Data, large)
- Source: https://physionet.org/content/eicu-crd/2.0/
- Size/coverage: 200k+ ICU admissions.
- Labels: diagnosis + APACHE + treatment data.
- Access: Credentialed access + training + DUA.
- Best use: ICU disease/risk prediction.

## 4) Synthea (Synthetic, open, scalable)
- Source: https://synthetichealth.github.io/synthea/
- CSV bundle link: https://synthetichealth.github.io/synthea-sample-data/downloads/synthea_sample_data_csv_apr2020.zip
- Access: Open, no privacy restrictions.
- Best use: development, pipeline testing, large-scale simulation before credentialed data.

## 5) NHANES (Public survey/biomarker data)
- Tutorial source: https://wwwn.cdc.gov/nchs/nhanes/tutorials/datasets.aspx/1000
- Notes: data is split across modules (XPT), can build disease labels from questionnaire + labs.
- Access: public.
- Best use: epidemiology features and disease risk studies.

## Recommendation for Your Project
1. Start now with Synthea large synthetic data (immediate, no legal barrier).
2. Move to MIMIC-IV/eICU for publication-strength external validation.
