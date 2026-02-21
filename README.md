# Sri Lanka GCE A/L 2020 University Suggestion Project (XGBoost + SHAP)

End-to-end machine learning assignment project using Sri Lanka A/L 2020 results data.

This repository includes:
- data preprocessing,
- model training and evaluation,
- SHAP explainability,
- Streamlit front-end for candidate-level predictions and university suggestions.

## Project Files

- `al_admission_xgboost.py` : main ML pipeline module
- `train_model.py` : clean training launcher
- `streamlit_app.py` : redesigned web UI
- `predict_candidate.py` : CLI inference for a single candidate
- `clean_dataset.py` : export cleaned CSV without training
- `SUBMISSION_GUIDE.md` : rubric mapping and submission checklist
- `2020_al_data_kaggle_upload_new_old_syllabi.csv` : dataset
- `requirements.txt` : dependencies

## ML Problem Setup

- Task: multiclass classification
- Target: stream-wise competitiveness band derived from Z-score percentile
  - `very_high` (top 10%)
  - `high` (10-25%)
  - `medium` (25-50%)
  - `emerging` (lower 50%)
- Main algorithm: `XGBClassifier` (XGBoost)
- Baselines: `DummyClassifier`, `LogisticRegression`

## Dataset Schema

Expected columns in CSV:

`index, stream, Zscore, district_rank, island_rank, al_year, sub1, sub1_r, sub2, sub2_r, sub3, sub3_r, cgt_r, ge_r, syllabus, birth_day, birth_month, birth_year, gender`

## Setup

```bash
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

## Quick Run Commands

```bash
# 1) Optional: generate cleaned CSV only
python3 clean_dataset.py --csv-path 2020_al_data_kaggle_upload_new_old_syllabi.csv --output-path 2020_al_data_cleaned.csv

# 2) Train model (main run)
python3 train_model.py --csv-path 2020_al_data_kaggle_upload_new_old_syllabi.csv --output-dir outputs_al --cleaned-csv-path 2020_al_data_cleaned.csv

# 3) Launch Streamlit UI
streamlit run streamlit_app.py

# 4) Single candidate CLI prediction (after training)
python3 predict_candidate.py --model-path outputs_al/model.joblib --stream COMMERCE --district COLOMBO --sub1 ECONOMICS --sub2 "BUSINESS STUDIES" --sub3 ACCOUNTING --sub1-r B --sub2-r C --sub3-r C --ge-r B --cgt-score 55
```

## Train Model

Full run:

```bash
python3 train_model.py \
  --csv-path 2020_al_data_kaggle_upload_new_old_syllabi.csv \
  --output-dir outputs_al \
  --cleaned-csv-path 2020_al_data_cleaned.csv
```

Fast run for quick testing:

```bash
python3 train_model.py \
  --csv-path 2020_al_data_kaggle_upload_new_old_syllabi.csv \
  --output-dir outputs_al_fast \
  --sample-size 120000 \
  --skip-shap
```

## Run Web UI

```bash
streamlit run streamlit_app.py
```

Fallback command:

```bash
python3 -m streamlit run streamlit_app.py
```

If you have an older artifact with missing subject options, retrain once:

```bash
python3 train_model.py --csv-path 2020_al_data_kaggle_upload_new_old_syllabi.csv --output-dir outputs_al_web --sample-size 120000 --skip-shap
```

UI behavior:
- shows only essential required inputs by default,
- renders subjects based on selected stream,
- pairs each selected subject with its own result input,
- keeps selected subjects stable after clicking prediction,
- includes district-aware university suggestion adjustment,
- shows course pathway suggestions separately from university list,
- keeps optional profile inputs under an expandable section.

## Clean CSV Only

```bash
python3 clean_dataset.py \
  --csv-path 2020_al_data_kaggle_upload_new_old_syllabi.csv \
  --output-path 2020_al_data_cleaned.csv
```

## CLI Single Prediction Example

```bash
python3 predict_candidate.py \
  --model-path outputs_al/model.joblib \
  --stream COMMERCE \
  --district COLOMBO \
  --sub1 ECONOMICS \
  --sub2 "BUSINESS STUDIES" \
  --sub3 ACCOUNTING \
  --sub1-r B \
  --sub2-r C \
  --sub3-r C \
  --ge-r B \
  --cgt-score 55
```

## Training Outputs

Typical files in `outputs_al/`:
- `model.joblib`
- `model_comparison.csv`
- `classification_report.csv`
- `confusion_matrix.png`
- `processed_dataset.csv`
- `shap_feature_importance.csv` (if SHAP enabled)
- `shap_feature_importance.png` (if SHAP enabled)
- `shap_interpretation.txt` (if SHAP enabled)

## Notes and Ethics

- Personal identifiers are not used for modeling.
- University suggestions are advisory and not official admissions decisions.
- Final decisions must use latest UGC policy, district quotas, and annual cutoffs.
