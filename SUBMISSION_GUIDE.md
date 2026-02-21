# Submission Guide (Mapped to Assignment Rubric)

## 1. Problem Definition and Dataset Collection
- Problem: predict competitiveness for Sri Lankan government university admission from A/L 2020 records.
- Dataset: `2020_al_data_kaggle_upload_new_old_syllabi.csv`.
- Size: ~337k records raw; filtered to valid streams for modeling.
- Preprocessing:
  - stream filtering to main A/L streams,
  - grade-to-points encoding,
  - CGT numeric parsing,
  - age feature engineering,
  - target label creation from stream-wise Z-score percentile bands.

## 2. New Algorithm Selection
- Main model: `XGBClassifier` (XGBoost multiclass).
- Baselines: `DummyClassifier`, `LogisticRegression`.
- Rationale: captures non-linear feature interactions better than linear and simple baselines.

## 3. Training and Evaluation
- Splits: stratified Train/Validation/Test (60/20/20).
- Hyperparameters: configurable through CLI flags in `al_admission_xgboost.py`.
- Metrics:
  - Accuracy,
  - Macro-F1,
  - Top-2 Accuracy,
  - Confusion matrix,
  - full class-wise classification report.
- Output files: `model_comparison.csv`, `classification_report.csv`, `confusion_matrix.png`.

## 4. Explainability
- Method: SHAP feature importance for the trained XGBoost model.
- Output files:
  - `shap_feature_importance.csv`,
  - `shap_feature_importance.png`,
  - `shap_interpretation.txt`.

## 5. Critical Discussion (to include in report)
- Model predicts competitiveness bands, not guaranteed admission.
- University suggestions are heuristic tier recommendations.
- Potential biases:
  - class imbalance,
  - cohort/year dependence,
  - proxy effects from demographic/profile fields.
- Always validate with official UGC annual cutoffs and district quota policies.

## 6. Report Quality and Technical Clarity
- Include architecture diagram, preprocessing table, metric tables, and SHAP interpretation.
- Use exact commands from README for reproducibility.

## 7. Bonus Front-End Integration
- Streamlit app: `streamlit_app.py`.
- Features:
  - candidate data input,
  - prediction probabilities,
  - competitiveness band output,
  - university suggestions by stream and estimated/known Z-score.

## Commands for Demo
- Train model:
  - `python3 train_model.py --csv-path 2020_al_data_kaggle_upload_new_old_syllabi.csv --output-dir outputs_al`
- Run web app:
  - `streamlit run streamlit_app.py`
- CLI single prediction example:
  - `python3 predict_candidate.py --stream COMMERCE --sub1 ECONOMICS --sub2 "BUSINESS STUDIES" --sub3 ACCOUNTING --sub1-r B --sub2-r C --sub3-r C --ge-r B --cgt-score 55`
