# PPE Risk Calculator

## Purpose

This Streamlit application deploys the locked final model for individualized prediction of postoperative pericardial effusion after cardiac surgery. It is intended for research presentation, manuscript supplementary materials, and clinician-facing demonstration.

The app does not retrain, reselect variables, change preprocessing, change calibration, or invent risk thresholds.

## Single-Folder GitHub Layout

For GitHub upload, all required files are placed directly in one folder:

```text
app.py
README.md
requirements.txt
.gitignore
.gitattributes
GITHUB_UPLOAD_CHECKLIST.md
final_model.pkl
preprocessing_pipeline.pkl
variable_dictionary.csv
risk_thresholds.json
model_features.json
global_feature_importance.csv
example_input_output.csv
PACKAGE_MANIFEST.json
```

No subfolders are required for the GitHub upload package.

## Required Files

The app requires:

- `final_model.pkl`
- `preprocessing_pipeline.pkl`
- `variable_dictionary.csv`
- `risk_thresholds.json`
- `example_input_output.csv`

Optional but included:

- `model_features.json`
- `global_feature_importance.csv`

The app also supports the earlier nested development layout (`model/`, `config/`, `examples/`) if those folders exist.

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Run the command from the folder containing `app.py`.

## Input Variable Dictionary

The input form is generated from `variable_dictionary.csv`. The model-facing variable names and order are locked in `model_features.json`:

1. `cpb_time_min`
2. `GFR`
3. `surgical_atrial_fibrillation_ablation`
4. `aortic_cross_clamp_time_min`
5. `valve_replacement`
6. `atrial_fibrillation_or_flutter`
7. `tricuspid_valvuloplasty`
8. `urea`
9. `left_atrial_diameter`
10. `intraoperative_allogeneic_transfusion`

## Model Prediction Workflow

The app follows the original model workflow:

1. Collect one-row clinical inputs.
2. Build a raw input DataFrame using exact model feature names.
3. Fill non-displayed training columns with training-set imputation values from `preprocessing_pipeline.pkl`.
4. Apply the training `StandardScaler`.
5. Select the locked model feature order.
6. Predict with the final MLP base model.
7. Apply the logistic probability calibration model.
8. Display calibrated probability.

## Risk Stratification

The latest project artifacts provide one locked binary decision threshold:

```text
0.3234786430016844
```

Three-level low/intermediate/high risk thresholds were not present in the latest artifacts. They were not invented. The app therefore reports whether the predicted probability is below or at/above the locked selected threshold.

## Example Case Validation

`example_input_output.csv` contains example cases derived from the external validation artifact. The app recalculates each probability and compares it with the original probability using absolute error tolerance `1e-6`.

The validation table is available in the app under **Example case validation**.

## SHAP Explanation

Individual-level SHAP artifacts were not available in the current deployment folder. The app does not fabricate individual SHAP values.

The app shows global feature importance from `global_feature_importance.csv`.

## Disclaimer

This calculator is intended for research presentation and clinical decision-support demonstration only. It is not a diagnostic device and must not replace individualized clinical judgment, local protocols, or clinician assessment.

## Troubleshooting

- Missing model file: confirm `final_model.pkl` exists in the same folder as `app.py`.
- Missing preprocessing file: confirm `preprocessing_pipeline.pkl` exists.
- Feature mismatch: confirm `model_features.json` and `variable_dictionary.csv` contain the same model variable names.
- Validation failure: check feature order, preprocessing artifact, calibration model, and Python package versions.
- Need low/intermediate/high labels: provide a source-backed two-threshold risk-stratification file and update `risk_thresholds.json`.
