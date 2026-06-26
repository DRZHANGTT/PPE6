# GitHub Upload Checklist

## Upload These Files

Upload these files directly into the repository root. Do not create subfolders.

```text
app.py
README.md
requirements.txt
.gitignore
.gitattributes
GITHUB_UPLOAD_CHECKLIST.md
PACKAGE_MANIFEST.json
final_model.pkl
preprocessing_pipeline.pkl
variable_dictionary.csv
risk_thresholds.json
model_features.json
global_feature_importance.csv
example_input_output.csv
```

## Do Not Upload

Do not upload runtime-only files:

```text
logs
__pycache__
*.pyc
.streamlit/secrets.toml
.venv
venv
```

## Before Making the Repository Public

- Confirm that `final_model.pkl` and `preprocessing_pipeline.pkl` can be shared.
- Confirm that `example_input_output.csv` is acceptable for public release. It contains example validation rows without identifiers, but it was derived from project validation data.
- Confirm that the single locked decision threshold is acceptable for the public calculator. The latest artifacts did not provide low/intermediate/high thresholds.
- Do not claim prospective validation unless separate evidence is added.

## Local Smoke Test

From the folder containing `app.py`:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open:

```text
http://127.0.0.1:8501
```
