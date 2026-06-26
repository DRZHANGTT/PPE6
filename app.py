import html
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).parent


def first_existing_path(*paths):
    for path in paths:
        if path.exists():
            return path
    return paths[-1]


FINAL_MODEL_PATH = first_existing_path(APP_DIR / "model" / "final_model.pkl", APP_DIR / "final_model.pkl")
PREPROCESSING_PATH = first_existing_path(
    APP_DIR / "model" / "preprocessing_pipeline.pkl",
    APP_DIR / "preprocessing_pipeline.pkl",
)
VARIABLE_DICTIONARY_PATH = first_existing_path(
    APP_DIR / "config" / "variable_dictionary.csv",
    APP_DIR / "variable_dictionary.csv",
)
RISK_THRESHOLDS_PATH = first_existing_path(
    APP_DIR / "config" / "risk_thresholds.json",
    APP_DIR / "risk_thresholds.json",
)
MODEL_FEATURES_PATH = first_existing_path(
    APP_DIR / "config" / "model_features.json",
    APP_DIR / "model_features.json",
)
GLOBAL_IMPORTANCE_PATH = first_existing_path(
    APP_DIR / "config" / "global_feature_importance.csv",
    APP_DIR / "global_feature_importance.csv",
)
EXAMPLE_INPUT_OUTPUT_PATH = first_existing_path(
    APP_DIR / "examples" / "example_input_output.csv",
    APP_DIR / "example_input_output.csv",
)

REQUIRED_FILES = {
    "Final model bundle": FINAL_MODEL_PATH,
    "Preprocessing artifact": PREPROCESSING_PATH,
    "Variable dictionary": VARIABLE_DICTIONARY_PATH,
    "Risk thresholds": RISK_THRESHOLDS_PATH,
    "Example input/output file": EXAMPLE_INPUT_OUTPUT_PATH,
}


def configure_page():
    st.set_page_config(
        page_title="PPE Risk Calculator",
        page_icon=":stethoscope:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )


def load_css():
    st.markdown(
        """
        <style>
        :root {
            --page-bg: #F6FAFD;
            --card-bg: #FFFFFF;
            --primary: #174A7C;
            --primary-light: #2377B9;
            --accent-teal: #0F9F8F;
            --accent-violet: #7C3AED;
            --text-main: #111827;
            --text-muted: #6B7280;
            --border: #D9E2EC;
            --border-strong: #B8C8D8;
            --low-risk: #16A34A;
            --intermediate-risk: #F59E0B;
            --high-risk: #DC2626;
            --shadow-soft: 0 14px 34px rgba(15, 23, 42, 0.08);
            --shadow-card: 0 8px 20px rgba(15, 23, 42, 0.055);
        }
        html, body, [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at 8% 0%, rgba(35, 119, 185, 0.18), transparent 30%),
                radial-gradient(circle at 92% 4%, rgba(15, 159, 143, 0.16), transparent 28%),
                linear-gradient(135deg, #F8FBFF 0%, #F3F8FC 44%, #F9FBFC 100%);
            color: var(--text-main);
            font-family: Inter, Arial, Helvetica, sans-serif;
        }
        [data-testid="block-container"] {
            max-width: 1180px;
            padding-top: 28px;
            padding-bottom: 36px;
        }
        .header-card, .result-card, .disclaimer-card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 24px;
            box-shadow: var(--shadow-card);
            margin-bottom: 20px;
        }
        .result-card {
            margin-top: 0;
        }
        .header-card {
            position: relative;
            overflow: hidden;
            padding: 28px;
            border-color: rgba(23, 74, 124, 0.20);
            background:
                linear-gradient(135deg, rgba(255, 255, 255, 0.98), rgba(248, 252, 255, 0.96)),
                linear-gradient(135deg, rgba(35, 119, 185, 0.12), rgba(15, 159, 143, 0.10));
            box-shadow: var(--shadow-soft);
        }
        .header-card::before {
            content: "";
            position: absolute;
            inset: 0 0 auto 0;
            height: 5px;
            background: linear-gradient(90deg, #174A7C 0%, #2377B9 42%, #0F9F8F 78%, #7C3AED 100%);
        }
        .header-kicker {
            color: #0F766E;
            font-size: 12px;
            font-weight: 760;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin: 0 0 10px 0;
        }
        .header-title {
            color: var(--primary);
            font-size: 28px;
            line-height: 1.2;
            font-weight: 760;
            margin: 0 0 10px 0;
            letter-spacing: 0;
        }
        .header-subtitle, .muted {
            color: var(--text-muted);
            font-size: 15px;
            line-height: 1.55;
            margin: 0;
        }
        .layout-rule {
            height: 1px;
            background: linear-gradient(90deg, rgba(23, 74, 124, 0.18), rgba(15, 159, 143, 0.18));
            margin: 18px 0 0 0;
        }
        .section-title {
            color: var(--text-main);
            font-size: 18px;
            font-weight: 720;
            margin: 0 0 12px 0;
        }
        .small-label {
            color: var(--text-muted);
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.02em;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .probability {
            color: var(--text-main);
            font-size: 42px;
            font-weight: 780;
            line-height: 1.1;
            margin: 4px 0 12px 0;
            letter-spacing: 0;
        }
        .risk-badge {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 6px 12px;
            font-size: 13px;
            font-weight: 720;
            border: 1px solid var(--border);
            margin-bottom: 16px;
        }
        .result-card {
            position: relative;
            overflow: hidden;
            min-height: 198px;
            border-color: rgba(23, 74, 124, 0.22);
            background:
                linear-gradient(180deg, rgba(255, 255, 255, 0.98), rgba(248, 252, 255, 0.98)),
                linear-gradient(135deg, rgba(35, 119, 185, 0.10), rgba(15, 159, 143, 0.09));
        }
        .result-card::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, #174A7C, #2377B9, #0F9F8F);
        }
        .result-card::after {
            content: "";
            position: absolute;
            right: -48px;
            top: 22px;
            width: 150px;
            height: 150px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(35, 119, 185, 0.13), rgba(15, 159, 143, 0.02) 64%, transparent 70%);
            pointer-events: none;
        }
        .result-content {
            position: relative;
            z-index: 1;
        }
        .risk-low {
            color: var(--low-risk);
            background: rgba(22, 163, 74, 0.08);
            border-color: rgba(22, 163, 74, 0.22);
        }
        .risk-intermediate {
            color: #92400E;
            background: rgba(245, 158, 11, 0.12);
            border-color: rgba(245, 158, 11, 0.28);
        }
        .risk-high {
            color: var(--high-risk);
            background: rgba(220, 38, 38, 0.08);
            border-color: rgba(220, 38, 38, 0.24);
        }
        .interpretation {
            color: var(--text-main);
            font-size: 14px;
            line-height: 1.55;
            margin-bottom: 10px;
        }
        .threshold-note {
            color: var(--text-muted);
            font-size: 12px;
            line-height: 1.5;
            margin-top: 12px;
        }
        .stButton > button {
            border-radius: 8px;
            min-height: 38px;
            font-weight: 700;
            border: 1px solid var(--border-strong);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, var(--primary) 0%, var(--primary-light) 58%, var(--accent-teal) 100%);
            border-color: transparent;
            box-shadow: 0 8px 18px rgba(35, 119, 185, 0.22);
        }
        .stButton > button[kind="primary"]:hover {
            border-color: transparent;
            filter: brightness(0.98);
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 8px;
            border: 1px solid var(--border) !important;
            background:
                linear-gradient(180deg, rgba(255, 255, 255, 0.99), rgba(250, 253, 255, 0.99));
            box-shadow: var(--shadow-card);
            margin-bottom: 18px;
            margin-top: 0;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] > div {
            border-radius: 8px;
        }
        .input-panel-marker,
        .explanation-panel-marker {
            display: none;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.input-panel-marker) {
            min-height: 560px;
            margin-bottom: 0;
            border-color: rgba(23, 74, 124, 0.20) !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.input-panel-marker) [data-testid="stVerticalBlock"] {
            gap: 0.42rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.explanation-panel-marker) {
            min-height: 342px;
            margin-bottom: 0;
            border-color: rgba(23, 74, 124, 0.18) !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.explanation-panel-marker) [data-testid="stVerticalBlock"] {
            gap: 0.5rem;
        }
        .input-group-title {
            display: flex;
            align-items: center;
            gap: 8px;
            color: #174A7C;
            font-size: 12px;
            font-weight: 760;
            text-transform: uppercase;
            letter-spacing: 0.035em;
            line-height: 1.2;
            margin: 10px 0 2px 0;
            padding-top: 8px;
            border-top: 1px solid rgba(217, 226, 236, 0.82);
        }
        .input-group-title:first-of-type,
        .input-group-title-first {
            margin-top: 0;
            padding-top: 0;
            border-top: 0;
        }
        .input-group-title::before {
            content: "";
            width: 6px;
            height: 16px;
            border-radius: 99px;
            background: linear-gradient(180deg, #2377B9, #0F9F8F);
            flex: 0 0 auto;
        }
        div[data-testid="stHorizontalBlock"] {
            align-items: stretch;
        }
        div[data-testid="column"] {
            min-width: 0;
        }
        div[data-testid="stNumberInput"] input,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            border-radius: 8px;
            border-color: var(--border);
            min-height: 38px;
        }
        div[data-testid="stNumberInput"] input:focus,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {
            border-color: var(--primary-light);
            box-shadow: 0 0 0 2px rgba(35, 119, 185, 0.14);
        }
        label, .stSelectbox label, .stNumberInput label {
            color: var(--text-main) !important;
            font-weight: 650 !important;
            min-height: 28px;
            display: flex !important;
            align-items: flex-end;
            font-size: 12.5px !important;
            line-height: 1.25 !important;
        }
        [data-testid="stCaptionContainer"] {
            color: var(--text-muted);
        }
        div[data-testid="stDataFrame"] {
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid var(--border);
        }
        .importance-figure {
            background:
                linear-gradient(180deg, rgba(255, 255, 255, 0.98), rgba(248, 252, 255, 0.98));
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 14px 14px 12px 14px;
            margin-top: 10px;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.85);
        }
        .importance-header {
            display: flex;
            justify-content: space-between;
            gap: 12px;
            align-items: flex-end;
            padding-bottom: 10px;
            margin-bottom: 6px;
            border-bottom: 1px solid rgba(217, 226, 236, 0.85);
        }
        .importance-title {
            color: var(--text-main);
            font-size: 13px;
            font-weight: 760;
            line-height: 1.25;
        }
        .importance-axis {
            color: var(--text-muted);
            font-size: 10.5px;
            font-weight: 650;
            white-space: nowrap;
        }
        .importance-row {
            display: grid;
            grid-template-columns: minmax(112px, 1.05fr) minmax(110px, 1.4fr) 46px;
            gap: 10px;
            align-items: center;
            padding: 5px 0;
        }
        .importance-feature {
            display: flex;
            align-items: center;
            gap: 7px;
            min-width: 0;
            color: var(--text-main);
            font-size: 12px;
            line-height: 1.25;
            font-weight: 650;
        }
        .importance-rank {
            display: inline-flex;
            justify-content: center;
            align-items: center;
            flex: 0 0 22px;
            height: 22px;
            border-radius: 50%;
            color: #174A7C;
            background: rgba(35, 119, 185, 0.08);
            border: 1px solid rgba(35, 119, 185, 0.18);
            font-size: 10px;
            font-weight: 760;
        }
        .importance-label {
            overflow-wrap: anywhere;
        }
        .importance-track {
            height: 12px;
            border-radius: 999px;
            background: linear-gradient(90deg, #EEF4FA, #F7FAFD);
            border: 1px solid rgba(184, 200, 216, 0.72);
            overflow: hidden;
            position: relative;
        }
        .importance-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #174A7C 0%, #2377B9 52%, #0F9F8F 100%);
            box-shadow: 0 1px 4px rgba(23, 74, 124, 0.20);
        }
        .importance-value {
            color: #334155;
            font-size: 11px;
            text-align: right;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }
        .importance-footnote {
            color: var(--text-muted);
            font-size: 10.5px;
            line-height: 1.35;
            margin-top: 10px;
            padding-top: 9px;
            border-top: 1px solid rgba(217, 226, 236, 0.70);
        }
        @media (max-width: 760px) {
            .importance-row {
                grid-template-columns: 1fr;
                gap: 6px;
                padding: 9px 0;
            }
            .importance-value {
                text-align: left;
            }
            .importance-header {
                display: block;
            }
            .importance-axis {
                margin-top: 4px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def find_missing_files():
    return {label: path for label, path in REQUIRED_FILES.items() if not path.exists()}


@st.cache_resource
def load_model_artifacts():
    missing = find_missing_files()
    if missing:
        return {"missing_files": missing}

    model_bundle = joblib.load(FINAL_MODEL_PATH)
    preprocessing = joblib.load(PREPROCESSING_PATH)

    if MODEL_FEATURES_PATH.exists():
        model_feature_payload = json.loads(MODEL_FEATURES_PATH.read_text(encoding="utf-8"))
        model_features = model_feature_payload.get("model_features", [])
    else:
        model_features = model_bundle.get("selected_features", [])

    if not model_features:
        raise RuntimeError("No model feature list was found in model_features.json or the model bundle.")

    global_importance = None
    if GLOBAL_IMPORTANCE_PATH.exists():
        global_importance = pd.read_csv(GLOBAL_IMPORTANCE_PATH)

    return {
        "missing_files": {},
        "model_bundle": model_bundle,
        "preprocessing": preprocessing,
        "model_features": list(model_features),
        "global_importance": global_importance,
    }


@st.cache_data
def load_variable_dictionary():
    return pd.read_csv(VARIABLE_DICTIONARY_PATH)


@st.cache_data
def load_risk_thresholds():
    return json.loads(RISK_THRESHOLDS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_examples():
    return pd.read_csv(EXAMPLE_INPUT_OUTPUT_PATH)


def render_header():
    st.markdown(
        """
        <div class="header-card">
            <div class="header-kicker">Clinical research calculator</div>
            <h1 class="header-title">Web-based Risk Calculator for Postoperative Pericardial Effusion after Cardiac Surgery</h1>
            <p class="header-subtitle">
                This tool estimates the individualized risk of postoperative pericardial effusion after cardiac surgery
                based on the locked final machine learning model from the current project artifacts.
            </p>
            <div class="layout-rule"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def label_for_row(row):
    label = str(row.get("english_label") or row["variable_name"])
    unit = row.get("unit")
    if isinstance(unit, str) and unit.strip():
        label = f"{label} ({unit.strip()})"
    return label


def value_for_widget(row):
    value = row.get("default_value", np.nan)
    if pd.isna(value):
        return 0.0 if row.get("variable_type") != "binary" else 0
    return value


def render_binary_input(row, key):
    default = int(round(float(value_for_widget(row))))
    default = 1 if default == 1 else 0
    label = label_for_row(row)
    help_text = str(row.get("help_text") or "")
    return st.selectbox(
        label,
        options=[0, 1],
        index=[0, 1].index(default),
        format_func=lambda value: "Yes" if value == 1 else "No",
        key=key,
        help=help_text,
    )


def numeric_step(row):
    min_value = pd.to_numeric(row.get("min_value"), errors="coerce")
    max_value = pd.to_numeric(row.get("max_value"), errors="coerce")
    if pd.notna(min_value) and pd.notna(max_value):
        span = float(max_value - min_value)
        if span <= 10:
            return 0.1
        if span <= 100:
            return 1.0
    return 1.0


def render_continuous_input(row, key):
    default = float(value_for_widget(row))
    label = label_for_row(row)
    help_text = str(row.get("help_text") or "")
    return st.number_input(
        label,
        value=default,
        step=numeric_step(row),
        format="%.4f",
        key=key,
        help=help_text,
    )


def set_example_patient(examples, model_features):
    if examples.empty:
        return
    example = examples.iloc[0]
    for feature in model_features:
        if feature in example:
            st.session_state[f"input_{feature}"] = float(example[feature])


def reset_inputs(variable_dictionary):
    for _, row in variable_dictionary.iterrows():
        feature = row["variable_name"]
        st.session_state.pop(f"input_{feature}", None)
    st.session_state.pop("last_result", None)


def render_input_form(variable_dictionary, model_features, examples):
    missing = [feature for feature in model_features if feature not in set(variable_dictionary["variable_name"])]
    if missing:
        st.error(
            "The variable dictionary is missing these model features: "
            + ", ".join(missing)
            + ". Please update variable_dictionary.csv."
        )
        return {}, False

    user_inputs = {}
    warnings = []
    group_order = [
        "Preoperative status",
        "Laboratory values",
        "Echocardiography",
        "Intraoperative variables",
        "Clinical variables",
    ]
    groups = list(variable_dictionary["group"].fillna("Clinical variables").unique())
    ordered_groups = [group for group in group_order if group in groups]
    ordered_groups.extend([group for group in groups if group not in ordered_groups])

    with st.container(border=True):
        st.markdown('<div class="input-panel-marker"></div>', unsafe_allow_html=True)
        rendered_group_count = 0
        for group in ordered_groups:
            group_rows = variable_dictionary[variable_dictionary["group"].fillna("Clinical variables") == group]
            if group_rows.empty:
                continue
            title_class = "input-group-title"
            if rendered_group_count == 0:
                title_class += " input-group-title-first"
            st.markdown(
                f'<div class="{title_class}">{html.escape(str(group))}</div>',
                unsafe_allow_html=True,
            )
            rendered_group_count += 1
            columns = st.columns(2, gap="small")
            for idx, (_, row) in enumerate(group_rows.iterrows()):
                feature = row["variable_name"]
                key = f"input_{feature}"
                with columns[idx % 2]:
                    if str(row.get("variable_type", "")).lower() == "binary":
                        value = render_binary_input(row, key)
                    else:
                        value = render_continuous_input(row, key)
                    user_inputs[feature] = value

                    min_value = pd.to_numeric(row.get("min_value"), errors="coerce")
                    max_value = pd.to_numeric(row.get("max_value"), errors="coerce")
                    if pd.notna(min_value) and pd.notna(max_value):
                        if float(value) < float(min_value) or float(value) > float(max_value):
                            warnings.append(
                                f"{row.get('english_label', feature)} is outside the observed training range "
                                f"({float(min_value):g} to {float(max_value):g})."
                            )

        if warnings:
            st.warning(" ".join(warnings))

        calculate = st.button("Calculate Risk", type="primary", width="stretch")
    return user_inputs, calculate


def build_model_input(user_inputs, model_features):
    input_df = pd.DataFrame([{feature: user_inputs[feature] for feature in model_features}])
    input_df = input_df.apply(pd.to_numeric, errors="coerce")
    return input_df


def prepare_model_matrix(raw_input_df, artifacts):
    bundle = artifacts["model_bundle"]
    preprocessing = artifacts["preprocessing"]
    model_features = artifacts["model_features"]
    scaler = preprocessing.get("scaler") or bundle.get("scaler")
    impute_values = preprocessing.get("train_imputation_values")

    if scaler is None:
        raise RuntimeError("The preprocessing artifact does not contain the training StandardScaler.")
    if impute_values is None:
        raise RuntimeError("The preprocessing artifact does not contain training-set imputation values.")

    if hasattr(scaler, "feature_names_in_"):
        training_columns = list(scaler.feature_names_in_)
    else:
        training_columns = list(bundle.get("training_columns_raw", []))

    if not training_columns:
        raise RuntimeError("The scaler does not expose training feature names.")

    impute_values = pd.Series(impute_values).reindex(training_columns).fillna(0.0)
    base_values = np.tile(impute_values.to_numpy(dtype=float), (len(raw_input_df), 1))
    full_df = pd.DataFrame(base_values, columns=training_columns, index=raw_input_df.index)

    missing_model_inputs = [feature for feature in model_features if feature not in raw_input_df.columns]
    if missing_model_inputs:
        raise RuntimeError(
            "The input DataFrame is missing these model features: " + ", ".join(missing_model_inputs)
        )

    for feature in raw_input_df.columns:
        if feature in full_df.columns:
            full_df[feature] = pd.to_numeric(raw_input_df[feature], errors="coerce")

    full_df = full_df.fillna(impute_values)
    scaled = pd.DataFrame(
        scaler.transform(full_df[training_columns]),
        columns=training_columns,
        index=raw_input_df.index,
    )

    missing_after_scaling = [feature for feature in model_features if feature not in scaled.columns]
    if missing_after_scaling:
        raise RuntimeError(
            "The scaled input is missing these model features: " + ", ".join(missing_after_scaling)
        )

    return scaled[model_features]


def positive_class_index(model):
    classes = getattr(model, "classes_", None)
    if classes is None:
        return 1
    classes = list(classes)
    if 1 in classes:
        return classes.index(1)
    return len(classes) - 1


def model_probability_or_score(model, x_model):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x_model)
        return probabilities[:, positive_class_index(model)], "probability"
    if hasattr(model, "decision_function"):
        score = np.asarray(model.decision_function(x_model)).reshape(-1)
        return score, "decision_function"
    raise RuntimeError("The final model supports neither predict_proba nor decision_function.")


def calibration_input(raw_output, output_type, bundle):
    transform = bundle.get("calibration_score_transform", "")
    epsilon = float(bundle.get("calibration_score_epsilon", 1e-6))
    raw_output = np.asarray(raw_output, dtype=float).reshape(-1)

    if transform == "logit_positive_predict_proba_else_decision_function" and output_type == "probability":
        clipped = np.clip(raw_output, epsilon, 1 - epsilon)
        return np.log(clipped / (1 - clipped)).reshape(-1, 1)

    return raw_output.reshape(-1, 1)


def predict_risk(input_df, artifacts):
    bundle = artifacts["model_bundle"]
    model = bundle.get("base_model", bundle)
    calibrator = bundle.get("probability_calibrator")
    x_model = prepare_model_matrix(input_df, artifacts)
    raw_output, output_type = model_probability_or_score(model, x_model)

    if calibrator is not None:
        x_calibration = calibration_input(raw_output, output_type, bundle)
        if hasattr(calibrator, "predict_proba"):
            calibrated = calibrator.predict_proba(x_calibration)[:, positive_class_index(calibrator)]
            return calibrated
        if hasattr(calibrator, "predict"):
            return np.asarray(calibrator.predict(x_calibration), dtype=float).reshape(-1)
        raise RuntimeError("The calibration model supports neither predict_proba nor predict.")

    if output_type == "probability":
        return np.asarray(raw_output, dtype=float).reshape(-1)

    raise RuntimeError("Uncalibrated decision_function scores cannot be shown as probabilities.")


def classify_risk(probability, thresholds):
    labels = thresholds.get("labels", {})
    low_upper = thresholds.get("low_upper")
    intermediate_upper = thresholds.get("intermediate_upper")

    if low_upper is not None and intermediate_upper is not None:
        low_upper = float(low_upper)
        intermediate_upper = float(intermediate_upper)
        if probability <= low_upper:
            return {
                "label": labels.get("low", "Low risk"),
                "css_class": "risk-low",
                "interpretation": "Routine postoperative echocardiographic surveillance may be sufficient, according to local practice.",
                "note": f"Risk threshold source: low <= {low_upper:g}.",
            }
        if probability <= intermediate_upper:
            return {
                "label": labels.get("intermediate", "Intermediate risk"),
                "css_class": "risk-intermediate",
                "interpretation": "Consider closer assessment of fluid status and postoperative echocardiographic follow-up when clinically appropriate.",
                "note": f"Risk threshold source: {low_upper:g} < risk <= {intermediate_upper:g}.",
            }
        return {
            "label": labels.get("high", "High risk"),
            "css_class": "risk-high",
            "interpretation": "Consider intensified monitoring and early postoperative echocardiographic reassessment, together with individualized clinical judgment.",
            "note": f"Risk threshold source: risk > {intermediate_upper:g}.",
        }

    threshold = thresholds.get("decision_threshold") or thresholds.get("final_threshold")
    if threshold is None:
        raise RuntimeError("No usable risk threshold was found in risk_thresholds.json.")
    threshold = float(threshold)

    if probability >= threshold:
        return {
            "label": labels.get("above_threshold", "At or above selected threshold"),
            "css_class": "risk-high",
            "interpretation": "The predicted probability is at or above the locked model decision threshold. Consider closer clinical assessment and postoperative echocardiographic follow-up when appropriate.",
            "note": f"Single locked threshold: {threshold:.6f}. Three-level low/intermediate/high thresholds were not present in the current artifacts.",
        }

    return {
        "label": labels.get("below_threshold", "Below selected threshold"),
        "css_class": "risk-low",
        "interpretation": "The predicted probability is below the locked model decision threshold. Routine postoperative surveillance may be sufficient according to local practice.",
        "note": f"Single locked threshold: {threshold:.6f}. Three-level low/intermediate/high thresholds were not present in the current artifacts.",
    }


def render_result(probability, risk):
    probability_text = f"{probability * 100:.1f}%"
    label = html.escape(risk["label"])
    interpretation = html.escape(risk["interpretation"])
    note = html.escape(risk["note"])
    css_class = html.escape(risk["css_class"])
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-content">
                <div class="small-label">Predicted risk of PPE</div>
                <div class="probability">{probability_text}</div>
                <div class="risk-badge {css_class}">{label}</div>
                <div class="interpretation">{interpretation}</div>
                <div class="threshold-note">{note}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_placeholder_result():
    st.markdown(
        """
        <div class="result-card">
            <div class="result-content">
                <div class="small-label">Predicted risk of PPE</div>
                <div class="probability">--</div>
                <div class="interpretation">Enter patient variables and calculate risk to view the model output.</div>
                <div class="threshold-note">The calculator uses the locked model artifacts in this deployment folder.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def feature_label_mapping():
    try:
        variable_dictionary = load_variable_dictionary()
    except Exception:
        return {}
    if not {"variable_name", "english_label"}.issubset(variable_dictionary.columns):
        return {}
    mapping = {}
    for _, row in variable_dictionary.iterrows():
        variable_name = row.get("variable_name")
        label = row.get("english_label")
        if isinstance(variable_name, str) and isinstance(label, str) and label.strip():
            mapping[variable_name] = label.strip()
    return mapping


def render_horizontal_importance_chart(global_importance):
    top = global_importance.copy()
    top["Mean_abs_SHAP"] = pd.to_numeric(top["Mean_abs_SHAP"], errors="coerce")
    top = top.dropna(subset=["Feature", "Mean_abs_SHAP"])
    top = top.sort_values("Mean_abs_SHAP", ascending=False).head(5)
    if top.empty:
        st.info("Global importance values are unavailable in the current deployment.")
        return

    label_map = feature_label_mapping()
    max_value = float(top["Mean_abs_SHAP"].max())
    rows_html = []
    for rank, (_, row) in enumerate(top.iterrows(), start=1):
        feature = str(row["Feature"])
        label = label_map.get(feature, feature.replace("_", " "))
        value = float(row["Mean_abs_SHAP"])
        width = 100.0 if max_value <= 0 else max(3.0, value / max_value * 100.0)
        safe_label = html.escape(label)
        rows_html.append(
            '<div class="importance-row">'
            '<div class="importance-feature">'
            f'<span class="importance-rank">{rank}</span>'
            f'<span class="importance-label">{safe_label}</span>'
            "</div>"
            f'<div class="importance-track" aria-label="{safe_label} mean absolute SHAP">'
            f'<div class="importance-fill" style="width: {width:.2f}%"></div>'
            "</div>"
            f'<div class="importance-value">{value:.3f}</div>'
            "</div>"
        )

    chart_html = (
        '<div class="importance-figure">'
        '<div class="importance-header">'
        '<div class="importance-title">Top global contributors</div>'
        '<div class="importance-axis">Mean absolute SHAP</div>'
        "</div>"
        f"{''.join(rows_html)}"
        '<div class="importance-footnote">'
        "Bars are scaled to the largest displayed value. "
        "This is a global importance summary, not an individual-level SHAP explanation."
        "</div>"
        "</div>"
    )
    if hasattr(st, "html"):
        st.html(chart_html)
    else:
        st.markdown(chart_html, unsafe_allow_html=True)


def render_explanation(artifacts):
    st.markdown('<div class="section-title">Model explanation</div>', unsafe_allow_html=True)
    global_importance = artifacts.get("global_importance")
    if global_importance is None or global_importance.empty:
        st.info("Individual-level SHAP explanation is not available in the current deployment, and no global importance file was provided.")
        return

    st.caption(
        "Individual-level SHAP explanation is not available in the current deployment. "
        "The following variables were important in the overall model."
    )
    if {"Feature", "Mean_abs_SHAP"}.issubset(global_importance.columns):
        render_horizontal_importance_chart(global_importance)
    else:
        st.dataframe(global_importance.head(5), hide_index=True, width="stretch")


def run_example_validation(artifacts):
    examples = load_examples()
    model_features = artifacts["model_features"]
    if "original_probability" not in examples.columns:
        raise RuntimeError("example_input_output.csv must contain original_probability.")
    missing = [feature for feature in model_features if feature not in examples.columns]
    if missing:
        raise RuntimeError("Example file is missing model feature columns: " + ", ".join(missing))

    input_df = examples[model_features].apply(pd.to_numeric, errors="coerce")
    predicted = predict_risk(input_df, artifacts)
    original = pd.to_numeric(examples["original_probability"], errors="coerce").to_numpy(dtype=float)
    abs_error = np.abs(predicted - original)
    tolerance = 1e-6
    case_ids = examples["case_id"] if "case_id" in examples.columns else pd.Series(range(1, len(examples) + 1))
    return pd.DataFrame(
        {
            "Case ID": case_ids,
            "Original probability": original,
            "Streamlit probability": predicted,
            "Absolute error": abs_error,
            "Pass/Fail": np.where(abs_error <= tolerance, "Pass", "Fail"),
        }
    )


def render_validation_panel(artifacts):
    with st.expander("Example case validation", expanded=False):
        try:
            validation = run_example_validation(artifacts)
        except Exception as exc:
            st.error(f"Example validation could not be completed: {exc}")
            return

        failures = validation[validation["Pass/Fail"] != "Pass"]
        if failures.empty:
            st.success("All example cases match the original probabilities within 1e-6.")
        else:
            st.error(
                "One or more example cases failed validation. Check feature order, preprocessing, calibration, and package versions."
            )
        st.dataframe(
            validation.style.format(
                {
                    "Original probability": "{:.8f}",
                    "Streamlit probability": "{:.8f}",
                    "Absolute error": "{:.2e}",
                }
            ),
            hide_index=True,
            width="stretch",
        )


def render_disclaimer():
    st.markdown(
        """
        <div class="disclaimer-card">
            <div class="section-title">Research-use disclaimer</div>
            <p class="muted">
                This calculator is intended for research presentation and clinical decision-support demonstration only.
                It is not a diagnostic device and must not replace individualized clinical judgment, local protocols,
                or clinician assessment.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    configure_page()
    load_css()
    render_header()

    artifacts = load_model_artifacts()
    if artifacts.get("missing_files"):
        st.error("Required deployment files are missing.")
        missing_df = pd.DataFrame(
            [
                {"Required file": label, "Expected path": str(path.relative_to(APP_DIR))}
                for label, path in artifacts["missing_files"].items()
            ]
        )
        st.dataframe(missing_df, hide_index=True, width="stretch")
        render_disclaimer()
        return

    variable_dictionary = load_variable_dictionary()
    thresholds = load_risk_thresholds()
    examples = load_examples()

    left_col, right_col = st.columns([2, 1], gap="large")
    with left_col:
        user_inputs, calculate = render_input_form(variable_dictionary, artifacts["model_features"], examples)

    if calculate and user_inputs:
        try:
            input_df = build_model_input(user_inputs, artifacts["model_features"])
            probability = float(predict_risk(input_df, artifacts)[0])
            risk = classify_risk(probability, thresholds)
            st.session_state["last_result"] = {"probability": probability, "risk": risk}
        except Exception as exc:
            st.session_state.pop("last_result", None)
            st.error(f"Prediction could not be completed: {exc}")

    with right_col:
        result = st.session_state.get("last_result")
        if result:
            render_result(result["probability"], result["risk"])
        else:
            render_placeholder_result()
        with st.container(border=True):
            st.markdown('<div class="explanation-panel-marker"></div>', unsafe_allow_html=True)
            render_explanation(artifacts)

    render_validation_panel(artifacts)
    render_disclaimer()


if __name__ == "__main__":
    main()
