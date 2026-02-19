# Young_Middle_ICH_app.py
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import streamlit as st
import shap
import streamlit.components.v1 as components

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier


# =========================
# Page Setup (Minimal, ICH only)
# =========================
st.set_page_config(page_title="Young & Middle-aged ICH Predictor", page_icon="🧠", layout="centered")

# Hide Streamlit default chrome
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown("## 🧠 Young & Middle-aged ICH Outcome Predictor")
st.markdown("<span style='color:gray'>Enter feature values and click <b>Predict</b>.</span>", unsafe_allow_html=True)


# =========================
# Data file in GitHub repo root (NO uploader)
# =========================
DATA_FILE = "Merged_Data.xlsx"

# Target column (auto-detect)
TARGET_CANDIDATES = ["Discharge_outcome", "Outcome", "target", "label", "y"]

# Fixed feature list (your 8 variables)
FEATURES = [
    "Tea_intake_freq",
    "Altered_mental_status",
    "Hematoma_volume",
    "Lymphocyte_pct",
    "Monocyte_pct",
    "Glucose",
    "ALP",
    "CK",
]

# Display names (English)
DISPLAY_NAME = {
    "Tea_intake_freq": "Carbonated beverage intake",
    "Altered_mental_status": "Altered mental status",
    "Hematoma_volume": "Hematoma volume",
    "Lymphocyte_pct": "Lymphocyte (%)",
    "Monocyte_pct": "Monocyte (%)",
    "Glucose": "Glucose",
    "ALP": "ALP",
    "CK": "CK",
}

# Category mappings (English)
# Tea_intake_freq codes: 0/1/2
TEA_LABELS = {
    0: "No carbonated drinks",
    1: "<250 mL/day",
    2: "≥250 mL/day",
}
# Altered_mental_status codes: 0/1
AMS_LABELS = {
    0: "No",
    1: "Yes",
}

# Page output label (you can rename if needed)
POSITIVE_EVENT_NAME = "Poor outcome"


# =========================
# Helpers
# =========================
def make_ohe_dense():
    try:
        return OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(drop="first", handle_unknown="ignore", sparse=False)

def guess_target(df: pd.DataFrame):
    lower = {c.lower(): c for c in df.columns}
    for t in TARGET_CANDIDATES:
        if t.lower() in lower:
            return lower[t.lower()]
    # fallback: strict 0/1
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.dropna().isin([0, 1]).all() and s.nunique(dropna=True) == 2:
            return c
    return None

def coerce_binary_target(y: pd.Series) -> pd.Series:
    y2 = pd.to_numeric(y, errors="coerce")
    if y2.dropna().isin([0, 1]).all():
        return y2.astype(int)
    uniq = list(pd.Series(y).dropna().unique())
    if len(uniq) == 2:
        mapping = {uniq[0]: 0, uniq[1]: 1}
        return pd.Series(y).map(mapping).astype(int)
    raise ValueError("Target must be binary (0/1 or two categories).")

def normalize_categorical_codes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert Tea_intake_freq and Altered_mental_status into English labels
    so UI + model share the same readable categories.
    """
    out = df.copy()

    # Tea_intake_freq: 0/1/2 -> English labels
    if "Tea_intake_freq" in out.columns:
        s = out["Tea_intake_freq"]

        def map_tea(v):
            if pd.isna(v):
                return np.nan
            # already label
            if str(v) in TEA_LABELS.values():
                return str(v)
            vv = pd.to_numeric(v, errors="coerce")
            if pd.notna(vv):
                vv = int(vv)
                return TEA_LABELS.get(vv, str(v))
            return str(v)

        out["Tea_intake_freq"] = s.apply(map_tea).astype("category")

    # Altered_mental_status: 0/1 -> Yes/No
    if "Altered_mental_status" in out.columns:
        s = out["Altered_mental_status"]

        def map_ams(v):
            if pd.isna(v):
                return np.nan
            if str(v) in AMS_LABELS.values():
                return str(v)
            vv = pd.to_numeric(v, errors="coerce")
            if pd.notna(vv):
                vv = int(vv)
                return AMS_LABELS.get(vv, str(v))
            return str(v)

        out["Altered_mental_status"] = s.apply(map_ams).astype("category")

    return out

def get_ct_feature_names(ct: ColumnTransformer):
    try:
        return np.array(ct.get_feature_names_out(), dtype=object)
    except Exception:
        # fallback for older sklearn
        names = []
        for name, trans, cols in ct.transformers_:
            if trans == "drop":
                continue
            if trans == "passthrough":
                names.extend([f"{name}__{c}" for c in cols])
            else:
                try:
                    ohe_names = trans.get_feature_names_out(cols)
                    names.extend([f"{name}__{x}" for x in ohe_names])
                except Exception:
                    for i, c in enumerate(cols):
                        cats = list(trans.categories_[i])
                        for cat in cats[1:]:
                            names.append(f"{name}__{c}_{cat}")
        return np.array(names, dtype=object)

def aggregate_shap_to_original(shap_encoded, enc_names, original_cols, cat_cols, num_cols):
    """
    Aggregate one-hot SHAP back to original 8 features (clean force plot).
    """
    name2idx = {str(n): i for i, n in enumerate(enc_names)}
    agg_vals, agg_names = [], []

    for col in original_cols:
        if col in cat_cols:
            prefix = f"cat__{col}_"
            hits = [n for n in enc_names if str(n).startswith(prefix)]
            if not hits:
                agg_vals.append(0.0)
            else:
                agg_vals.append(float(np.sum([shap_encoded[name2idx[str(h)]] for h in hits])))
            agg_names.append(col)
        else:
            key = f"num__{col}"
            if key in name2idx:
                agg_vals.append(float(shap_encoded[name2idx[key]]))
            else:
                # fallback
                hits = [n for n in enc_names if str(n).endswith(f"__{col}")]
                agg_vals.append(float(shap_encoded[name2idx[str(hits[0])]]) if hits else 0.0)
            agg_names.append(col)

    return np.array(agg_vals, dtype=float), agg_names

def render_force_plot(base_value, shap_values, feature_values, feature_names, height=180):
    try:
        force = shap.force_plot(
            base_value,
            shap_values,
            feature_values,
            feature_names=feature_names,
            matplotlib=False
        )
        js = shap.getjs()
        try:
            body = force.html()
        except Exception:
            body = str(force)
        html = f"<head>{js}</head><body>{body}</body>"
        components.html(html, height=height, scrolling=True)
    except Exception:
        st.info("SHAP plot is not available in this environment.")


# =========================
# Load + Train (cached)
# =========================
@st.cache_resource(show_spinner=False)
def load_and_train():
    if not os.path.exists(DATA_FILE):
        st.error("Merged_Data.xlsx was not found in the GitHub repo root.")
        st.stop()

    df0 = pd.read_excel(DATA_FILE)
    if df0.empty:
        st.error("Merged_Data.xlsx is empty.")
        st.stop()

    # target
    tgt = guess_target(df0)
    if tgt is None:
        st.error("Target column not found. Please name it Discharge_outcome (0/1).")
        st.stop()

    # required features
    missing = [c for c in FEATURES if c not in df0.columns]
    if missing:
        st.error(f"Missing required feature columns: {missing}")
        st.stop()

    df1 = df0[[tgt] + FEATURES].copy()

    # normalize categorical codes to English labels
    df1 = normalize_categorical_codes(df1)

    y = coerce_binary_target(df1[tgt])
    X = df1[FEATURES].copy()

    # Explicit cat/num
    cat_cols = ["Tea_intake_freq", "Altered_mental_status"]
    num_cols = [c for c in FEATURES if c not in cat_cols]

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", make_ohe_dense())
    ])
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    pre = ColumnTransformer([
        ("cat", cat_pipe, cat_cols),
        ("num", num_pipe, num_cols),
    ], remainder="drop")

    # RF params chosen to match your earlier best run
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=30,
        max_features="log2",
        min_samples_split=2,
        min_samples_leaf=1,
        bootstrap=False,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    pipe = Pipeline([
        ("preprocessor", pre),
        ("classifier", clf)
    ])

    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe.fit(X_tr, y_tr)

    return pipe, X_tr, X_va, cat_cols, num_cols

model, X_tr, X_va, cat_cols, num_cols = load_and_train()


# =========================
# Input UI (English only)
# =========================
st.markdown("### Inputs")

# numeric defaults: medians from training split
medians = {}
for c in num_cols:
    medians[c] = float(np.nanmedian(pd.to_numeric(X_tr[c], errors="coerce")))

with st.form("predict_form"):
    tea_option = st.selectbox(DISPLAY_NAME["Tea_intake_freq"], list(TEA_LABELS.values()), index=0)
    ams_option = st.radio(DISPLAY_NAME["Altered_mental_status"], list(AMS_LABELS.values()), horizontal=True)

    inputs_num = {}
    for c in num_cols:
        inputs_num[c] = st.number_input(DISPLAY_NAME.get(c, c), value=medians.get(c, 0.0))

    submitted = st.form_submit_button("Predict")

if not submitted:
    st.stop()

# build input row
input_row = {
    "Tea_intake_freq": tea_option,
    "Altered_mental_status": ams_option,
}
input_row.update(inputs_num)
input_df = pd.DataFrame([input_row])

# =========================
# Prediction output (minimal)
# =========================
proba1 = float(model.predict_proba(input_df)[:, 1][0])

st.markdown("---")
st.markdown(
    f"<div style='font-size:26px; font-style:italic;'>"
    f"Based on feature values, predicted possibility of <b>{POSITIVE_EVENT_NAME}</b> is "
    f"<b>{proba1*100:.2f}%</b>"
    f"</div>",
    unsafe_allow_html=True
)

# =========================
# SHAP force plot (aggregated to original 8 vars)
# =========================
pre = model.named_steps["preprocessor"]
clf = model.named_steps["classifier"]

Xtr_t = pre.transform(X_tr)
xin_t = pre.transform(input_df)
enc_names = get_ct_feature_names(pre)

# background sample for interventional
rng = np.random.RandomState(42)
bg_n = min(200, Xtr_t.shape[0])
bg_idx = rng.choice(Xtr_t.shape[0], size=bg_n, replace=False)
X_bg = Xtr_t[bg_idx]

# TreeExplainer: probability if available, else raw (silent fallback)
try:
    explainer = shap.TreeExplainer(
        clf,
        data=X_bg,
        feature_perturbation="interventional",
        model_output="probability"
    )
except Exception:
    explainer = shap.TreeExplainer(
        clf,
        data=X_bg,
        feature_perturbation="interventional"
    )

shap_vals = explainer.shap_values(xin_t)
ev = explainer.expected_value

# binary handling
if isinstance(shap_vals, list):
    sv1 = shap_vals[1][0]
    base1 = float(ev[1]) if isinstance(ev, (list, tuple, np.ndarray)) else float(ev)
else:
    if shap_vals.ndim == 3:
        sv1 = shap_vals[0, :, 1]
        base1 = float(ev[1]) if isinstance(ev, (list, tuple, np.ndarray)) else float(ev)
    else:
        sv1 = shap_vals[0]
        base1 = float(ev)

# aggregate back to original 8 vars
sv1_agg, agg_names = aggregate_shap_to_original(
    shap_encoded=np.array(sv1, dtype=float),
    enc_names=enc_names,
    original_cols=FEATURES,
    cat_cols=cat_cols,
    num_cols=num_cols
)

# values shown in plot
feat_vals = [
    tea_option,
    ams_option,
    input_row["Hematoma_volume"],
    input_row["Lymphocyte_pct"],
    input_row["Monocyte_pct"],
    input_row["Glucose"],
    input_row["ALP"],
    input_row["CK"],
]

# plot
height = int(130 + 16 * len(agg_names))
render_force_plot(
    base1,
    sv1_agg,
    feat_vals,
    [DISPLAY_NAME.get(n, n) for n in agg_names],
    height=height
)
