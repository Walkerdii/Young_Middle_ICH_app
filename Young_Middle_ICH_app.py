# Young_Middle_TBI_app.py
# -*- coding: utf-8 -*-

import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import shap

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report


# =========================
# Page Setup
# =========================
st.set_page_config(
    page_title="Young & Middle-aged Brain Injury Predictor",
    layout="wide",
    page_icon="🧠"
)

st.title("🧠 Young & Middle-aged Brain Injury Outcome Predictor")
st.caption("RandomForest-based model | Explainable AI (SHAP) | Streamlit Deployment")


# =========================
# Utils
# =========================
DEFAULT_DATA_FILE = "Merged_Data.xlsx"

PREFERRED_TARGETS = ["Discharge_outcome", "Outcome", "target", "label", "y"]

def make_ohe_dense():
    """
    sklearn >=1.2: OneHotEncoder(sparse_output=False)
    sklearn < 1.2: OneHotEncoder(sparse=False)
    """
    try:
        return OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(drop="first", handle_unknown="ignore", sparse=False)

def is_numeric_series(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s)

def safe_read_excel(uploaded_or_path):
    try:
        if hasattr(uploaded_or_path, "read"):
            return pd.read_excel(uploaded_or_path)
        return pd.read_excel(uploaded_or_path)
    except Exception as e:
        st.error(f"Failed to read Excel: {e}")
        st.stop()

def guess_target_col(df: pd.DataFrame) -> str | None:
    cols_lower = {c.lower(): c for c in df.columns}
    for t in PREFERRED_TARGETS:
        if t.lower() in cols_lower:
            return cols_lower[t.lower()]
    # 兜底：如果只有一个二分类列也可提示
    for c in df.columns:
        if df[c].dropna().nunique() == 2 and df[c].dropna().isin([0, 1]).all():
            return c
    return None

def coerce_binary_target(y: pd.Series) -> pd.Series:
    # 允许 0/1 或 True/False 或 "0"/"1"
    if y.dtype == bool:
        return y.astype(int)

    # 尝试转数值
    y2 = pd.to_numeric(y, errors="coerce")
    # 如果转后是0/1
    if y2.dropna().isin([0, 1]).all():
        return y2.astype(int)

    # 如果是两类字符串：映射为0/1
    uniq = list(pd.Series(y).dropna().unique())
    if len(uniq) == 2:
        mapping = {uniq[0]: 0, uniq[1]: 1}
        return pd.Series(y).map(mapping).astype(int)

    raise ValueError("Target column must be binary (0/1 or two categories).")

def build_preprocessor(X: pd.DataFrame):
    cat_cols = [c for c in X.columns if not is_numeric_series(X[c])]
    num_cols = [c for c in X.columns if is_numeric_series(X[c])]

    pre = ColumnTransformer(
        transformers=[
            ("cat", make_ohe_dense(), cat_cols),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop"
    )
    return pre, cat_cols, num_cols

def get_feature_names_from_ct(ct: ColumnTransformer):
    try:
        return np.array(ct.get_feature_names_out(), dtype=object)
    except Exception:
        # fallback
        names = []
        for name, trans, cols in ct.transformers_:
            if name == "remainder" and trans == "drop":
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

def pretty_confusion(cm):
    return pd.DataFrame(
        cm,
        index=["True 0", "True 1"],
        columns=["Pred 0", "Pred 1"]
    )

def shap_waterfall_compat(explanation, max_display=10):
    """
    兼容不同 shap 版本：优先 shap.plots.waterfall；否则 shap.waterfall_plot
    """
    fig = plt.figure(figsize=(10, 7))
    try:
        shap.plots.waterfall(explanation, max_display=max_display, show=False)
    except Exception:
        shap.waterfall_plot(explanation, max_display=max_display, show=False)
    plt.tight_layout()
    return fig

def shap_bar_compat(explanation):
    fig = plt.figure(figsize=(10, 4))
    try:
        shap.plots.bar(explanation, show=False)
    except Exception:
        # 旧版：bar plot没有 plots 接口时，退化为 summary_plot bar
        shap.summary_plot(explanation.values.reshape(1, -1), features=explanation.data.reshape(1, -1),
                          feature_names=explanation.feature_names, plot_type="bar", show=False)
    plt.tight_layout()
    return fig


# =========================
# Sidebar: Data & Settings
# =========================
with st.sidebar:
    st.header("📁 Data Source")
    uploaded = st.file_uploader("Upload Excel (optional)", type=["xlsx"])
    st.caption(f"Default file in repo root: `{DEFAULT_DATA_FILE}`")

    st.divider()
    st.header("⚙️ Model Settings")
    auto_tune = st.checkbox("Quick hyper-parameter search (RandomizedSearchCV)", value=False)
    n_iter = st.slider("Search iterations", 10, 60, 30, disabled=not auto_tune)
    test_size = st.slider("Validation split ratio", 0.1, 0.4, 0.2, 0.05)
    seed = st.number_input("Random seed", min_value=0, value=42, step=1)

    st.divider()
    st.header("🎯 Decision Threshold")
    threshold = st.slider("Classify as 1 if P(1) ≥ threshold", 0.05, 0.95, 0.50, 0.01)


# =========================
# Load Data
# =========================
@st.cache_data(show_spinner=False)
def load_df(uploaded_file, default_path):
    if uploaded_file is not None:
        df0 = safe_read_excel(uploaded_file)
        source = "Uploaded file"
    else:
        if not os.path.exists(default_path):
            st.error(f"Cannot find `{default_path}` in repo. Please upload `Merged_Data.xlsx` in sidebar.")
            st.stop()
        df0 = safe_read_excel(default_path)
        source = f"Repo file: {default_path}"
    return df0, source

df, data_source = load_df(uploaded, DEFAULT_DATA_FILE)

st.success(f"✅ Data loaded ({data_source})")
st.write("Preview:")
st.dataframe(df.head(10), use_container_width=True)

if df.shape[0] < 30:
    st.warning("Dataset looks small. Model performance may be unstable.")

# Target selection
guess = guess_target_col(df)
target_col = st.selectbox(
    "Select target column (binary)",
    options=list(df.columns),
    index=(list(df.columns).index(guess) if guess in df.columns else 0)
)

try:
    y_all = coerce_binary_target(df[target_col])
except Exception as e:
    st.error(f"Target column error: {e}")
    st.stop()

X_all = df.drop(columns=[target_col]).copy()

# Basic cleaning: keep only non-empty columns
drop_cols = [c for c in X_all.columns if X_all[c].isna().all()]
if drop_cols:
    st.info(f"Dropped all-NA columns: {drop_cols}")
    X_all = X_all.drop(columns=drop_cols)

# Optional: remove obvious ID columns (heuristic)
id_like = [c for c in X_all.columns if re.search(r"(id|住院号|patient|case)", c, re.IGNORECASE)]
with st.expander("🧹 Optional: Drop ID-like columns"):
    st.write("Auto-detected possible ID columns:", id_like if id_like else "None")
    drop_id_cols = st.multiselect("Select columns to drop", options=list(X_all.columns), default=[])
    if drop_id_cols:
        X_all = X_all.drop(columns=drop_id_cols)


# =========================
# Train model (cached)
# =========================
@st.cache_resource(show_spinner=False)
def train_model(X, y, auto_tune_flag, n_iter_search, test_size_ratio, random_seed):
    pre, cat_cols, num_cols = build_preprocessor(X)

    rf = RandomForestClassifier(
        random_state=random_seed,
        n_jobs=-1,
        class_weight="balanced"  # 二分类常用，样本不均衡更稳
    )

    pipe = Pipeline([
        ("preprocessor", pre),
        ("classifier", rf)
    ])

    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=test_size_ratio, random_state=random_seed, stratify=y
    )

    best_pipe = pipe
    best_params = {}

    if auto_tune_flag:
        param_dist = {
            "classifier__n_estimators": [100, 200, 300, 400, 500],
            "classifier__max_depth": [None, 10, 20, 30],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__max_features": ["sqrt", "log2", None],
            "classifier__bootstrap": [True, False],
        }
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_seed)
        rs = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=n_iter_search,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            random_state=random_seed,
            verbose=0
        )
        rs.fit(X_tr, y_tr)
        best_pipe = rs.best_estimator_
        best_params = rs.best_params_
    else:
        best_pipe.fit(X_tr, y_tr)

    # Validation metrics
    proba_va = best_pipe.predict_proba(X_va)[:, 1]
    auc_va = roc_auc_score(y_va, proba_va)

    return best_pipe, best_params, (X_tr, X_va, y_tr, y_va), (cat_cols, num_cols), auc_va


with st.spinner("Training model..."):
    model, best_params, splits, col_groups, auc_val = train_model(
        X_all, y_all,
        auto_tune, int(n_iter),
        float(test_size),
        int(seed)
    )

X_tr, X_va, y_tr, y_va = splits
cat_cols, num_cols = col_groups

st.subheader("📌 Model Summary")
c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Validation AUC", f"{auc_val:.4f}")
with c2:
    st.metric("Train size", f"{X_tr.shape[0]}")
with c3:
    st.metric("Val size", f"{X_va.shape[0]}")

if best_params:
    with st.expander("Best hyper-parameters"):
        st.json(best_params)


# =========================
# Predictor UI
# =========================
st.divider()
st.header("🧪 Individual Prediction")

with st.sidebar:
    st.subheader("🧾 Patient Inputs")

# Build input widgets dynamically
user_input = {}
with st.sidebar:
    for col in X_all.columns:
        s = X_all[col]
        if col in cat_cols:
            # categories from whole dataset
            cats = list(pd.Series(s).dropna().astype(str).unique())
            cats = sorted(cats) if len(cats) <= 50 else cats[:50]
            default = cats[0] if cats else ""
            user_input[col] = st.selectbox(f"{col}", options=cats, index=0)
        else:
            # numeric: use robust range (p1 ~ p99) for better UX
            s_num = pd.to_numeric(s, errors="coerce")
            p1 = float(np.nanpercentile(s_num, 1)) if np.isfinite(np.nanpercentile(s_num, 1)) else 0.0
            p99 = float(np.nanpercentile(s_num, 99)) if np.isfinite(np.nanpercentile(s_num, 99)) else 1.0
            median = float(np.nanmedian(s_num)) if np.isfinite(np.nanmedian(s_num)) else 0.0

            # if range is tiny, use number_input
            if abs(p99 - p1) < 1e-6:
                user_input[col] = st.number_input(col, value=median)
            else:
                # slider for nicer interaction
                user_input[col] = st.slider(col, min_value=p1, max_value=p99, value=median)

input_df = pd.DataFrame([user_input])

# Ensure categorical columns as string for OHE consistency
for c in cat_cols:
    input_df[c] = input_df[c].astype(str)

pred_proba = float(model.predict_proba(input_df)[:, 1][0])
pred_label = int(pred_proba >= threshold)

# Results
r1, r2, r3 = st.columns([1, 1, 2])
with r1:
    st.metric("Predicted P(Outcome=1)", f"{pred_proba:.3f}")
with r2:
    st.metric("Predicted Class", f"{pred_label}")
with r3:
    st.progress(min(max(pred_proba, 0.0), 1.0))
    st.caption(f"Decision threshold = {threshold:.2f}")

# Optional: show validation confusion under current threshold
with st.expander("📊 Validation performance under current threshold"):
    proba_va = model.predict_proba(X_va)[:, 1]
    pred_va = (proba_va >= threshold).astype(int)
    cm = confusion_matrix(y_va, pred_va)
    st.dataframe(pretty_confusion(cm), use_container_width=True)
    st.text(classification_report(y_va, pred_va, digits=3))


# =========================
# SHAP Explanation
# =========================
st.divider()
st.header("🧠 Explainable AI (SHAP)")

# Prepare transformed matrices for SHAP
pre = model.named_steps["preprocessor"]
clf = model.named_steps["classifier"]

X_tr_trans = pre.transform(X_tr)
X_va_trans = pre.transform(X_va)
x_one_trans = pre.transform(input_df)

encoded_names = get_feature_names_from_ct(pre)

# Choose background for interventional
rng = np.random.RandomState(int(seed))
bg_n = min(200, X_tr_trans.shape[0])
bg_idx = rng.choice(X_tr_trans.shape[0], size=bg_n, replace=False)
X_bg = X_tr_trans[bg_idx]

use_prob = True
try:
    explainer = shap.TreeExplainer(
        clf,
        data=X_bg,
        feature_perturbation="interventional",
        model_output="probability"
    )
except Exception:
    use_prob = False
    explainer = shap.TreeExplainer(
        clf,
        data=X_bg,
        feature_perturbation="interventional"
    )

# SHAP values for single sample + expected value
shap_values = explainer.shap_values(x_one_trans)
ev = explainer.expected_value

# Binary: list[2] or (n,p,2)
if isinstance(shap_values, list):
    sv1 = shap_values[1][0]   # class=1
    sv0 = shap_values[0][0]
    base1 = float(ev[1]) if isinstance(ev, (list, tuple, np.ndarray)) else float(ev)
    base0 = float(ev[0]) if isinstance(ev, (list, tuple, np.ndarray)) else float(ev)
else:
    if shap_values.ndim == 3:
        sv0 = shap_values[0, :, 0]
        sv1 = shap_values[0, :, 1]
    else:
        sv1 = shap_values[0]
        sv0 = -sv1
    base1 = float(ev) if not isinstance(ev, (list, tuple, np.ndarray)) else float(ev[1])
    base0 = float(ev) if not isinstance(ev, (list, tuple, np.ndarray)) else float(ev[0])

# Build Explanation for class 1
exp1 = shap.Explanation(
    values=np.array(sv1, dtype=float),
    base_values=float(base1),
    data=np.array(x_one_trans[0].toarray()[0] if hasattr(x_one_trans[0], "toarray") else np.array(x_one_trans[0]).ravel()),
    feature_names=[str(x) for x in encoded_names]
)

# Waterfall
wcol1, wcol2 = st.columns([1, 1])
with wcol1:
    st.subheader("Waterfall (class=1)")
    fig_w = shap_waterfall_compat(exp1, max_display=12)
    st.pyplot(fig_w, clear_figure=True)
    st.caption(f"SHAP unit: {'probability' if use_prob else 'raw'}")

# Bar
with wcol2:
    st.subheader("Local feature impact (bar)")
    fig_b = shap_bar_compat(exp1)
    st.pyplot(fig_b, clear_figure=True)

# Global importance (mean |SHAP| on validation sample)
st.subheader("Global importance (mean |SHAP| on validation sample)")

# sample val rows for speed
sample_n = min(500, X_va_trans.shape[0])
sample_idx = rng.choice(X_va_trans.shape[0], size=sample_n, replace=False)
X_va_s = X_va_trans[sample_idx]

sv_va = explainer.shap_values(X_va_s)
if isinstance(sv_va, list):
    sv_va_1 = sv_va[1]  # class=1
else:
    sv_va_1 = sv_va[:, :, 1] if sv_va.ndim == 3 else sv_va

mean_abs = np.abs(sv_va_1).mean(axis=0)
top_k = min(20, len(mean_abs))
top_idx = np.argsort(mean_abs)[-top_k:]

fig_g = plt.figure(figsize=(10, 6))
plt.barh(np.array(encoded_names)[top_idx], mean_abs[top_idx])
plt.xlabel("Mean |SHAP|")
plt.title(f"Top {top_k} features")
plt.tight_layout()
st.pyplot(fig_g, clear_figure=True)


# =========================
# Data Explorer
# =========================
st.divider()
st.header("🔍 Data Explorer")

tab1, tab2, tab3 = st.tabs(["Missing & Types", "Distributions", "Raw Table"])

with tab1:
    info_df = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "missing_rate": [float(df[c].isna().mean()) for c in df.columns],
        "n_unique": [int(df[c].nunique(dropna=True)) for c in df.columns]
    })
    st.dataframe(info_df.sort_values("missing_rate", ascending=False), use_container_width=True)

with tab2:
    st.write("Choose a column to visualize:")
    col = st.selectbox("Column", options=list(X_all.columns))
    s = X_all[col]
    if is_numeric_series(s):
        s_num = pd.to_numeric(s, errors="coerce")
        fig = plt.figure(figsize=(8, 4))
        plt.hist(s_num.dropna(), bins=30)
        plt.title(f"Histogram: {col}")
        plt.tight_layout()
        st.pyplot(fig, clear_figure=True)
    else:
        vc = s.astype(str).value_counts().head(30).reset_index()
        vc.columns = [col, "count"]
        st.bar_chart(vc, x=col, y="count")

with tab3:
    st.dataframe(df, use_container_width=True)
