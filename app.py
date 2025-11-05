import os
import io
import json
import zipfile
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    classification_report,
    silhouette_score,
)
from sklearn.cluster import KMeans

# Optional deps
try:
    import shap
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False

try:
    from imblearn.over_sampling import SMOTE
    _HAS_SMOTE = True
except Exception:
    _HAS_SMOTE = False

try:
    import plotly.express as px
    _HAS_PLOTLY = True
except Exception:
    _HAS_PLOTLY = False

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(
    page_title="Underserved Communities – Interactive Dashboard",
    layout="wide",
    page_icon="🩺",
)

# ----------------------------
# Helper Functions
# ----------------------------

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

FEATURE_COLS = [
    "population",
    "median_income",
    "uninsured_rate",
    "education_below_highschool",
    "transportation_no_vehicle",
    "primary_care_physicians",
    "hospitals",
    "community_health_centers",
    "mental_health_providers",
    "diabetes_prevalence",
    "obesity_prevalence",
    "heart_disease_prevalence",
    "smoking_rate",
]


def make_synthetic_datasets(n_counties: int = 200) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    county_fips = [f"{i:05d}" for i in range(1001, 1001 + n_counties)]
    acs = pd.DataFrame({
        "county_fips": county_fips,
        "population": np.random.randint(10_000, 500_000, n_counties),
        "median_income": np.random.randint(30_000, 90_000, n_counties),
        "uninsured_rate": np.round(np.random.uniform(0.05, 0.25, n_counties), 3),
        "education_below_highschool": np.round(np.random.uniform(0.10, 0.40, n_counties), 3),
        "transportation_no_vehicle": np.round(np.random.uniform(0.02, 0.15, n_counties), 3),
    })
    hrsa = pd.DataFrame({
        "county_fips": county_fips,
        "primary_care_physicians": np.random.randint(5, 200, n_counties),
        "hospitals": np.random.randint(0, 10, n_counties),
        "community_health_centers": np.random.randint(0, 5, n_counties),
        "mental_health_providers": np.random.randint(1, 50, n_counties),
    })
    brfss = pd.DataFrame({
        "county_fips": county_fips,
        "diabetes_prevalence": np.round(np.random.uniform(0.05, 0.20, n_counties), 3),
        "obesity_prevalence": np.round(np.random.uniform(0.20, 0.45, n_counties), 3),
        "heart_disease_prevalence": np.round(np.random.uniform(0.03, 0.15, n_counties), 3),
        "smoking_rate": np.round(np.random.uniform(0.10, 0.30, n_counties), 3),
    })
    return acs, hrsa, brfss


def merge_datasets(acs: pd.DataFrame, hrsa: pd.DataFrame, brfss: pd.DataFrame) -> pd.DataFrame:
    df = acs.merge(hrsa, on="county_fips").merge(brfss, on="county_fips")
    return df


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    # Fill numeric columns with column medians
    return df.fillna(df.median(numeric_only=True))


def normalize_columns(df: pd.DataFrame, columns: List[str]) -> Tuple[pd.DataFrame, StandardScaler]:
    scaler = StandardScaler()
    df[columns] = scaler.fit_transform(df[columns])
    return df, scaler


def ensure_latlon(df: pd.DataFrame) -> pd.DataFrame:
    if "latitude" not in df.columns:
        df["latitude"] = np.random.uniform(25, 49, df.shape[0])
    if "longitude" not in df.columns:
        df["longitude"] = np.random.uniform(-124, -67, df.shape[0])
    return df


def synthesize_label(df: pd.DataFrame) -> pd.Series:
    """Create a transparent synthetic label for demo purposes."""
    return (
        (df["uninsured_rate"] > 0.15)
        & (df["primary_care_physicians"] < 50)
        & (df["diabetes_prevalence"] > 0.12)
    ).astype(int)


def metrics_block(y_true, y_prob, threshold: float = 0.5):
    y_pred = (y_prob >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan

    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{acc:.3f}")
    c2.metric("Precision (Underserved=1)", f"{prec:.3f}")
    c3.metric("Recall (Underserved=1)", f"{rec:.3f}")

    st.write("### Confusion Matrix")
    st.dataframe(pd.DataFrame(cm, index=["True 0","True 1"], columns=["Pred 0","Pred 1"]))

    st.write("### ROC Curve & AUC")
    if _HAS_PLOTLY:
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name='ROC'))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Random', line=dict(dash='dash')))
        fig.update_layout(xaxis_title='False Positive Rate', yaxis_title='True Positive Rate', title=f"AUC = {auc_val:.3f}")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.line_chart(pd.DataFrame({"TPR": tpr}, index=fpr))
        st.caption(f"AUC = {auc_val:.3f}")

    with st.expander("Full classification report"):
        report = classification_report(y_true, y_pred, zero_division=0, output_dict=False)
        st.text(report)


def fairness_block(X_test: pd.DataFrame, y_test: pd.Series, y_pred: np.ndarray, sensitive_split_col: str = "median_income"):
    """Compute simple DP difference and equal opportunity by median split of a column."""
    if sensitive_split_col not in X_test.columns:
        st.info(f"Sensitive attribute base column '{sensitive_split_col}' not in features; skipping fairness check.")
        return
    med = X_test[sensitive_split_col].median()
    group_A = X_test[sensitive_split_col] <= med  # disadvantaged
    group_B = X_test[sensitive_split_col] > med   # advantaged

    y_true_A, y_pred_A = y_test[group_A], y_pred[group_A]
    y_true_B, y_pred_B = y_test[group_B], y_pred[group_B]

    sel_A = np.mean(y_pred_A == 1) if len(y_pred_A) else np.nan
    sel_B = np.mean(y_pred_B == 1) if len(y_pred_B) else np.nan
    dp_diff = sel_A - sel_B if not (np.isnan(sel_A) or np.isnan(sel_B)) else np.nan

    # Equal Opportunity (recall on the positive class)
    def safe_recall(y_t, y_h):
        pos = (y_t == 1).sum()
        if pos == 0:
            return np.nan
        return ((y_h == 1) & (y_t == 1)).sum() / pos

    rec_A = safe_recall(y_true_A, y_pred_A)
    rec_B = safe_recall(y_true_B, y_pred_B)

    m = pd.DataFrame({
        "Group": ["Lower income (A)", "Higher income (B)", "Difference (A-B)"],
        "Selection rate (pred=1)": [sel_A, sel_B, dp_diff],
        "Equal Opportunity (recall)": [rec_A, rec_B, (rec_A - rec_B) if not (np.isnan(rec_A) or np.isnan(rec_B)) else np.nan],
    })
    st.write("### Fairness / Equity Check (by income median split)")
    st.dataframe(m)
    st.caption("Selection rate approximates Demographic Parity. Equal Opportunity evaluates recall parity for the positive class.")


def clustering_block(df_features: pd.DataFrame, base_df: pd.DataFrame):
    st.write("## Clustering (K-Means)")
    k = st.slider("Number of clusters (k)", min_value=2, max_value=8, value=3, step=1)
    algo = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
    clusters = algo.fit_predict(df_features)
    base_df = base_df.copy()
    base_df["cluster"] = clusters

    sil = silhouette_score(df_features, clusters)
    st.metric("Silhouette Score", f"{sil:.3f}")

    # 2D preview via PCA
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    pts = pca.fit_transform(df_features)
    tmp = pd.DataFrame({"pc1": pts[:,0], "pc2": pts[:,1], "cluster": clusters})

    if _HAS_PLOTLY:
        fig = px.scatter(tmp, x="pc1", y="pc2", color="cluster", title="PCA projection of clusters")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.scatter_chart(tmp, x="pc1", y="pc2")

    # Map preview
    base_df = ensure_latlon(base_df)
    if _HAS_PLOTLY:
        fig2 = px.scatter_geo(base_df, lat="latitude", lon="longitude", color="cluster", scope="usa",
                              hover_name="county_fips", title="Cluster map (synthetic coordinates)")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.map(base_df.rename(columns={"latitude": "lat", "longitude": "lon"}))

    with st.expander("Download clustered data"):
        csv = base_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", csv, file_name="clustered_communities.csv", mime="text/csv")


# ----------------------------
# Sidebar – Data Ingestion & Options
# ----------------------------

with st.sidebar:
    st.header("Data & Options")
    src = st.radio("Choose data source", ["Use sample (synthetic)", "Upload CSVs"], index=0)

    if src == "Upload CSVs":
        st.caption("Upload ACS, HRSA, and BRFSS county-level CSVs with a shared 'county_fips' column.")
        up_acs = st.file_uploader("ACS (socioeconomics)", type=["csv"])
        up_hrsa = st.file_uploader("HRSA (access)", type=["csv"])
        up_brfss = st.file_uploader("BRFSS (outcomes)", type=["csv"])
    else:
        up_acs = up_hrsa = up_brfss = None

    st.divider()
    st.subheader("Classification Options")
    use_balanced = st.checkbox("Use class_weight='balanced'", value=True)
    use_smote = st.checkbox("Apply SMOTE to training set (if available)", value=False, disabled=not _HAS_SMOTE)
    th = st.slider("Decision threshold (underserved probability)", min_value=0.05, max_value=0.95, value=0.5, step=0.05)

    st.divider()
    st.subheader("Feature Selection")
    selected_features = st.multiselect("Choose features for modeling & clustering", FEATURE_COLS, default=FEATURE_COLS)
    st.caption("Tip: You can reduce to a smaller subset to experiment with model behavior.")

# ----------------------------
# Load / Prepare Data
# ----------------------------

if src == "Upload CSVs" and all([up_acs, up_hrsa, up_brfss]):
    acs_df = pd.read_csv(up_acs)
    hrsa_df = pd.read_csv(up_hrsa)
    brfss_df = pd.read_csv(up_brfss)
else:
    acs_df, hrsa_df, brfss_df = make_synthetic_datasets(n_counties=200)

raw_df = merge_datasets(acs_df, hrsa_df, brfss_df)
raw_df = clean_missing_values(raw_df)

# If user uploaded data without label, provide a toggle to generate one
has_label = "underserved" in raw_df.columns

st.write("# Underserved Communities – Interactive Dashboard")
st.caption("Upload your ACS/HRSA/BRFSS county-level CSVs (or use sample data), train a classifier, check ROC and fairness, explore clusters, and export results.")

with st.expander("Preview merged data", expanded=False):
    st.dataframe(raw_df.head(20))

if not has_label:
    st.info("No 'underserved' label found – generating a synthetic label for demonstration.")
    raw_df["underserved"] = synthesize_label(raw_df)

# Keep a copy for mapping / download later
work_df = raw_df.copy()

# ----------------------------
# Tabs: Classification | Clustering | Visualization & Export | About
# ----------------------------

TAB1, TAB2, TAB3, TAB4 = st.tabs([
    "🔮 Classification", "🧩 Clustering", "🗺️ Visualization & Export", "ℹ️ About"
])

# ----------------------------
# TAB 1 – Classification
# ----------------------------
with TAB1:
    st.subheader("Predict underserved communities (0/1)")

    # Split
    X = work_df[selected_features]
    y = work_df["underserved"].astype(int)

    # Train/test split (stratify if possible)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
        )
    except Exception:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_SEED
        )

    # Optional SMOTE
    if use_smote and _HAS_SMOTE:
        sm = SMOTE(random_state=RANDOM_SEED)
        try:
            X_train, y_train = sm.fit_resample(X_train, y_train)
            st.caption("Applied SMOTE to training set.")
        except Exception as e:
            st.warning(f"SMOTE failed: {e}")

    # Train RF
    rf_params_col1, rf_params_col2 = st.columns(2)
    with rf_params_col1:
        n_estimators = st.slider("n_estimators", 50, 500, 200, 25)
        max_depth = st.slider("max_depth (None = unlimited)", 1, 30, 10)
    with rf_params_col2:
        min_samples_split = st.slider("min_samples_split", 2, 20, 2)
        min_samples_leaf = st.slider("min_samples_leaf", 1, 20, 1)

    class_weight = "balanced" if use_balanced else None
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth if max_depth > 0 else None,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    # Probabilities & thresholding
    if hasattr(rf, "predict_proba"):
        y_prob = rf.predict_proba(X_test)[:, 1]
    else:
        # Fallback: decision function or zeros
        try:
            y_prob = rf.decision_function(X_test)
        except Exception:
            y_prob = rf.predict(X_test).astype(float)

    y_pred_thresh = (y_prob >= th).astype(int)

    # Metrics
    metrics_block(y_test, y_prob, threshold=th)

    # Feature Importances
    st.write("### Feature Importance (Random Forest)")
    importances = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    if _HAS_PLOTLY:
        fig_imp = px.bar(importances.iloc[:20][::-1], orientation='h', title='Top feature importances')
        st.plotly_chart(fig_imp, use_container_width=True)
    else:
        st.bar_chart(importances)

    # SHAP Explainability (optional)
    with st.expander("SHAP explainability (optional)"):
        if _HAS_SHAP:
            st.caption("Showing SHAP summary on a sample of up to 500 rows for speed.")
            explainer = shap.Explainer(rf, X_train, feature_names=X_train.columns)
            sample = X_test.sample(min(500, len(X_test)), random_state=RANDOM_SEED)
            shap_vals = explainer(sample)
            st.pyplot(shap.plots.beeswarm(shap_vals, show=False))
        else:
            st.info("SHAP not installed. To enable, install: pip install shap")

    # Fairness
    st.write("### Fairness / Equity Metrics")
    fairness_block(X_test, y_test, y_pred_thresh, sensitive_split_col="median_income")

# ----------------------------
# TAB 2 – Clustering
# ----------------------------
with TAB2:
    # Normalize for clustering stability
    X_cluster = work_df[selected_features].copy()
    X_cluster_norm, _ = normalize_columns(X_cluster, selected_features)
    clustering_block(X_cluster_norm, work_df)

# ----------------------------
# TAB 3 – Visualization & Export
# ----------------------------
with TAB3:
    st.subheader("Map & key visuals")

    work_df = ensure_latlon(work_df)

    if _HAS_PLOTLY:
        st.write("#### Underserved status map (synthetic coordinates)")
        fig_map = px.scatter_geo(
            work_df,
            lat="latitude",
            lon="longitude",
            color="underserved",
            scope="usa",
            hover_name="county_fips",
            title="Underserved communities (1) vs served (0)",
        )
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.map(work_df.rename(columns={"latitude": "lat", "longitude": "lon"}))

    st.write("#### Relationship preview: Median income vs Underserved")
    if _HAS_PLOTLY:
        fig_sc = px.scatter(work_df, x="median_income", y="underserved", trendline="ols")
        st.plotly_chart(fig_sc, use_container_width=True)
    else:
        st.scatter_chart(work_df, x="median_income", y="underserved")

    st.divider()
    st.subheader("Export results")
    out = work_df.copy()
    csv_bytes = out.to_csv(index=False).encode("utf-8")
    st.download_button("Download merged & modeled data (CSV)", csv_bytes, file_name="underserved_output.csv", mime="text/csv")

# ----------------------------
# TAB 4 – About
# ----------------------------
with TAB4:
    st.markdown(
        """
        **Project:** Identifying Underserved Communities in Healthcare Using Data Science  
        **Author:** Karuna Kathet  
        **Notes:**
        - This dashboard supports end‑to‑end analysis: ingestion → modeling → fairness → clustering → visualization → export.
        - Uses synthetic data by default to avoid privacy risk. Replace with ACS/HRSA/BRFSS county‑level CSVs during deployment.
        - Fairness section demonstrates simple demographic parity & equal opportunity by an income median split. Swap in protected attributes when available.  
        - Optional packages: `shap` (explainability), `imblearn` (SMOTE), `plotly` (rich charts).  

        **Suggested requirements.txt** (minimal):
        ```
        streamlit
        scikit-learn
        pandas
        numpy
        plotly
        shap
        imbalanced-learn
        ```

        **Run locally:**
        ```bash
        pip install -r requirements.txt
        streamlit run app.py
        ```
        """
    )
