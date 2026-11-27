import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------
# Page Configuration & Modern Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Modern Automated EDA Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for sleek KPI cards and spacing
st.markdown("""
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 1rem;
        border-radius: 0.75rem;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Helper Functions & Automated Advisor
# ---------------------------------------------------------
@st.cache_data
def load_data(uploaded_file):
    df = pd.read_csv(uploaded_file)
    # Attempt automatic datetime parsing for object columns
    for col in df.select_dtypes(include=["object"]).columns:
        try:
            if df[col].dropna().str.match(r"^\d{4}-\d{2}-\d{2}").all():
                df[col] = pd.to_datetime(df[col])
        except Exception:
            pass
    return df

def generate_eda_advice(df: pd.DataFrame):
    """Generates automated data cleaning and modeling recommendations."""
    advice = []
    n_rows, n_cols = df.shape

    # 1. Missing values check
    missing_pct = (df.isnull().sum() / n_rows) * 100
    high_missing = missing_pct[missing_pct > 20]
    mod_missing = missing_pct[(missing_pct > 0) & (missing_pct <= 20)]

    if not high_missing.empty:
        cols = ", ".join([f"`{c}` ({v:.1f}%)" for c, v in high_missing.items()])
        advice.append(("error", f"**High Missing Data (>20%):** Consider dropping or carefully imputing: {cols}."))
    if not mod_missing.empty:
        cols = ", ".join([f"`{c}` ({v:.1f}%)" for c, v in mod_missing.items()])
        advice.append(("warning", f"**Moderate Missing Data:** Impute numeric fields with median and categoricals with mode for: {cols}."))

    # 2. Duplicate rows check
    dups = df.duplicated().sum()
    if dups > 0:
        advice.append(("warning", f"**Duplicate Records:** Found **{dups:,}** exact duplicate rows ({dups/n_rows:.1%}). Consider running `df.drop_duplicates()`."))

    # 3. Skewness check on numeric columns
    num_cols = df.select_dtypes(include=[np.number]).columns
    skewed_cols = []
    for col in num_cols:
        if df[col].nunique() > 10:
            skew_val = df[col].skew()
            if abs(skew_val) > 1.5:
                skewed_cols.append(f"`{col}` (skew: {skew_val:.2f})")
    if skewed_cols:
        advice.append(("info", f"**Heavy Skewness Detected:** Apply log or Box-Cox transformations before linear modeling on: {', '.join(skewed_cols)}."))

    # 4. High cardinality categorical check
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    high_card = [f"`{c}` ({df[c].nunique()} unique)" for c in cat_cols if df[c].nunique() > 50]
    if high_card:
        advice.append(("info", f"**High Cardinality Categoricals:** Avoid standard one-hot encoding on {', '.join(high_card)}; use target or frequency encoding instead."))

    # 5. Constant / single-value columns
    const_cols = [f"`{c}`" for c in df.columns if df[c].nunique() <= 1]
    if const_cols:
        advice.append(("warning", f"**Zero-Variance Columns:** {', '.join(const_cols)} contain only 1 unique value and provide no predictive signal."))

    if not advice:
        advice.append(("success", "**Clean Dataset:** No critical missing values, duplicates, or zero-variance columns detected!"))

    return advice

# ---------------------------------------------------------
# Sidebar: Upload & Controls
# ---------------------------------------------------------
with st.sidebar:
    st.title("📊 EDA Studio")
    st.caption("Upload any CSV to get instant automated insights & interactive visuals.")
    
    uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])
    
    st.divider()
    chart_theme = st.selectbox(
        "Chart Color Palette",
        options=["plotly", "viridis", "plasma", "set2", "pastel"],
        index=0
    )

# ---------------------------------------------------------
# Main Dashboard
# ---------------------------------------------------------
if uploaded_file is None:
    st.title("Modern Exploratory Data Analysis")
    st.info("👈 Upload a CSV file in the sidebar to begin generating interactive visualizations and automated data advice.")
    
    # Quick sample dataset generator so you can test immediately
    if st.button("Load Sample Demo Dataset"):
        rng = np.random.default_rng(42)
        demo_df = pd.DataFrame({
            "Segment": rng.choice(["Enterprise", "SMB", "Consumer", "Startup"], 300),
            "Region": rng.choice(["North", "South", "East", "West"], 300),
            "Revenue": np.round(rng.lognormal(mean=8.5, sigma=0.8, size=300), 2),
            "Marketing_Spend": np.round(rng.normal(1200, 350, 300), 2),
            "Customer_Age": rng.integers(21, 68, 300),
            "Churn_Risk_Score": np.round(rng.uniform(0, 1, 300), 3),
        })
        demo_df.loc[rng.choice(300, 18, replace=False), "Marketing_Spend"] = np.nan
        st.session_state["demo_df"] = demo_df
        st.rerun()

    if "demo_df" in st.session_state:
        df = st.session_state["demo_df"]
    else:
        st.stop()
else:
    df = load_data(uploaded_file)

# Separate column types
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

# Top KPI Cards using modern responsive layout
st.title(f"Dataset Overview: `{uploaded_file.name if uploaded_file else 'Sample_Data.csv'}`")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Rows", f"{df.shape[0]:,}")
c2.metric("Total Columns", f"{df.shape[1]:,}")
c3.metric("Numeric Features", len(numeric_cols))
c4.metric("Categorical Features", len(categorical_cols))
missing_total = df.isnull().sum().sum()
c5.metric("Missing Cells", f"{missing_total:,}", delta=f"{(missing_total / df.size):.1%}", delta_color="inverse")

st.divider()

# Navigation Tabs
tab_overview, tab_dist, tab_corr, tab_builder = st.tabs([
    "🧠 Automated Advisor & Data",
    "📈 Distributions & Outliers",
    "🔥