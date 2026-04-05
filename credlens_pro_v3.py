"""
CredLens Pro v3 – Credit Risk Intelligence Platform
✦ Light theme · Colourful · No ML page · No CSV uploader · Perfect aesthetics
"""

import os, warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
CAT_COLS = [
    "person_home_ownership", "loan_intent",
    "loan_grade", "cb_person_default_on_file",
]
LABEL_MAPS = {
    "person_home_ownership":     ["MORTGAGE", "OTHER", "OWN", "RENT"],
    "loan_intent":               ["DEBTCONSOLIDATION", "EDUCATION",
                                   "HOMEIMPROVEMENT", "MEDICAL",
                                   "PERSONAL", "VENTURE"],
    "loan_grade":                ["A", "B", "C", "D", "E", "F", "G"],
    "cb_person_default_on_file": ["N", "Y"],
}
FEAT_COLS = [
    "person_age", "person_income", "person_emp_length",
    "loan_amnt", "loan_int_rate", "loan_percent_income",
    "cb_person_cred_hist_length",
    "person_home_ownership_enc", "loan_intent_enc",
    "loan_grade_enc", "cb_person_default_on_file_enc",
]
NUMERIC_FEATS = [
    "person_age", "person_income", "person_emp_length",
    "loan_amnt", "loan_int_rate", "loan_percent_income",
    "cb_person_cred_hist_length",
]
LOG_FILE = "prediction_log.csv"
LOG_COLS = [
    "timestamp", "institution", "person_age", "person_income",
    "person_home_ownership", "person_emp_length", "loan_intent",
    "loan_grade", "loan_amnt", "loan_int_rate", "loan_percent_income",
    "cb_person_default_on_file", "cb_person_cred_hist_length",
    "rf_probability_pct", "lr_probability_pct", "predicted_default",
]

C_RED    = "#E53935"
C_GREEN  = "#2E7D32"
C_AMBER  = "#F57C00"
C_TEAL   = "#00796B"
C_INDIGO = "#3949AB"
C_PURPLE = "#8E24AA"
C_CYAN   = "#0097A7"

GRADE_COLORS = {
    "A": "#2E7D32", "B": "#558B2F", "C": "#F9A825",
    "D": "#EF6C00", "E": "#C62828", "F": "#880E4F", "G": "#4A148C",
}
INTENT_COLORS = {
    "DEBTCONSOLIDATION": C_INDIGO, "EDUCATION": C_TEAL,
    "HOMEIMPROVEMENT": C_AMBER,    "MEDICAL": C_RED,
    "PERSONAL": C_PURPLE,          "VENTURE": C_CYAN,
}

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CredLens Pro · Credit Risk",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600;9..40,700;9..40,800;9..40,900&display=swap');

html, body, [class*="css"], .stApp {
    background: #F0F4F8 !important;
    color: #1A202C !important;
    font-family: 'DM Sans', 'Segoe UI', sans-serif !important;
}
.block-container { max-width:1500px !important; padding:1.8rem 2.6rem 3.5rem !important; }

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: linear-gradient(185deg, #1E293B 0%, #0F172A 100%) !important;
    border-right: 1px solid rgba(255,255,255,0.04) !important;
}
section[data-testid="stSidebar"] * { color: #CBD5E1 !important; }
section[data-testid="stSidebar"] .stRadio label {
    font-size:0.92rem !important; font-weight:600 !important; padding:0.3rem 0 !important;
}

/* HEADINGS */
h1 { font-size:2.2rem !important; font-weight:900 !important; color:#0F172A !important; letter-spacing:-0.04em !important; margin-bottom:0.15rem !important; }
h2 { font-size:1.4rem !important; font-weight:800 !important; color:#1E293B !important; }
h3 { font-size:1.05rem !important; font-weight:700 !important; color:#1E293B !important; }
p  { font-size:0.93rem !important; color:#475569 !important; line-height:1.65 !important; }

/* KPI CARDS */
.kpi-card {
    background:#FFFFFF; border-radius:18px; padding:1.15rem 1.25rem 1rem;
    border:1.5px solid #EDF2F7; border-top:4px solid;
    box-shadow:0 2px 16px rgba(15,23,42,0.06); transition:transform 0.16s,box-shadow 0.16s;
}
.kpi-card:hover { transform:translateY(-2px); box-shadow:0 6px 28px rgba(15,23,42,0.10); }
.kpi-icon  { font-size:1.5rem; margin-bottom:0.5rem; display:block; }
.kpi-label { font-size:0.67rem !important; font-weight:800 !important; letter-spacing:0.17em !important; text-transform:uppercase !important; color:#94A3B8 !important; margin-bottom:0.35rem; }
.kpi-value { font-size:2rem !important; font-weight:900 !important; line-height:1.05 !important; letter-spacing:-0.04em !important; white-space:nowrap !important; overflow:hidden !important; text-overflow:ellipsis !important; }
.kpi-sub   { font-size:0.78rem !important; color:#94A3B8 !important; margin-top:0.28rem; font-weight:500; }

/* SECTION LABEL */
.sec-lbl { font-size:0.70rem !important; font-weight:800 !important; letter-spacing:0.17em !important; text-transform:uppercase !important; color:#64748B !important; border-bottom:2px solid #E2E8F0; padding-bottom:0.48rem; margin-bottom:0.9rem; }

/* INSIGHT BOX */
.insight-box { border-radius:14px; padding:1rem 1.3rem; margin:0.8rem 0 1.2rem; border-left:5px solid; }
.insight-box ul { margin:0.25rem 0 0 1.05rem; padding:0; }
.insight-box li { font-size:0.93rem !important; color:#1E293B !important; margin:0.32rem 0; line-height:1.55; }
.insight-title  { font-size:0.88rem !important; font-weight:800 !important; margin-bottom:0.4rem; }

/* TABS */
[data-testid="stTabs"] button { font-size:0.89rem !important; font-weight:700 !important; color:#64748B !important; padding:0.52rem 1.05rem !important; }
[data-testid="stTabs"] button[aria-selected="true"] { color:#1E293B !important; border-bottom:3px solid #4F46E5 !important; background:rgba(79,70,229,0.06) !important; }

/* FORM */
label, [data-testid="stSelectbox"] label, [data-testid="stNumberInput"] label,
[data-testid="stTextInput"] label, [data-testid="stSlider"] label,
[data-testid="stRadio"] > label, [data-testid="stMultiSelect"] label {
    font-size:0.87rem !important; font-weight:700 !important; color:#334155 !important;
}
input, select, textarea { font-size:0.92rem !important; color:#1E293B !important; }

/* BUTTONS */
[data-testid="stFormSubmitButton"] button, .stButton button {
    font-size:0.93rem !important; font-weight:800 !important; border-radius:13px !important;
    padding:0.72rem 1.7rem !important;
    background:linear-gradient(135deg,#4F46E5 0%,#7C3AED 100%) !important;
    color:#FFFFFF !important; border:none !important;
    box-shadow:0 5px 18px rgba(79,70,229,0.32) !important;
}
[data-testid="stFormSubmitButton"] button:hover, .stButton button:hover {
    transform:translateY(-1px) !important; box-shadow:0 8px 26px rgba(79,70,229,0.4) !important;
}

/* DATAFRAME */
[data-testid="stDataFrame"] { font-size:0.88rem !important; }
[data-testid="stDataFrame"] th { font-size:0.84rem !important; font-weight:800 !important; color:#334155 !important; }
[data-testid="stDataFrame"] td { font-size:0.87rem !important; color:#475569 !important; }

/* MISC */
[data-testid="stCaptionContainer"], .stCaption { font-size:0.85rem !important; color:#94A3B8 !important; font-weight:500 !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] div { font-size:0.92rem !important; font-weight:500 !important; }
[data-testid="stExpander"] summary { font-size:0.94rem !important; font-weight:700 !important; color:#1E293B !important; }
[data-testid="stExpander"] { background:#FFFFFF !important; border-radius:14px !important; border:1.5px solid #E2E8F0 !important; }
hr { border-color:#E2E8F0 !important; margin:1rem 0 !important; }
[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
    background:linear-gradient(135deg,#4F46E5,#7C3AED) !important;
    color:#FFFFFF !important; font-size:0.80rem !important; border-radius:999px !important; font-weight:600 !important;
}
@media (max-width:1200px) {
    .block-container { padding:1.2rem 1.1rem 2.5rem !important; }
    h1 { font-size:1.85rem !important; }
    .kpi-value { font-size:1.65rem !important; }
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def kpi(label, value, sub="", color=C_INDIGO, icon=""):
    st.markdown(f"""
    <div class="kpi-card" style="border-top-color:{color};">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-label">{label}</div>
        <div class="kpi-value" style="color:{color};">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>""", unsafe_allow_html=True)


def sec(text):
    st.markdown(f'<p class="sec-lbl">{text}</p>', unsafe_allow_html=True)


def insight(title, bullets, tone="info"):
    pal = {
        "info":    ("#EFF6FF", "#3B82F6", "#1E3A5F", "ℹ️"),
        "good":    ("#F0FDF4", "#22C55E", "#14532D", "✅"),
        "warn":    ("#FFFBEB", "#F59E0B", "#78350F", "⚠️"),
        "neutral": ("#F8FAFC", "#94A3B8", "#334155", "📋"),
    }
    bg, bd, tx, icon = pal.get(tone, pal["info"])
    items = "".join(f"<li>{b}</li>" for b in bullets)
    st.markdown(f"""
    <div class="insight-box" style="background:{bg};border-left-color:{bd};">
        <div class="insight-title" style="color:{tx};">{icon}&nbsp;{title}</div>
        <ul style="color:#1E293B;">{items}</ul>
    </div>""", unsafe_allow_html=True)


def chart_layout(h=400):
    return dict(
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FAFBFD",
        font=dict(family="DM Sans, Segoe UI, Arial", size=13, color="#1E293B"),
        margin=dict(t=50, b=52, l=28, r=24),
        legend=dict(font=dict(size=12), bgcolor="rgba(0,0,0,0)"),
        height=h,
    )


AXIS = dict(
    gridcolor="#EEF2F7", linecolor="#CBD5E1",
    tickfont=dict(size=12, color="#475569"),
    title_font=dict(size=13, color="#1E293B"),
    showgrid=True,
)


def set_axes(fig, xt="", yt="", xr=None, yr=None):
    xu = dict(**AXIS, title=xt)
    yu = dict(**AXIS, title=yt)
    if xr: xu["range"] = xr
    if yr: yu["range"] = yr
    fig.update_xaxes(**xu)
    fig.update_yaxes(**yu)
    return fig


def encode_applicant(row):
    vec = [float(row[k]) for k in NUMERIC_FEATS]
    for cat in CAT_COLS:
        vec.append(float(LABEL_MAPS[cat].index(row[cat])))
    return np.array(vec).reshape(1, -1)


def load_log():
    if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > 0:
        return pd.read_csv(LOG_FILE)
    return pd.DataFrame(columns=LOG_COLS)


def append_log(record):
    df_log = load_log()
    df_log = pd.concat([df_log, pd.DataFrame([record])], ignore_index=True)
    df_log.to_csv(LOG_FILE, index=False)


def risk_level(rate):
    if rate >= 30: return "very elevated"
    if rate >= 20: return "elevated"
    if rate >= 10: return "moderate"
    return "low"


def chatbot_reply(q_raw, df, M, log_df):
    q = q_raw.strip().lower()
    if not q:
        return "Please type a question about the portfolio, loan grades, intents, or prediction records."
    total = len(df)
    defs  = int(df["loan_status"].sum())
    dr    = defs / total * 100 if total else 0
    avgl  = df["loan_amnt"].mean()
    avgr  = df["loan_int_rate"].mean()

    if any(k in q for k in ["overview","summary","dataset","portfolio","total"]):
        return (f"Portfolio: {total:,} borrowers, {defs:,} defaults ({dr:.2f}% default rate). "
                f"Avg loan: ${avgl:,.0f}, avg interest rate: {avgr:.2f}%.")
    if any(k in q for k in ["default rate","overall default"]):
        return f"Overall default rate: {dr:.2f}% ({defs:,} of {total:,} borrowers)."
    if "riskiest grade" in q or "highest default grade" in q or "which loan grade" in q:
        gs = df.groupby("loan_grade", observed=True)["loan_status"].mean().mul(100).sort_values(ascending=False)
        return f"Riskiest loan grade: {gs.index[0]} with {gs.iloc[0]:.2f}% default rate."
    if "grade" in q:
        for g in ["A","B","C","D","E","F","G"]:
            if f"grade {g.lower()}" in q or q.endswith(g.lower()) or f" {g.lower()} " in q:
                sub = df[df["loan_grade"]==g]
                if len(sub)==0: return f"No records for grade {g}."
                r = sub["loan_status"].mean()*100
                return (f"Grade {g}: {len(sub):,} loans, {r:.2f}% default rate, "
                        f"avg loan ${sub['loan_amnt'].mean():,.0f}. Risk: {risk_level(r)}.")
    if "intent" in q or "loan purpose" in q:
        ints = df.groupby("loan_intent", observed=True)["loan_status"].mean().mul(100).sort_values(ascending=False)
        return (f"Highest default intent: {ints.index[0]} ({ints.iloc[0]:.2f}%). "
                f"Lowest: {ints.index[-1]} ({ints.iloc[-1]:.2f}%).")
    if "home ownership" in q or "ownership" in q:
        hs = df.groupby("person_home_ownership", observed=True)["loan_status"].mean().mul(100).sort_values(ascending=False)
        return f"Highest default by ownership: {hs.index[0]} at {hs.iloc[0]:.2f}%."
    if any(k in q for k in ["feature","important","driver","top factor"]):
        imp = pd.DataFrame({"feature":FEAT_COLS,"importance":M["feat_imp"]}).sort_values("importance",ascending=False).head(5)
        parts = [f"{r.feature.replace('_enc','').replace('_',' ')} ({r.importance:.3f})" for r in imp.itertuples()]
        return "Top 5 RF risk drivers: " + ", ".join(parts) + "."
    if any(k in q for k in ["record","footprint","database","log","prediction"]):
        if log_df.empty: return "Footprint Database is empty. Run predictions in the Risk Predictor first."
        hi = int(log_df["predicted_default"].sum()) if "predicted_default" in log_df.columns else 0
        return f"Footprint Database: {len(log_df):,} records — {hi:,} high-risk, {len(log_df)-hi:,} low-risk."
    if "reduce" in q or "improve" in q or "lower risk" in q:
        return ("Key levers: lower loan-to-income ratio, build longer credit history, "
                "avoid prior default flags, apply for better loan grades when possible.")
    return ("I can help with: portfolio summary, default rates, loan grade & intent risk, "
            "home ownership patterns, feature importance, and prediction records. "
            "Try: 'What is the overall default rate?' or 'Which loan grade is riskiest?'")


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR  — no file uploader
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1.6rem 0 0.8rem;'>
        <div style='font-size:2.8rem;'>🏦</div>
        <div style='font-size:1.45rem;font-weight:900;color:#F1F5F9;letter-spacing:-0.02em;margin-top:0.4rem;'>CredLens Pro</div>
        <div style='font-size:0.72rem;color:#64748B;margin-top:0.3rem;font-weight:700;letter-spacing:0.13em;text-transform:uppercase;'>Credit Risk Intelligence</div>
    </div>""", unsafe_allow_html=True)
    st.divider()

    st.markdown(
        "<p style='font-size:0.68rem;font-weight:800;letter-spacing:0.16em;"
        "color:#475569;text-transform:uppercase;margin-bottom:0.5rem;'>"
        "Navigation</p>", unsafe_allow_html=True)

    NAV = [
        "📊  Overview",
        "🔍  Deep Analytics",
        "📈  Aggregations",
        "🔗  Correlation & Heatmap",
        "🎯  Loan Risk Predictor",
        "🗄️  Footprint Database",
        "💬  Risk Chatbot",
    ]
    nav = st.radio("", NAV, label_visibility="collapsed")
    st.divider()
    st.markdown("""
    <div style='text-align:center;font-size:0.80rem;color:#475569;padding:0.3rem 0;line-height:2.0;'>
        RF AUC &nbsp;·&nbsp; <strong style='color:#94A3B8;'>0.9823</strong><br>
        LR AUC &nbsp;·&nbsp; <strong style='color:#94A3B8;'>0.8458</strong><br>
        <span style='font-size:0.70rem;opacity:0.5;'>v3.0 · CredLens Pro</span>
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# DATA — auto-load from disk
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset …")
def load_raw():
    for p in ["credit_risk_modelling_dataset.csv","credit_risk_Modelling.csv",
              "data/credit_risk_modelling_dataset.csv","data/credit_risk_Modelling.csv"]:
        if os.path.exists(p):
            df = pd.read_csv(p)
            return df.loc[:, ~df.columns.astype(str).str.contains(r"^Unnamed", case=False)]
    return None


@st.cache_data(show_spinner="Cleaning & engineering features …")
def build_pipeline(raw):
    df = raw.copy()
    required = ["person_age","person_income","person_home_ownership","person_emp_length",
                "loan_intent","loan_grade","loan_amnt","loan_int_rate","loan_status",
                "loan_percent_income","cb_person_default_on_file","cb_person_cred_hist_length"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    df["person_emp_length"] = df["person_emp_length"].fillna(df["person_emp_length"].mean())
    df["loan_int_rate"]     = df["loan_int_rate"].fillna(df["loan_int_rate"].mean())
    df = df[(df["person_age"] >= 18) & (df["person_age"] <= 100)].copy()
    df["risk_segment"]     = df["loan_status"].map({1:"High Risk",0:"Low Risk"})
    df["income_group"]     = pd.cut(df["person_income"],
        bins=[-np.inf,29999,69999,np.inf], labels=["Low Income","Middle Income","High Income"])
    df["employment_group"] = pd.cut(df["person_emp_length"],
        bins=[-np.inf,1.999,4.999,np.inf], labels=["New Employee","Mid Experience","Experienced"])
    for cat in CAT_COLS:
        classes = LABEL_MAPS[cat]
        df[cat+"_enc"] = df[cat].apply(lambda x: classes.index(x) if x in classes else 0)
    return df


@st.cache_resource(show_spinner="Training models … (one-time)")
def train_models(df):
    X = df[FEAT_COLS].copy()
    y = df["loan_status"].copy()
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    rf = RandomForestClassifier(n_estimators=150,max_depth=15,random_state=42,n_jobs=-1)
    rf.fit(X_tr,y_tr)
    rf_p = rf.predict_proba(X_te)[:,1]
    rf_pred = (rf_p>=0.5).astype(int)
    sc = StandardScaler()
    lr = LogisticRegression(max_iter=1000,random_state=42)
    lr.fit(sc.fit_transform(X_tr),y_tr)
    lr_p = lr.predict_proba(sc.transform(X_te))[:,1]
    lr_pred = (lr_p>=0.5).astype(int)
    return dict(
        rf=rf, lr=lr, sc=sc, y_te=y_te,
        rf_p=rf_p, rf_pred=rf_pred,
        lr_p=lr_p, lr_pred=lr_pred,
        rf_auc=round(roc_auc_score(y_te,rf_p),4),
        lr_auc=round(roc_auc_score(y_te,lr_p),4),
        rf_rep=classification_report(y_te,rf_pred,output_dict=True),
        lr_rep=classification_report(y_te,lr_pred,output_dict=True),
        feat_imp=list(rf.feature_importances_),
    )


@st.cache_data
def agg_all(df):
    def _a(grp):
        return (df.groupby(grp,observed=True).agg(
            Total=("loan_status","count"),
            Default_Rate=("loan_status",lambda x: round(x.mean()*100,2)),
            Avg_Loan=("loan_amnt",lambda x: round(x.mean(),2)),
            Avg_Rate=("loan_int_rate",lambda x: round(x.mean(),2)),
        ).reset_index())
    return (
        _a("loan_grade").sort_values("loan_grade"),
        _a("loan_intent").sort_values("Default_Rate",ascending=False),
        _a("cb_person_default_on_file"),
        _a("income_group").sort_values("Default_Rate",ascending=False),
        _a("person_home_ownership").sort_values("Default_Rate",ascending=False),
        _a("employment_group").sort_values("Default_Rate",ascending=False),
    )


raw_df = load_raw()

if raw_df is None:
    st.markdown("""
    <div style="background:#FFFFFF;border-radius:20px;padding:4rem 3rem;text-align:center;
                box-shadow:0 4px 32px rgba(15,23,42,0.08);margin-top:4rem;
                border-top:5px solid #E53935;max-width:600px;margin-left:auto;margin-right:auto;">
        <div style="font-size:3.5rem;">📂</div>
        <h2 style="color:#0F172A;margin:1rem 0 0.7rem;font-size:1.7rem;">Dataset Not Found</h2>
        <p style="font-size:1rem;color:#64748B;max-width:440px;margin:0 auto;line-height:1.7;">
            Place <strong>credit_risk_modelling_dataset.csv</strong> in the same
            folder as this script and restart the app.
        </p>
    </div>""", unsafe_allow_html=True)
    st.stop()

try:
    df = build_pipeline(raw_df)
except Exception as e:
    st.error(f"Dataset validation error: {e}")
    st.stop()

M = train_models(df)
grade_df, intent_df, hist_df, income_df, home_df, emp_df = agg_all(df)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 · OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if nav == "📊  Overview":
    st.markdown("# 📊 Credit Risk Overview")
    st.caption(f"Dataset · **{len(raw_df):,} rows** · **{raw_df.shape[1]} columns** → after cleaning: **{len(df):,} rows**")
    st.divider()

    total = len(df)
    deflt = int(df["loan_status"].sum())
    safe  = total - deflt
    dr    = deflt / total * 100
    avgl  = df["loan_amnt"].mean()
    avgr  = df["loan_int_rate"].mean()

    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: kpi("Total Borrowers",   f"{total:,}",    "in dataset",              C_INDIGO, "👥")
    with c2: kpi("Defaulted Loans",   f"{deflt:,}",    f"{dr:.1f}% default rate", C_RED,    "⚠️")
    with c3: kpi("Safe Borrowers",    f"{safe:,}",     f"{100-dr:.1f}% safe",     C_GREEN,  "✅")
    with c4: kpi("Avg Loan Amount",   f"${avgl:,.0f}", "per borrower",            C_AMBER,  "💰")
    with c5: kpi("Avg Interest Rate", f"{avgr:.2f}%",  "portfolio average",       C_PURPLE, "📈")

    insight("Portfolio Interpretation", [
        f"Observed default rate is {dr:.1f}% — {deflt:,} of {total:,} borrowers, indicating meaningful credit risk.",
        f"Average loan of ${avgl:,.0f} at {avgr:.2f}% interest gives a snapshot of the portfolio's central tendency.",
        "Always combine grade, intent, and income charts — no single visualisation is causal evidence on its own.",
    ], tone="info")

    st.markdown("<br>", unsafe_allow_html=True)
    r1,r2,r3 = st.columns([1,1.7,1.7])

    with r1:
        sec("Risk Distribution")
        rc = df["risk_segment"].value_counts().reset_index()
        rc.columns = ["Segment","Count"]
        fig = px.pie(rc, names="Segment", values="Count", hole=0.58,
                     color="Segment",
                     color_discrete_map={"High Risk":C_RED,"Low Risk":C_GREEN})
        fig.update_traces(
            textposition="inside", textinfo="percent+label",
            textfont=dict(size=14,color="white"),
            marker=dict(line=dict(color="#F0F4F8",width=3)))
        fig.update_layout(**chart_layout(340), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with r2:
        sec("Default Rate by Loan Grade")
        fig = go.Figure(go.Bar(
            x=grade_df["loan_grade"], y=grade_df["Default_Rate"],
            marker_color=[GRADE_COLORS.get(g,"#888") for g in grade_df["loan_grade"]],
            text=[f"{v}%" for v in grade_df["Default_Rate"]],
            textposition="outside", textfont=dict(size=13,color="#1E293B"), width=0.55,
        ))
        fig.update_layout(**chart_layout(340))
        set_axes(fig, xt="Loan Grade", yt="Default Rate (%)", yr=[0,115])
        st.plotly_chart(fig, use_container_width=True)

    with r3:
        sec("Avg Loan Amount by Home Ownership")
        hl = df.groupby("person_home_ownership")["loan_amnt"].mean().reset_index().sort_values("loan_amnt")
        fig = go.Figure(go.Bar(
            x=hl["loan_amnt"], y=hl["person_home_ownership"], orientation="h",
            marker=dict(color=hl["loan_amnt"],colorscale=[[0,"#FDE68A"],[1,C_AMBER]],showscale=False),
            text=hl["loan_amnt"].apply(lambda x: f"${x:,.0f}"),
            textposition="outside", textfont=dict(size=13,color="#1E293B"),
        ))
        fig.update_layout(**chart_layout(340))
        set_axes(fig, xt="Avg Loan Amount ($)", yt="")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    r4,r5 = st.columns(2)

    with r4:
        sec("Loan Amount Distribution by Risk Segment")
        fig = px.histogram(df, x="loan_amnt", color="risk_segment",
                           nbins=60, barmode="overlay", opacity=0.76,
                           color_discrete_map={"High Risk":C_RED,"Low Risk":C_GREEN})
        fig.update_layout(**chart_layout(340))
        fig.update_layout(legend=dict(font=dict(size=13),orientation="h",y=1.09))
        set_axes(fig, xt="Loan Amount ($)", yt="Number of Borrowers")
        st.plotly_chart(fig, use_container_width=True)

    with r5:
        sec("Loan Volume by Intent Category")
        ic = df["loan_intent"].value_counts().reset_index()
        ic.columns = ["Intent","Count"]
        fig = go.Figure(go.Bar(
            x=ic["Intent"], y=ic["Count"],
            marker_color=[INTENT_COLORS.get(i,C_INDIGO) for i in ic["Intent"]],
            text=ic["Count"].apply(lambda x: f"{x:,}"),
            textposition="outside", textfont=dict(size=12,color="#1E293B"),
        ))
        fig.update_layout(**chart_layout(340))
        set_axes(fig, xt="Loan Intent / Purpose", yt="Number of Loans")
        fig.update_xaxes(tickangle=-18)
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 · DEEP ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "🔍  Deep Analytics":
    st.markdown("# 🔍 Deep Analytics")
    st.caption("Filter and explore borrower-level distributions across multiple dimensions.")
    st.divider()

    with st.expander("🔧  Filter Dataset", expanded=True):
        f1,f2,f3,f4 = st.columns(4)
        with f1:
            g_f = st.multiselect("Loan Grade",
                sorted(df["loan_grade"].unique()), sorted(df["loan_grade"].unique()))
        with f2:
            i_f = st.multiselect("Loan Intent",
                sorted(df["loan_intent"].unique()), sorted(df["loan_intent"].unique()))
        with f3:
            h_f = st.multiselect("Home Ownership",
                sorted(df["person_home_ownership"].unique()), sorted(df["person_home_ownership"].unique()))
        with f4:
            s_f = st.multiselect("Risk Segment", ["High Risk","Low Risk"], ["High Risk","Low Risk"])
        age_r = st.slider("Age Range",
            int(df["person_age"].min()), int(df["person_age"].max()),
            (int(df["person_age"].min()), int(df["person_age"].max())))

    dff = df[
        df["loan_grade"].isin(g_f) &
        df["loan_intent"].isin(i_f) &
        df["person_home_ownership"].isin(h_f) &
        df["risk_segment"].isin(s_f) &
        df["person_age"].between(*age_r)
    ]
    st.markdown(
        f"<p style='font-size:1rem;font-weight:700;color:#334155;'>"
        f"✅ &nbsp; <strong style='color:#4F46E5;'>{len(dff):,} rows</strong> match current filters</p>",
        unsafe_allow_html=True)
    st.divider()

    t1,t2,t3,t4 = st.tabs(["📦  Box Plots","🎻  Violin Plots","🔵  Scatter Matrix","🌞  Sunburst"])

    with t1:
        st.markdown("<br>", unsafe_allow_html=True)
        bc1,bc2 = st.columns(2)
        with bc1:
            feat_b = st.selectbox("Feature to Analyse",
                NUMERIC_FEATS, index=NUMERIC_FEATS.index("loan_int_rate"), key="bf")
        with bc2:
            grp_b = st.radio("Group By",
                ["risk_segment","loan_grade","income_group","employment_group"],
                horizontal=True, key="bg")
        fig = px.box(dff, x=grp_b, y=feat_b, color=grp_b,
                     color_discrete_sequence=[C_RED,C_INDIGO,C_AMBER,C_GREEN,C_TEAL,C_PURPLE],
                     points="outliers")
        fig.update_traces(marker=dict(size=4,opacity=0.45))
        fig.update_layout(**chart_layout(440))
        set_axes(fig, xt=grp_b.replace("_"," ").title(), yt=feat_b.replace("_"," ").title())
        st.plotly_chart(fig, use_container_width=True)

    with t2:
        st.markdown("<br>", unsafe_allow_html=True)
        vc1,vc2 = st.columns(2)
        with vc1:
            feat_v = st.selectbox("Feature to Analyse",
                NUMERIC_FEATS, index=NUMERIC_FEATS.index("loan_amnt"), key="vf")
        with vc2:
            grp_v = st.radio("Group By",
                ["risk_segment","loan_grade","income_group"],
                horizontal=True, key="vg")
        fig = px.violin(dff, x=grp_v, y=feat_v, color=grp_v, box=True,
                        color_discrete_sequence=[C_INDIGO,C_RED,C_TEAL,C_AMBER,C_GREEN,C_PURPLE])
        fig.update_layout(**chart_layout(440))
        set_axes(fig, xt=grp_v.replace("_"," ").title(), yt=feat_v.replace("_"," ").title())
        st.plotly_chart(fig, use_container_width=True)

    with t3:
        st.markdown("<br>", unsafe_allow_html=True)
        sm_f = st.multiselect("Select Features (choose 2–5)",
            NUMERIC_FEATS, ["loan_amnt","loan_int_rate","loan_percent_income","person_income"])
        if len(sm_f) >= 2:
            samp = dff.sample(min(3000,len(dff)), random_state=1)
            fig  = px.scatter_matrix(samp, dimensions=sm_f, color="risk_segment",
                                     color_discrete_map={"High Risk":C_RED,"Low Risk":C_GREEN},
                                     opacity=0.42)
            fig.update_traces(diagonal_visible=False, showupperhalf=False,
                              marker=dict(size=4))
            fig.update_layout(**chart_layout(600))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Select at least 2 features to display the scatter matrix.")

    with t4:
        st.markdown("<br>", unsafe_allow_html=True)
        ss = dff.sample(min(10000,len(dff)), random_state=1)
        fig = px.sunburst(ss, path=["income_group","loan_grade","risk_segment"],
                          color="loan_grade",
                          color_discrete_map={**GRADE_COLORS,"(?)":"#CCC"})
        fig.update_layout(paper_bgcolor="#FFFFFF",
                          font=dict(size=13,color="#1E293B"),
                          height=520, margin=dict(t=30,b=20))
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 · AGGREGATIONS
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "📈  Aggregations":
    st.markdown("# 📈 Aggregations & Drill-Downs")
    st.caption("Explore default rates, loan volumes, and averages across key borrower segments.")
    st.divider()

    drill = st.multiselect("🔎  Drill-down by Loan Grade (applies to all tabs)",
        sorted(df["loan_grade"].unique()), sorted(df["loan_grade"].unique()))
    dff = df[df["loan_grade"].isin(drill)]
    gd,ind,hid,ind2,hmd,epd = agg_all(dff)

    def dual_chart(df_a, xcol):
        fig = make_subplots(specs=[[{"secondary_y":True}]])
        bar_clrs = [GRADE_COLORS.get(g,C_INDIGO) for g in df_a[xcol]] if xcol=="loan_grade" else [C_INDIGO]*len(df_a)
        fig.add_trace(go.Bar(
            x=df_a[xcol], y=df_a["Total"], name="Total Loans",
            marker_color=bar_clrs, opacity=0.85,
            text=df_a["Total"].apply(lambda x: f"{x:,}"),
            textposition="outside", textfont=dict(size=12,color="#1E293B"),
        ), secondary_y=False)
        fig.add_trace(go.Scatter(
            x=df_a[xcol], y=df_a["Default_Rate"],
            name="Default Rate (%)", mode="lines+markers",
            line=dict(color=C_RED,width=3),
            marker=dict(size=9,color=C_RED,line=dict(color="white",width=2)),
        ), secondary_y=True)
        fig.update_yaxes(title_text="Total Loans", title_font=dict(size=13),
                         tickfont=dict(size=12), gridcolor="#EEF2F7", secondary_y=False)
        fig.update_yaxes(title_text="Default Rate (%)",
                         title_font=dict(size=13,color=C_RED),
                         tickfont=dict(size=12,color=C_RED), secondary_y=True)
        fig.update_xaxes(tickfont=dict(size=13), title_font=dict(size=13))
        fig.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#FAFBFD",
                          font=dict(size=13,color="#1E293B"),
                          legend=dict(font=dict(size=12),orientation="h",y=1.1),
                          height=410)
        return fig

    RENAME = {"Total":"Total Loans","Default_Rate":"Default Rate (%)","Avg_Loan":"Avg Loan ($)","Avg_Rate":"Avg Rate (%)"}

    t1,t2,t3,t4,t5,t6 = st.tabs([
        "🏅 Loan Grade","🎯 Loan Intent","📋 Default History",
        "💵 Income Group","🏠 Home Ownership","💼 Employment"])

    with t1:
        st.markdown("<br>", unsafe_allow_html=True)
        sec("Loan Volume & Default Rate by Loan Grade")
        st.plotly_chart(dual_chart(gd,"loan_grade"), use_container_width=True)
        st.dataframe(gd.rename(columns={**RENAME,"loan_grade":"Loan Grade"}), hide_index=True, use_container_width=True)

    with t2:
        st.markdown("<br>", unsafe_allow_html=True)
        sec("Default Rate by Loan Intent / Purpose")
        fig = go.Figure(go.Bar(
            x=ind["Default_Rate"], y=ind["loan_intent"], orientation="h",
            marker=dict(color=ind["Default_Rate"],
                        colorscale=[[0,"#DCFCE7"],[0.5,"#FEF9C3"],[1,"#FEE2E2"]],
                        showscale=False),
            text=ind["Default_Rate"].apply(lambda x: f"{x}%"),
            textposition="outside", textfont=dict(size=13,color="#1E293B"),
        ))
        fig.update_layout(**chart_layout(380))
        set_axes(fig, xt="Default Rate (%)", yt="")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(ind.rename(columns={**RENAME,"loan_intent":"Loan Intent"}), hide_index=True, use_container_width=True)

    with t3:
        st.markdown("<br>", unsafe_allow_html=True)
        sec("Default Rate by Prior Default on File")
        hid["Label"] = hid["cb_person_default_on_file"].map({"Y":"Prior Default  (Y)","N":"No Prior Default  (N)"})
        fig = go.Figure(go.Bar(
            x=hid["Label"], y=hid["Default_Rate"],
            marker_color=[C_RED,C_GREEN][:len(hid)],
            text=hid["Default_Rate"].apply(lambda x: f"{x}%"),
            textposition="outside", textfont=dict(size=15,color="#1E293B"), width=0.42,
        ))
        fig.update_layout(**chart_layout(380), showlegend=False)
        set_axes(fig, xt="Prior Default Status", yt="Default Rate (%)", yr=[0,55])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(hid.rename(columns={**RENAME,"cb_person_default_on_file":"Default on File"}), hide_index=True, use_container_width=True)

    with t4:
        st.markdown("<br>", unsafe_allow_html=True)
        sec("Default Rate by Annual Income Group")
        ig_c = {"Low Income":C_RED,"Middle Income":C_AMBER,"High Income":C_GREEN}
        fig = go.Figure([
            go.Bar(x=[str(r["income_group"])], y=[r["Default_Rate"]],
                   name=str(r["income_group"]),
                   marker_color=ig_c.get(str(r["income_group"]),C_INDIGO),
                   text=[f"{r['Default_Rate']}%"],
                   textposition="outside", textfont=dict(size=15,color="#1E293B"), width=0.42)
            for _,r in ind2.iterrows()
        ])
        fig.update_layout(**chart_layout(380), showlegend=False)
        set_axes(fig, xt="Annual Income Group", yt="Default Rate (%)", yr=[0,65])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(ind2.rename(columns={**RENAME,"income_group":"Income Group"}), hide_index=True, use_container_width=True)

    with t5:
        st.markdown("<br>", unsafe_allow_html=True)
        sec("Default Rate by Home Ownership Type")
        fig = go.Figure(go.Bar(
            x=hmd["person_home_ownership"], y=hmd["Default_Rate"],
            marker=dict(color=hmd["Default_Rate"],
                        colorscale=[[0,"#DCFCE7"],[1,"#FEE2E2"]],
                        showscale=True,
                        colorbar=dict(title="Default %",tickfont=dict(size=12))),
            text=hmd["Default_Rate"].apply(lambda x: f"{x}%"),
            textposition="outside", textfont=dict(size=14,color="#1E293B"),
        ))
        fig.update_layout(**chart_layout(380))
        set_axes(fig, xt="Home Ownership Type", yt="Default Rate (%)", yr=[0,46])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(hmd.rename(columns={**RENAME,"person_home_ownership":"Home Ownership"}), hide_index=True, use_container_width=True)

    with t6:
        st.markdown("<br>", unsafe_allow_html=True)
        sec("Default Rate by Employment Experience Level")
        ep_c = [C_RED,C_AMBER,C_GREEN]
        fig = go.Figure([
            go.Bar(x=[str(r["employment_group"])], y=[r["Default_Rate"]],
                   name=str(r["employment_group"]),
                   marker_color=ep_c[i%len(ep_c)],
                   text=[f"{r['Default_Rate']}%"],
                   textposition="outside", textfont=dict(size=15,color="#1E293B"), width=0.42)
            for i,(_,r) in enumerate(epd.iterrows())
        ])
        fig.update_layout(**chart_layout(380), showlegend=False)
        set_axes(fig, xt="Employment Experience Level", yt="Default Rate (%)", yr=[0,45])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(epd.rename(columns={**RENAME,"employment_group":"Employment Group"}), hide_index=True, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 · CORRELATION & HEATMAP
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "🔗  Correlation & Heatmap":
    st.markdown("# 🔗 Correlation & Heatmap")
    st.caption("Pearson correlation between numeric features and the loan default outcome (loan_status = 1).")
    st.divider()

    num_df = df[NUMERIC_FEATS + ["loan_status"]].copy()
    cm_mat = num_df.corr()
    cols   = cm_mat.columns.tolist()
    z      = cm_mat.values.round(3)

    sec("Full Numeric Feature Correlation Heatmap")
    fig = go.Figure(go.Heatmap(
        z=z, x=cols, y=cols,
        colorscale=[[0,"#2E7D32"],[0.5,"#FFFFFF"],[1,"#E53935"]],
        zmid=0, zmin=-1, zmax=1,
        text=z, texttemplate="<b>%{text:.2f}</b>",
        textfont=dict(size=12),
        hovertemplate="%{x} × %{y}: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(paper_bgcolor="#FFFFFF", font=dict(size=13,color="#1E293B"),
                      height=530, margin=dict(t=20,b=65,l=20,r=20))
    fig.update_xaxes(tickfont=dict(size=11), tickangle=-30,
                     title_text="Feature", title_font=dict(size=13))
    fig.update_yaxes(tickfont=dict(size=11), title_text="Feature",
                     title_font=dict(size=13))
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    sec("Feature Correlation with Target Variable — loan_status")
    corr_ls = (cm_mat["loan_status"].drop("loan_status")
               .reset_index()
               .rename(columns={"index":"Feature","loan_status":"Pearson r"})
               .sort_values("Pearson r"))
    bar_cols = [C_GREEN if v < 0 else C_RED for v in corr_ls["Pearson r"]]
    fig = go.Figure(go.Bar(
        x=corr_ls["Pearson r"], y=corr_ls["Feature"], orientation="h",
        marker_color=bar_cols,
        text=corr_ls["Pearson r"].apply(lambda x: f"{x:+.4f}"),
        textposition="outside", textfont=dict(size=13,color="#1E293B"), width=0.6,
    ))
    fig.add_vline(x=0, line_dash="dash", line_color="#94A3B8", line_width=2)
    fig.update_layout(**chart_layout(400))
    set_axes(fig, xt="Pearson r  with  loan_status  (target variable)", yt="")
    st.plotly_chart(fig, use_container_width=True)

    insight("Correlation Interpretation", [
        "Red bars (positive r): features that increase default probability — e.g. loan_int_rate, loan_percent_income.",
        "Green bars (negative r): features that reduce default probability — e.g. person_income, cb_person_cred_hist_length.",
        "Correlation is not causation. Combine with aggregation drill-downs for richer insight.",
    ], tone="info")

    st.divider()
    sec("Top Risk Driver Scatter Plots")
    sc1,sc2 = st.columns(2)
    samp = df.sample(min(5000,len(df)), random_state=42)

    with sc1:
        fig = px.scatter(samp, x="loan_percent_income", y="loan_int_rate",
                         color="risk_segment", opacity=0.42,
                         color_discrete_map={"High Risk":C_RED,"Low Risk":C_GREEN})
        fig.update_layout(**chart_layout(390),
                          title=dict(text="Loan % of Income  vs  Interest Rate",
                                     font=dict(size=15,color="#1E293B")))
        fig.update_layout(legend=dict(font=dict(size=13)))
        set_axes(fig, xt="Loan as % of Annual Income", yt="Interest Rate (%)")
        st.plotly_chart(fig, use_container_width=True)

    with sc2:
        fig = px.scatter(samp, x="person_income", y="loan_amnt",
                         color="risk_segment", opacity=0.42,
                         color_discrete_map={"High Risk":C_RED,"Low Risk":C_GREEN})
        fig.update_layout(**chart_layout(390),
                          title=dict(text="Annual Income  vs  Loan Amount",
                                     font=dict(size=15,color="#1E293B")))
        fig.update_layout(legend=dict(font=dict(size=13)))
        set_axes(fig, xt="Annual Income ($)", yt="Loan Amount ($)")
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 · LOAN RISK PREDICTOR
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "🎯  Loan Risk Predictor":
    st.markdown("# 🎯 Loan Risk Predictor")
    st.caption("Enter applicant details below to receive a real-time default risk score from both ML models. Results are saved automatically to the Footprint Database.")
    st.divider()

    with st.form("pred_form"):
        st.markdown("""
        <div style="background:#EEF2FF;border-radius:14px;padding:0.9rem 1.4rem;
                    border-left:5px solid #4F46E5;margin-bottom:1.3rem;">
            <p style="font-size:0.96rem;font-weight:800;color:#1E1B4B;margin:0;">
                🏢 &nbsp; Institution &amp; Applicant Details
            </p>
        </div>""", unsafe_allow_html=True)

        tc1,_ = st.columns([1,3])
        with tc1:
            institution = st.text_input("Institution Name", value="Bank A")

        st.markdown("<br>", unsafe_allow_html=True)
        pc1,pc2,pc3 = st.columns(3)

        with pc1:
            st.markdown("**👤 Personal Information**")
            p_age  = st.number_input("Age (years)",              18, 100, 30)
            p_inc  = st.number_input("Annual Income ($)",      1000, 5_000_000, 55000, step=1000)
            p_home = st.selectbox("Home Ownership Status",     LABEL_MAPS["person_home_ownership"])
            p_emp  = st.number_input("Employment Length (yrs)", 0.0, 50.0, 4.0, step=0.5)

        with pc2:
            st.markdown("**📋 Loan Details**")
            l_int  = st.selectbox("Loan Purpose / Intent", LABEL_MAPS["loan_intent"])
            l_grd  = st.selectbox("Loan Grade",            LABEL_MAPS["loan_grade"])
            l_amt  = st.number_input("Loan Amount ($)",    500, 500_000, 10000, step=500)
            l_rate = st.number_input("Interest Rate (%)",  1.0, 35.0, 11.0, step=0.1)

        with pc3:
            st.markdown("**🏦 Credit Profile**")
            l_pct  = st.number_input("Loan as % of Annual Income", 0.01, 1.0, 0.18, step=0.01)
            l_dfl  = st.selectbox("Prior Default on File",
                LABEL_MAPS["cb_person_default_on_file"],
                format_func=lambda x: "Yes (Y)" if x=="Y" else "No (N)")
            l_crd  = st.number_input("Credit History Length (yrs)", 1, 50, 5)

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🚀  Predict Default Risk", use_container_width=True)

    if submitted:
        applicant = {
            "person_age":p_age, "person_income":p_inc,
            "person_home_ownership":p_home, "person_emp_length":p_emp,
            "loan_intent":l_int, "loan_grade":l_grd,
            "loan_amnt":l_amt, "loan_int_rate":l_rate,
            "loan_percent_income":l_pct,
            "cb_person_default_on_file":l_dfl,
            "cb_person_cred_hist_length":l_crd,
        }
        X_in    = encode_applicant(applicant)
        X_in_sc = M["sc"].transform(X_in)
        rf_prob = float(M["rf"].predict_proba(X_in)[0,1])
        lr_prob = float(M["lr"].predict_proba(X_in_sc)[0,1])
        avg_pr  = (rf_prob + lr_prob) / 2
        pred    = 1 if avg_pr >= 0.5 else 0

        st.divider()
        if pred == 1:
            st.markdown(f"""
            <div style="background:#FFF5F5;border:2px solid {C_RED};border-radius:18px;
                        padding:2rem;text-align:center;box-shadow:0 4px 24px rgba(229,57,53,0.11);">
                <div style="font-size:3rem;">⚠️</div>
                <div style="font-size:1.9rem;font-weight:900;color:{C_RED};margin:0.5rem 0;letter-spacing:-0.02em;">HIGH DEFAULT RISK</div>
                <div style="font-size:1.1rem;color:#7F1D1D;font-weight:600;">Ensemble probability: &nbsp;<strong>{avg_pr*100:.1f}%</strong></div>
                <div style="font-size:0.95rem;color:#991B1B;margin-top:0.4rem;">Applicant is predicted to <strong>DEFAULT</strong> on this loan.</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background:#F0FDF4;border:2px solid {C_GREEN};border-radius:18px;
                        padding:2rem;text-align:center;box-shadow:0 4px 24px rgba(46,125,50,0.09);">
                <div style="font-size:3rem;">✅</div>
                <div style="font-size:1.9rem;font-weight:900;color:{C_GREEN};margin:0.5rem 0;letter-spacing:-0.02em;">LOW DEFAULT RISK</div>
                <div style="font-size:1.1rem;color:#14532D;font-weight:600;">Ensemble probability: &nbsp;<strong>{avg_pr*100:.1f}%</strong></div>
                <div style="font-size:0.95rem;color:#166534;margin-top:0.4rem;">Applicant is predicted to <strong>REPAY</strong> the loan.</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        kc1,kc2,kc3 = st.columns(3)
        with kc1: kpi("Random Forest",       f"{rf_prob*100:.1f}%", "Default probability", C_INDIGO, "🌲")
        with kc2: kpi("Logistic Regression", f"{lr_prob*100:.1f}%", "Default probability", C_AMBER,  "📉")
        with kc3: kpi("Ensemble Average",    f"{avg_pr*100:.1f}%",  "Final decision score",
                       C_RED if pred else C_GREEN, "🎯")

        insight("Prediction Interpretation", [
            f"Random Forest: {rf_prob*100:.1f}% default probability.  Logistic Regression: {lr_prob*100:.1f}%.",
            f"Ensemble (simple average): {avg_pr*100:.1f}% — HIGH risk threshold is ≥ 50%.",
            "This is a model-based screening signal only and does not constitute a financial approval or denial decision.",
        ], tone="warn" if pred==1 else "good")

        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=avg_pr*100,
            number={"suffix":"%","font":{"size":50,"color":"#1E293B","family":"DM Sans, Segoe UI"}},
            title={"text":"<b>Default Probability</b>","font":{"size":18,"color":"#1E293B"}},
            delta={"reference":50,"increasing":{"color":C_RED},"decreasing":{"color":C_GREEN},"font":{"size":15}},
            gauge={
                "axis":{"range":[0,100],"tickwidth":2,"tickcolor":"#64748B","tickfont":{"size":14,"color":"#475569"}},
                "bar":{"color":C_RED if avg_pr>=0.5 else C_GREEN,"thickness":0.27},
                "bgcolor":"#FAFBFD","borderwidth":2,"bordercolor":"#CBD5E1",
                "steps":[
                    {"range":[0,30],"color":"#DCFCE7"},
                    {"range":[30,60],"color":"#FEF9C3"},
                    {"range":[60,100],"color":"#FEE2E2"},
                ],
                "threshold":{"line":{"color":"#334155","width":3},"thickness":0.8,"value":50},
            },
        ))
        fig.update_layout(height=360, paper_bgcolor="#FFFFFF",
                          font=dict(family="DM Sans, Segoe UI", color="#1E293B"),
                          margin=dict(t=50,b=20))
        st.plotly_chart(fig, use_container_width=True)

        append_log({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "institution": institution,
            **applicant,
            "rf_probability_pct":  round(rf_prob*100,2),
            "lr_probability_pct":  round(lr_prob*100,2),
            "predicted_default":   pred,
        })
        st.success("✅  Prediction saved — navigate to **🗄️ Footprint Database** to view all records.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 6 · FOOTPRINT DATABASE
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "🗄️  Footprint Database":
    st.markdown("# 🗄️ Footprint Database")
    st.caption("Every applicant scored through the Risk Predictor is stored here — a growing historical record of assessments.")
    st.divider()

    log_df = load_log()
    if log_df.empty:
        st.markdown("""
        <div style="background:#FFFFFF;border-radius:20px;padding:4rem 3rem;text-align:center;
                    box-shadow:0 4px 32px rgba(15,23,42,0.07);border-top:5px solid #4F46E5;
                    max-width:580px;margin:0 auto;">
            <div style="font-size:3.5rem;">🗄️</div>
            <h2 style="color:#0F172A;margin:1rem 0 0.6rem;font-size:1.6rem;">No Records Yet</h2>
            <p style="font-size:0.97rem;color:#64748B;max-width:400px;margin:0 auto;line-height:1.7;">
                Go to <strong>🎯 Loan Risk Predictor</strong> and assess your first
                applicant. Records appear here automatically.
            </p>
        </div>""", unsafe_allow_html=True)
        st.stop()

    tot  = len(log_df)
    hi   = int((log_df["predicted_default"]==1).sum()) if "predicted_default" in log_df.columns else 0
    lo   = tot - hi
    rate = hi / tot * 100 if tot else 0

    k1,k2,k3,k4 = st.columns(4)
    with k1: kpi("Total Assessed", f"{tot:,}",    "all time",           C_INDIGO, "📊")
    with k2: kpi("High Risk",      f"{hi:,}",     "predicted default",  C_RED,    "⚠️")
    with k3: kpi("Low Risk",       f"{lo:,}",     "predicted safe",     C_GREEN,  "✅")
    with k4: kpi("Risk Rate",      f"{rate:.1f}%","of all assessed",    C_AMBER,  "📈")

    insight("Database Interpretation", [
        f"Footprint Database contains {tot:,} assessments — {hi:,} flagged high risk.",
        f"Saved high-risk share: {rate:.1f}%. This reflects model output on assessed cases only.",
        "Use this section to monitor your assessed pipeline and track exposure over time.",
    ], tone="info")

    st.divider()
    if tot >= 2:
        fa1,fa2 = st.columns(2)
        with fa1:
            sec("Risk Split of Assessed Applicants")
            rc = (log_df["predicted_default"].map({1:"High Risk",0:"Low Risk"})
                  .value_counts().reset_index())
            rc.columns = ["Segment","Count"]
            fig = px.pie(rc, names="Segment", values="Count", hole=0.52,
                         color="Segment",
                         color_discrete_map={"High Risk":C_RED,"Low Risk":C_GREEN})
            fig.update_traces(textfont=dict(size=14),
                              marker=dict(line=dict(color="#F0F4F8",width=3)))
            fig.update_layout(**chart_layout(320))
            st.plotly_chart(fig, use_container_width=True)

        with fa2:
            sec("Assessments Over Time")
            if "timestamp" in log_df.columns:
                log_df["date"] = pd.to_datetime(log_df["timestamp"]).dt.date
                tl = log_df.groupby("date").size().reset_index(name="Assessments")
                fig = px.area(tl, x="date", y="Assessments",
                               color_discrete_sequence=[C_INDIGO], markers=True)
                fig.update_layout(**chart_layout(320))
                set_axes(fig, xt="Date", yt="Number of Assessments")
                st.plotly_chart(fig, use_container_width=True)

        if "rf_probability_pct" in log_df.columns and tot >= 3:
            sec("RF Default Probability Distribution")
            fig = px.histogram(log_df, x="rf_probability_pct",
                               color="predicted_default",
                               color_discrete_map={1:C_RED,0:C_GREEN},
                               nbins=20, barmode="overlay", opacity=0.82)
            fig.update_layout(**chart_layout(320))
            set_axes(fig, xt="RF Default Probability (%)", yt="Count")
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    sec("All Assessment Records")
    view = log_df.copy()
    vf1,vf2 = st.columns([2,1])
    with vf1:
        if "institution" in log_df.columns:
            opts  = sorted(log_df["institution"].dropna().unique())
            inst_f = st.multiselect("Filter by Institution", opts, default=opts)
            view   = view[view["institution"].isin(inst_f)]
    with vf2:
        if "predicted_default" in log_df.columns:
            rf_f = st.multiselect("Filter by Risk Level", [0,1], default=[0,1],
                format_func=lambda x: "Low Risk (0)" if x==0 else "High Risk (1)")
            view = view[view["predicted_default"].isin(rf_f)]

    st.dataframe(view.reset_index(drop=True), use_container_width=True, height=420)
    st.download_button(
        "⬇️  Export Records as CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="credlens_footprint.csv",
        mime="text/csv",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 7 · RISK CHATBOT
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "💬  Risk Chatbot":
    st.markdown("# 💬 Risk Chatbot")
    st.caption("Ask analytical questions about the dataset, loan grades, intents, model metrics, and prediction records.")
    st.divider()

    ec1,ec2,ec3 = st.columns(3)
    with ec1:
        st.markdown("""
        <div style="background:#EFF6FF;border-radius:12px;padding:0.9rem 1.1rem;border-left:4px solid #3B82F6;">
        <p style="font-weight:800;font-size:0.84rem;color:#1E40AF;margin:0 0 0.35rem;">📊 Portfolio Questions</p>
        <p style="font-size:0.87rem;color:#1E293B;margin:0;line-height:1.6;">What is the overall default rate?<br>Give me a dataset summary.</p>
        </div>""", unsafe_allow_html=True)
    with ec2:
        st.markdown("""
        <div style="background:#F0FDF4;border-radius:12px;padding:0.9rem 1.1rem;border-left:4px solid #22C55E;">
        <p style="font-weight:800;font-size:0.84rem;color:#166534;margin:0 0 0.35rem;">🏅 Grades &amp; Intents</p>
        <p style="font-size:0.87rem;color:#1E293B;margin:0;line-height:1.6;">Which loan grade is riskiest?<br>Which intent has the highest default?</p>
        </div>""", unsafe_allow_html=True)
    with ec3:
        st.markdown("""
        <div style="background:#FFFBEB;border-radius:12px;padding:0.9rem 1.1rem;border-left:4px solid #F59E0B;">
        <p style="font-weight:800;font-size:0.84rem;color:#92400E;margin:0 0 0.35rem;">🎯 Models &amp; Records</p>
        <p style="font-size:0.87rem;color:#1E293B;margin:0;line-height:1.6;">What are the top feature drivers?<br>How many records in the database?</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [{
            "role":"assistant",
            "content":(
                "👋 Hello! I'm the CredLens Risk Chatbot. I can summarise the portfolio, "
                "explain loan grade and intent risk, highlight top model drivers, and review "
                "saved prediction records. What would you like to know?"
            ),
        }]

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask a question about credit risk analytics …")
    if user_input:
        st.session_state.chat_history.append({"role":"user","content":user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        log_df = load_log()
        reply  = chatbot_reply(user_input, df, M, log_df)
        st.session_state.chat_history.append({"role":"assistant","content":reply})
        with st.chat_message("assistant"):
            st.markdown(reply)

    st.divider()
    if st.button("🗑️  Clear Chat History"):
        st.session_state.chat_history = [{
            "role":"assistant",
            "content":"Chat cleared. What would you like to know?",
        }]
        st.rerun()

    st.info(
        "💡 This chatbot is analytics-aware — answers are grounded in the current dataset "
        "and model outputs. It does not browse the internet and does not issue loan approvals."
    )
