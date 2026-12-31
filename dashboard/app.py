import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# Page Configuration
st.set_page_config(
    page_title="Advertising Sales Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Theme colours
PANEL, WINE, TEXT, MUTED = "#FFF9F6", "#7A1F3D", "#3D0F22", "#805866"
GREEN, ROSE, AMBER = "#3FA796", "#D9527A", "#E8A33D"
CHANNEL_COLORS = {"TV": GREEN, "Radio": ROSE, "Newspaper": AMBER}

# Custom CSS
st.markdown(f"""
<style>
.stApp {{background:linear-gradient(160deg,#FFF6EC,#FDF0EA 60%,#FBE7E6); color:{TEXT};}}
[data-testid="stHeader"] {{background:transparent;}}
.block-container {{padding:2.4rem 1.4rem .8rem; max-width:1500px;}}
[data-testid="stVerticalBlock"] {{gap:.9rem;}}
[data-testid="stHorizontalBlock"] {{gap:1.1rem;}}
[data-testid="stMarkdownContainer"] {{margin-bottom:0;}}
h1,h2,h3,p,li,label {{color:{TEXT};}}
[data-testid="stSidebar"] {{background:linear-gradient(175deg,#4A0E26,#6E1736 65%,#A23A5C);}}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
    color: #FFE0C8 !important;
    font-weight: 700;
}}
[data-testid="stSidebar"] [role="radiogroup"] {{gap:6px;}}
[data-testid="stSidebar"] [role="radiogroup"] label {{width:100%; padding:10px 14px; border-radius:11px; border:1px solid transparent;}}
[data-testid="stSidebar"] [data-baseweb="radio"] > div:first-of-type {{display:none;}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{background:#FFFFFF18;}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{background:linear-gradient(90deg,#B83B66,#8E2A50); border-color:#F0A9B8; font-weight:700;}}
.brand {{text-align:center; font-size:1.55rem; font-weight:800; color:#FFE0C8; border-bottom:1px solid #F0A9B8; padding-bottom:12px;}}
.brand small {{display:block; font-size:.85rem; font-weight:400; color:#F8C9D4;}}
.promo {{border:1px solid #F0A9B8; border-radius:14px; padding:12px 14px; margin-top:14px; background:#FFFFFF14; font-size:.82rem;}}
.hero {{display:flex; align-items:center; gap:16px; padding:4px 6px 8px;}}
.hero .i {{font-size:2.7rem;}}
.hero h1 {{margin:0; padding:0; font-size:1.9rem; line-height:1.15; color:{TEXT};}}
.hero p {{margin:0; font-size:.9rem;}}
.hero small {{color:{MUTED};}}
.pill {{margin-left:auto; white-space:nowrap; background:#fff; border-radius:20px; padding:5px 14px; font-size:.8rem; box-shadow:0 2px 8px #7A1F3D22;}}
.cards {{display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; padding-bottom:4px;}}
.card {{display:flex; gap:12px; align-items:center; border-radius:14px; padding:14px 16px; background:#CFE0FB; box-shadow:0 3px 10px #7A1F3D1F;}}
.card:nth-child(5n+2) {{background:#D3EFDA;}} .card:nth-child(5n+3) {{background:#FFD9C9;}}
.card:nth-child(5n+4) {{background:#E4D5FA;}} .card:nth-child(5n+5) {{background:#FFEBB5;}}
.card .e {{font-size:1.8rem;}}
.card .l {{font-size:.8rem; font-weight:600;}}
.card .v {{font-size:1.45rem; font-weight:800; line-height:1.35;}}
.card .n {{font-size:.72rem; color:{MUTED};}}
.head {{background:linear-gradient(100deg,#6E1736,#A23A5C 75%,#D98794); color:#fff; font-weight:700; padding:10px 16px; margin-top:4px; border-radius:14px 14px 0 0;}}
.panel {{background:{PANEL}; border:1px solid #EFC4C4; border-top:0; border-radius:0 0 14px 14px; box-shadow:0 3px 10px #7A1F3D18;}}
.stats {{display:flex; flex-wrap:wrap; padding:14px 0; row-gap:12px;}}
.stats div {{flex:1; min-width:110px; padding:2px 16px; border-right:1px solid #EFC4C4;}}
.stats div:last-child {{border:0;}}
.stats b {{display:block; font-size:1.45rem; margin:2px 0 4px;}}
.stats span {{font-size:.72rem; background:#F9DDDF; border-radius:12px; padding:2px 10px;}}
.scroll {{height:200px; overflow:auto; margin:10px 12px;}}
.scroll table {{width:100%; border-collapse:collapse; font-size:.8rem;}}
.scroll th {{position:sticky; top:0; background:#F9DDDF;}}
.scroll th, .scroll td {{text-align:center !important; padding:5px 8px; border:1px solid #F2D5D3;}}
[data-testid="stImage"] img {{box-sizing:border-box; padding:8px; background:{PANEL}; border:1px solid #EFC4C4; border-radius:12px;}}
.result {{text-align:center; padding:22px; border-radius:16px; background:#FFD9C9; box-shadow:0 3px 10px #7A1F3D22;}}
.result .v {{font-size:3.2rem; font-weight:800; color:{WINE};}}
.stButton>button {{background:linear-gradient(90deg,#6E1736,#B83B66); border:0; border-radius:10px; font-weight:700;}}
.stButton>button p {{color:#fff;}}
.footer {{color:{MUTED}; font-size:.78rem; border-top:1px solid #EFC4C4; padding-top:12px; margin-top:10px; text-align:center;}}
/* Sidebar navigation labels */
.stRadio div[role="radiogroup"] label p {{
    color: #FFE0C8 !important;
    font-weight: 600 !important;
}}
</style>
""", unsafe_allow_html=True)

# Chart styling
sns.set_theme(style="whitegrid", rc={
    "figure.facecolor": PANEL, "axes.facecolor": PANEL, "savefig.facecolor": PANEL,
    "grid.color": "#F0DADA", "text.color": TEXT, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
    "axes.titlesize": 10, "axes.labelsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8
})


# UI helpers
def cards(items):
    html = "".join(
        f'<div class="card"><div class="e">{"".join(icon)}</div><div><div class="l">{label}</div>'
        f'<div class="v">{value}</div><div class="n">{note}</div></div></div>'
        for label, value, note, *icon in items
    )
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


def section(title, body=""):
    panel = f'<div class="panel">{body}</div>' if body else ""
    st.markdown(f'<div class="head">{title}</div>{panel}', unsafe_allow_html=True)


def stats(items):
    return '<div class="stats">' + "".join(
        f'<div>{label}<b>{value}</b><span>{tag}</span></div>' for label, value, tag in items
    ) + '</div>'


def hero(title, subtitle, extra=""):
    st.markdown(
        f'<div class="hero"><div class="i">📈</div><div><h1>{title}</h1><p>{subtitle}</p>'
        f'<small>{extra}</small></div><div class="pill">🟢 Dataset Loaded</div></div>',
        unsafe_allow_html=True
    )


def show(fig):
    fig.tight_layout(pad=1.0)
    st.pyplot(fig)
    plt.close(fig)


# Project Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "advertising_cleaned.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "best_random_forest.pkl"
)

REPORT_PATH = os.path.join(BASE_DIR, "reports")


# Load Dataset
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


# Load Trained Model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df = load_data()
model = load_model()

# Load Reports
model_comparison = pd.read_csv(os.path.join(REPORT_PATH, "model_comparison.csv"))
feature_importance = pd.read_csv(os.path.join(REPORT_PATH, "feature_importance.csv"))
actual_vs_predicted = pd.read_csv(os.path.join(REPORT_PATH, "actual_vs_predicted.csv"))
budget_comparison = pd.read_csv(os.path.join(REPORT_PATH, "budget_comparison.csv"))
budget_scenarios = pd.read_csv(os.path.join(REPORT_PATH, "budget_optimization_scenarios.csv"))

print(df.shape)

# Sidebar Navigation
st.sidebar.markdown(
    '<div class="brand">📈<br>AdSales Studio<small>Forecasting and<br>Budget Optimization</small></div>',
    unsafe_allow_html=True
)

ICONS = {
    "Overview": "🏠", "Sales Prediction": "🔮", "Model Performance": "🏆",
    "Feature Importance": "📌", "Marketing Optimization": "💰"
}
page = st.sidebar.radio(
    "Select Dashboard Section",
    list(ICONS),
    format_func=lambda name: f"{ICONS[name]}  {name}"
)

st.sidebar.markdown(
    '<div class="promo">💡 <b>Turn insights into growth</b><br>Explore, analyze, optimize</div>'
    '<div class="promo">Advertising Sales Prediction | Data Science Portfolio Project</div>',
    unsafe_allow_html=True
)

# Header
SUBTITLE = "Machine Learning Based Sales Forecasting & Marketing Budget Optimization"
if page == "Overview":
    hero("Advertising Sales Prediction", SUBTITLE,
         "An end-to-end Data Science project using Regression, Random Forest and Marketing Budget Analysis.")
else:
    hero(f"{ICONS[page]} {page}", SUBTITLE)

# Overview Page
if page == "Overview":
    best = budget_scenarios.iloc[0]

    cards([
        ("Total Records", len(df), "advertising records", "🗄️"),
        ("Average Sales", round(df["Sales"].mean(), 2), "per record", "📊"),
        ("Average TV Budget", round(df["TV"].mean(), 2), "per record", "📺"),
        ("Average Radio Budget", round(df["Radio"].mean(), 2), "per record", "📻"),
        ("Average Newspaper Budget", round(df["Newspaper"].mean(), 2), "per record", "📰"),
    ])

    left, right = st.columns([11, 10])
    with left:
        section("🏆 Model Highlights", stats([
            ("Test R² Score", "98.18%", "Tuned Random Forest"),
            ("MAE", "0.6289", "Test set"),
            ("RMSE", "0.7577", "Test set"),
        ]))
    with right:
        section("💰 Best Evaluated Budget", stats([
            ("TV / Radio / News",
             f"{best['TV']:.0f} / {best['Radio']:.0f} / {best['Newspaper']:.0f}", "Rounded allocation"),
            ("Predicted Sales", f"{best['Predicted_Sales']:.2f}", "Hypothetical estimate"),
        ]))

    left, right = st.columns([5, 4])
    with left:
        section("📊 Sales Distribution")
        fig, ax = plt.subplots(figsize=(6.4, 2.3))
        sns.histplot(df["Sales"], bins=20, kde=True, color=ROSE, ax=ax)
        ax.set_xlabel("Sales")
        ax.set_ylabel("Frequency")
        show(fig)
    with right:
        table = df.head(10).to_html(index=False, border=0)
        section("📅 Dataset Preview", f'<div class="scroll">{table}</div>')

    section("📣 Advertising Channel Insights")
    for col, (channel, color) in zip(st.columns(3), CHANNEL_COLORS.items()):
        with col:
            fig, ax = plt.subplots(figsize=(4.2, 1.95))
            sns.scatterplot(data=df, x=channel, y="Sales", color=color, s=12, ax=ax)
            ax.set_title(f"{channel} Budget vs Sales", fontsize=9)
            show(fig)

    section("📈 Key Statistics")
    cards([
        ("Mean Sales", f"{df['Sales'].mean():.2f}", "Average", "🧮"),
        ("Std Dev", f"{df['Sales'].std():.2f}", "Spread", "∑"),
        ("Min Sales", f"{df['Sales'].min():.2f}", "Lowest", "🔻"),
        ("Max Sales", f"{df['Sales'].max():.2f}", "Highest", "🔺"),
    ])
    with st.expander("Full statistics for all columns"):
        st.dataframe(df[["TV", "Radio", "Newspaper", "Sales"]].describe().round(2),
                     use_container_width=True)
    st.caption(f"Dataset contains {len(df)} advertising records with TV, Radio and Newspaper spending.")

# Sales Prediction Page
elif page == "Sales Prediction":
    st.write("Enter advertising budgets for each channel to predict expected sales.")
    left, right = st.columns([3, 2], gap="large")

    with left:
        section("🎛️ Budget inputs")
        col1, col2, col3 = st.columns(3)
        with col1:
            tv = st.number_input("TV Advertising Budget",
                                 min_value=0.7, max_value=296.4, value=147.0, step=1.0)
        with col2:
            radio = st.number_input("Radio Advertising Budget",
                                    min_value=0.0, max_value=49.6, value=23.3, step=0.5)
        with col3:
            newspaper = st.number_input("Newspaper Advertising Budget",
                                        min_value=0.3, max_value=114.0, value=30.5, step=1.0)

        total_budget = tv + radio + newspaper
        cards([("Total Advertising Budget", round(total_budget, 2), "TV + Radio + Newspaper")])
        clicked = st.button("🔮 Predict Sales", use_container_width=True)

    with right:
        section("🎯 Prediction")
        if clicked:
            input_data = pd.DataFrame({
                "TV": [tv],
                "Radio": [radio],
                "Newspaper": [newspaper]
            })
            prediction = model.predict(input_data)[0]
            st.markdown(
                f'<div class="result">Predicted Sales<div class="v">{prediction:.2f}</div>'
                'Random Forest estimate</div>', unsafe_allow_html=True
            )
            st.caption("This is a machine learning estimate based on the trained Random Forest model.")
        else:
            st.info("Set your budgets, then select Predict Sales.")

# Model Performance Page
elif page == "Model Performance":
    section("🎯 Best tuned Random Forest results")
    cards([
        ("Test R² Score", "98.18%", "model fit"),
        ("MAE", "0.6289", "mean absolute error"),
        ("RMSE", "0.7577", "root mean squared error"),
    ])

    section("📋 Model comparison")
    st.write("Compare different regression models using their test-set evaluation metrics.")
    st.dataframe(model_comparison.round(4), use_container_width=True, hide_index=True)

    # One compact chart per numeric metric in the report
    metrics = list(model_comparison.select_dtypes("number").columns)
    metrics.sort(key=lambda m: m != "R2 Score")
    cols = st.columns(2)
    for i, metric in enumerate(metrics):
        with cols[i % 2]:
            fig, ax = plt.subplots(figsize=(6, 2.7))
            sns.barplot(data=model_comparison, x=metric, y="Model",
                        color=GREEN if metric == "R2 Score" else ROSE, ax=ax)
            for bars in ax.containers:
                ax.bar_label(bars, fmt="%.4f", fontsize=8, color=TEXT, padding=3)
            ax.margins(x=0.18)
            label = "R² Score" if metric == "R2 Score" else metric
            ax.set_title(f"Regression Model Comparison – {label}")
            ax.set_xlabel(label)
            ax.set_ylabel("")
            show(fig)

    st.caption(
        "R² score is a measure of model fit, not prediction accuracy "
        "or a guarantee of future performance."
    )

# Feature Importance Page
elif page == "Feature Importance":
    st.write(
        "Understand how much each advertising channel "
        "contributes to the Random Forest model's predictions."
    )
    section("💡 Key findings")
    cards([
        ("📺 TV", "62.47%", "importance"),
        ("📻 Radio", "36.21%", "importance"),
        ("📰 Newspaper", "1.31%", "importance"),
    ])

    left, right = st.columns([3, 2])
    with left:
        section("📊 Importance chart")
        fig, ax = plt.subplots(figsize=(6, 2.8))
        ordered = feature_importance.sort_values("Importance")
        bars = ax.barh(ordered["Feature"], ordered["Importance"],
                       color=[CHANNEL_COLORS.get(f, GREEN) for f in ordered["Feature"]])
        ax.bar_label(bars, fmt="%.4f", fontsize=8, color=TEXT, padding=3)
        ax.margins(x=0.15)
        ax.set_title("Feature Importance – Random Forest")
        ax.set_xlabel("Importance Score")
        ax.set_ylabel("Advertising Channel")
        show(fig)
    with right:
        section("Feature importance values")
        st.dataframe(feature_importance.round(4), use_container_width=True, hide_index=True)

    st.info(
        "Feature importance measures the model's relative reliance "
        "on each feature. It does not establish causation or actual ROI."
    )

# Marketing Optimization Page
elif page == "Marketing Optimization":
    st.write("Explore model-based marketing budget allocation scenarios under a fixed total budget.")

    best_allocation = budget_scenarios.iloc[0]

    section("🏆 Best evaluated budget allocation")
    cards([
        ("📺 TV Budget", f"{best_allocation['TV']:.2f}", "allocation"),
        ("📻 Radio Budget", f"{best_allocation['Radio']:.2f}", "allocation"),
        ("📰 Newspaper Budget", f"{best_allocation['Newspaper']:.2f}", "allocation"),
        ("🎯 Predicted Sales", f"{best_allocation['Predicted_Sales']:.2f}", "model estimate"),
    ])

    section("⚖️ Current vs suggested budget")
    left, right = st.columns(2)
    with left:
        st.dataframe(budget_comparison.round(2), use_container_width=True, hide_index=True)
        cards([
            (row["Channel"], f"{row['Optimized_Budget'] - row['Current_Budget']:+.2f}",
             "suggested minus current")
            for _, row in budget_comparison.iterrows()
        ])
    with right:
        fig, ax = plt.subplots(figsize=(6, 3))
        budget_comparison.set_index("Channel")[
            ["Current_Budget", "Optimized_Budget"]
        ].plot(kind="bar", ax=ax, color=[ROSE, AMBER])
        ax.set_title("Current vs Suggested Advertising Budget")
        ax.set_ylabel("Budget Allocation")
        ax.set_xlabel("Advertising Channel")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(["Current", "Suggested"])
        show(fig)

    section("🥇 Top 10 budget allocation scenarios")
    top10 = budget_scenarios.head(10)
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(top10.round(3), use_container_width=True, hide_index=True)
    with right:
        fig, ax = plt.subplots(figsize=(5, 3.4))
        top10[["TV", "Radio", "Newspaper"]].set_axis(range(1, len(top10) + 1)).plot(
            kind="barh", stacked=True, ax=ax,
            color=list(CHANNEL_COLORS.values())
        )
        ax.invert_yaxis()
        ax.set_title("Budget mix by scenario (table order)")
        ax.set_xlabel("Budget")
        ax.set_ylabel("Scenario")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
        show(fig)

    st.warning(
        "These are model-based hypothetical estimates, not guaranteed "
        "sales outcomes or real-world ROI recommendations. "
        "The dataset contains no profit, conversion or campaign outcome data."
    )


# Footer
st.markdown("""
<div class="footer">
    <strong style="font-size: 17px; color: #7A1F3D;">
        Created with 💜 by Pratiksha Joge
    </strong>
    <br>
    Data Science & Machine Learning Enthusiast
    <br><br>
    <a href="https://github.com/pratiksha-joge-ds/Advertising_Sales_Prediction"
       target="_blank"
       style="
           color: #B83B66;
           font-weight: 700;
           text-decoration: none;
       ">
       💻 View GitHub Repository
    </a>
    <br><br>
    Advertising Sales Prediction | Data Science Portfolio Project
</div>
""", unsafe_allow_html=True)
