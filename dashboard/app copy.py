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
NAVY, PANEL, TEAL, CYAN = "#081426", "#10233F", "#14B8A6", "#38D5F0"
GOLD, TEXT, MUTED = "#E5C17A", "#E8EEF7", "#9FB0C8"
CHANNEL_COLORS = {"TV": TEAL, "Radio": CYAN, "Newspaper": GOLD}

# Custom CSS
st.markdown(f"""
<style>
.stApp {{background: radial-gradient(circle at 85% 0%, #12385A 0%, {NAVY} 45%); color:{TEXT};}}
[data-testid="stHeader"] {{background: transparent;}}
.block-container {{padding-top: 2.6rem; padding-bottom: 1.5rem; max-width: 1350px;}}
h1,h2,h3,h4,p,li,label {{color:{TEXT};}}
h3 {{font-size:1.15rem !important; border-left:4px solid {GOLD}; padding-left:10px !important;}}
[data-testid="stCaptionContainer"] p {{color:{MUTED};}}
[data-testid="stSidebar"] {{background:linear-gradient(180deg,#050D1A,#0C2038); border-right:1px solid #1D3A5F;}}
[data-testid="stSidebar"] [role="radiogroup"] {{gap:6px;}}
[data-testid="stSidebar"] [role="radiogroup"] label {{width:100%; padding:9px 12px; border-radius:10px; border:1px solid transparent;}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{background:{PANEL};}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{background:linear-gradient(90deg,#0F766E,#12506B); border-color:{CYAN};}}
.hero {{padding:22px 26px; border-radius:18px; margin-bottom:14px; border:1px solid #24557A; background:linear-gradient(120deg,#0E2A4C,#0D4F5C);}}
.hero h1 {{margin:0; padding:0; font-size:2.1rem; color:#fff;}}
.hero p {{margin:4px 0 0; color:#D5E6F3;}}
.badge {{display:inline-block; margin:10px 6px 0 0; padding:3px 11px; border-radius:20px; border:1px solid {GOLD}; color:{GOLD}; font-size:.8rem;}}
.cards {{display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:12px; margin:4px 0 14px;}}
.card {{background:linear-gradient(160deg,{PANEL},#0C1D35); border:1px solid #224268; border-top:3px solid {TEAL}; border-radius:14px; padding:12px 16px;}}
.card .l {{color:{MUTED}; font-size:.82rem;}}
.card .v {{color:#fff; font-size:1.65rem; font-weight:700;}}
.card .n {{color:{GOLD}; font-size:.78rem;}}
.result {{text-align:center; padding:22px; border-radius:18px; border:1px solid {GOLD}; background:linear-gradient(135deg,#0D4F5C,#10233F);}}
.result .v {{font-size:3.2rem; font-weight:800; color:{GOLD};}}
.stButton>button {{background:linear-gradient(90deg,#0F766E,#0E7490); color:#fff; border:1px solid {CYAN}; border-radius:10px; padding:10px 20px; font-weight:700;}}
.stButton>button:hover {{border-color:{GOLD}; color:#fff;}}
.stButton>button p {{color:#fff;}}
.footer {{text-align:center; color:{MUTED}; font-size:.8rem; border-top:1px solid #224268; padding-top:12px; margin-top:22px;}}
</style>
""", unsafe_allow_html=True)

# Chart styling
sns.set_theme(style="darkgrid", rc={
    "figure.facecolor": PANEL, "axes.facecolor": PANEL, "savefig.facecolor": PANEL,
    "grid.color": "#264566", "text.color": TEXT, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
    "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "legend.facecolor": PANEL
})


# UI helpers
def cards(items):
    html = "".join(
        f'<div class="card"><div class="l">{label}</div>'
        f'<div class="v">{value}</div><div class="n">{note}</div></div>'
        for label, value, note in items
    )
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


def hero(title, subtitle, badges=()):
    tags = "".join(f'<span class="badge">{b}</span>' for b in badges)
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>{tags}</div>',
        unsafe_allow_html=True
    )


def show(fig):
    fig.tight_layout()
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
st.sidebar.markdown("## 📊 AdSales Studio")
st.sidebar.caption("Forecasting and budget optimization")

ICONS = {
    "Overview": "🏠", "Sales Prediction": "🔮", "Model Performance": "🏆",
    "Feature Importance": "📌", "Marketing Optimization": "💰"
}
page = st.sidebar.radio(
    "Select Dashboard Section",
    list(ICONS),
    format_func=lambda name: f"{ICONS[name]}  {name}"
)

st.sidebar.divider()
st.sidebar.info(
    "Advertising Sales Prediction\n\n"
    "Machine Learning Portfolio Project\n\n"
    "CodeAlpha Data Science Internship"
)

# Header
SUBTITLE = "Machine Learning Based Sales Forecasting & Marketing Budget Optimization"
if page == "Overview":
    hero(
        "📊 Advertising Sales Prediction",
        f"{SUBTITLE}<br>An end-to-end Data Science project using Regression, "
        "Random Forest and Marketing Budget Analysis.",
        ["CodeAlpha Internship", "Random Forest", "Regression", "Budget Analysis"]
    )
else:
    hero(f"{ICONS[page]} {page}", SUBTITLE)

# Overview Page
if page == "Overview":
    best = budget_scenarios.iloc[0]

    cards([
        ("🗂️ Total Records", len(df), "advertising records"),
        ("📈 Average Sales", round(df["Sales"].mean(), 2), "dataset mean"),
        ("📺 Average TV Budget", round(df["TV"].mean(), 2), "per record"),
        ("📻 Average Radio Budget", round(df["Radio"].mean(), 2), "per record"),
        ("📰 Average Newspaper Budget", round(df["Newspaper"].mean(), 2), "per record"),
    ])

    left, right = st.columns(2)
    with left:
        st.subheader("🤖 Model highlights")
        cards([
            ("Test R² Score", "98.18%", "tuned Random Forest"),
            ("MAE", "0.6289", "test set"),
            ("RMSE", "0.7577", "test set"),
        ])
    with right:
        st.subheader("💰 Best evaluated budget")
        cards([
            ("TV / Radio / News", f"{best['TV']:.0f} / {best['Radio']:.0f} / {best['Newspaper']:.0f}",
             "rounded allocation"),
            ("Predicted Sales", f"{best['Predicted_Sales']:.2f}", "hypothetical model estimate"),
        ])

    left, right = st.columns(2)
    with left:
        st.subheader("📊 Sales distribution")
        fig, ax = plt.subplots(figsize=(6, 2.9))
        sns.histplot(df["Sales"], bins=20, kde=True, color=TEAL, ax=ax)
        ax.set_title("Distribution of Advertising Sales")
        ax.set_xlabel("Sales")
        ax.set_ylabel("Frequency")
        show(fig)
    with right:
        st.subheader("📋 Dataset preview")
        st.dataframe(df.head(10), use_container_width=True, hide_index=True, height=290)

    st.subheader("📡 Advertising channel insights")
    for col, (channel, color) in zip(st.columns(3), CHANNEL_COLORS.items()):
        with col:
            fig, ax = plt.subplots(figsize=(4, 2.6))
            sns.scatterplot(data=df, x=channel, y="Sales", color=color, s=18, ax=ax)
            ax.set_title(f"{channel} budget vs Sales")
            show(fig)

    st.subheader("🧮 Key statistics")
    st.dataframe(df[["TV", "Radio", "Newspaper", "Sales"]].describe().round(2),
                 use_container_width=True)
    st.caption(
        f"Dataset contains {len(df)} advertising records "
        "with TV, Radio and Newspaper spending."
    )

# Sales Prediction Page
elif page == "Sales Prediction":
    st.write("Enter advertising budgets for each channel to predict expected sales.")
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("🎛️ Budget inputs")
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
        st.subheader("🎯 Prediction")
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
    st.subheader("🎯 Best tuned Random Forest results")
    cards([
        ("Test R² Score", "98.18%", "model fit"),
        ("MAE", "0.6289", "mean absolute error"),
        ("RMSE", "0.7577", "root mean squared error"),
    ])

    st.subheader("📋 Model comparison")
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
                        color=TEAL if metric == "R2 Score" else CYAN, ax=ax)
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
    st.subheader("💡 Key findings")
    cards([
        ("📺 TV", "62.47%", "importance"),
        ("📻 Radio", "36.21%", "importance"),
        ("📰 Newspaper", "1.31%", "importance"),
    ])

    left, right = st.columns([3, 2])
    with left:
        st.subheader("📊 Importance chart")
        fig, ax = plt.subplots(figsize=(6, 2.8))
        ordered = feature_importance.sort_values("Importance")
        bars = ax.barh(ordered["Feature"], ordered["Importance"],
                       color=[CHANNEL_COLORS.get(f, TEAL) for f in ordered["Feature"]])
        ax.bar_label(bars, fmt="%.4f", fontsize=8, color=TEXT, padding=3)
        ax.margins(x=0.15)
        ax.set_title("Feature Importance – Random Forest")
        ax.set_xlabel("Importance Score")
        ax.set_ylabel("Advertising Channel")
        show(fig)
    with right:
        st.subheader("Feature importance values")
        st.dataframe(feature_importance.round(4), use_container_width=True, hide_index=True)

    st.info(
        "Feature importance measures the model's relative reliance "
        "on each feature. It does not establish causation or actual ROI."
    )

# Marketing Optimization Page
elif page == "Marketing Optimization":
    st.write("Explore model-based marketing budget allocation scenarios under a fixed total budget.")

    best_allocation = budget_scenarios.iloc[0]

    st.subheader("🏆 Best evaluated budget allocation")
    cards([
        ("📺 TV Budget", f"{best_allocation['TV']:.2f}", "allocation"),
        ("📻 Radio Budget", f"{best_allocation['Radio']:.2f}", "allocation"),
        ("📰 Newspaper Budget", f"{best_allocation['Newspaper']:.2f}", "allocation"),
        ("🎯 Predicted Sales", f"{best_allocation['Predicted_Sales']:.2f}", "model estimate"),
    ])

    st.subheader("⚖️ Current vs suggested budget")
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
        ].plot(kind="bar", ax=ax, color=[CYAN, GOLD])
        ax.set_title("Current vs Suggested Advertising Budget")
        ax.set_ylabel("Budget Allocation")
        ax.set_xlabel("Advertising Channel")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(["Current", "Suggested"])
        show(fig)

    st.subheader("🥇 Top 10 budget allocation scenarios")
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
st.markdown(
    '<div class="footer">Advertising Sales Prediction & Marketing Budget Optimization<br>'
    'CodeAlpha Data Science Internship Project</div>',
    unsafe_allow_html=True
)
