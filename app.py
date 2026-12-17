import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------
# Page Config & Custom CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="Customer Intelligence & CLV Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #9ca3af;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
        border: 1px solid #374151;
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        color: #f9fafb;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #9ca3af;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #f9fafb;
    }
    .action-box {
        background-color: #1e293b;
        border-left: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-top: 1rem;
    }
    .segment-badge {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.95rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Constants & Mappings
# ---------------------------------------------------------
SEGMENT_MAP = {
    2: "Champions (VIP)",
    1: "Potential Loyalists",
    3: "At Risk",
    0: "Lost / Hibernating"
}

SEGMENT_COLORS = {
    "Champions (VIP)": "#10b981",
    "Potential Loyalists": "#3b82f6",
    "At Risk": "#f59e0b",
    "Lost / Hibernating": "#ef4444"
}

SEGMENT_ACTIONS = {
    "Champions (VIP)": (
        "VIP Retention & Upsell",
        "Is customer ko early product access, exclusive loyalty perks, aur referral bonuses offer karein. Inke liye personalized premium bundles sabse behtar kaam karte hain."
    ),
    "Potential Loyalists": (
        "Nurture to VIP",
        "Ye recently active hue hain. Inhein personalized product recommendations, 'spend X get Y off' offers, aur membership trial de kar frequent buyers banayein."
    ),
    "At Risk": (
        "Urgent Win-Back Campaign",
        "Ye pehle achay buyers thay lekin ab inactive ho rahe hain. Inhein 'We Miss You' email ke saath time-limited discount coupon aur feedback survey bhejein."
    ),
    "Lost / Hibernating": (
        "Low-Cost Re-engagement",
        "In par heavy ad budget spend na karein. Sirf automated seasonal sale alerts ya clearance emails bhejein taake cost kam rahe."
    )
}

CURRENCY_RATES = {
    "GBP (£)": {"symbol": "£", "rate": 1.0},
    "USD ($)": {"symbol": "$", "rate": 1.27},
    "PKR (Rs.)": {"symbol": "Rs. ", "rate": 355.0}
}

# ---------------------------------------------------------
# Load Models & Data (Cached)
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    kmeans = joblib.load("kmeans_rfm_model.pkl")
    scaler = joblib.load("rfm_scaler.pkl")
    clf_model = joblib.load("churn_clf_model.pkl")
    reg_model = joblib.load("spend_reg_model.pkl")
    df_seg = pd.read_csv("customer_segments.csv")
    return kmeans, scaler, clf_model, reg_model, df_seg

try:
    kmeans, scaler, clf_model, reg_model, df_seg = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Required file missing: `{e.filename}`. Make sure all 5 files (`kmeans_rfm_model.pkl`, `rfm_scaler.pkl`, `customer_segments.csv`, `churn_clf_model.pkl`, `spend_reg_model.pkl`) are in the same folder as `app.py`.")
    st.stop()

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 📊 Portfolio Project")
    st.markdown("**Customer Intelligence & 90-Day CLV Engine**")
    st.caption("Built on Online Retail II UCI Dataset (UK-based)")

    selected_currency = st.selectbox(
        "Display Currency",
        list(CURRENCY_RATES.keys()),
        index=0,
        help="Original dataset is in GBP (£). Conversion uses approximate exchange rates."
    )
    curr_symbol = CURRENCY_RATES[selected_currency]["symbol"]
    curr_rate = CURRENCY_RATES[selected_currency]["rate"]

    st.markdown("---")
    st.markdown("### Model Performance")
    st.markdown(f"""
    * **K-Means Clustering (`k=4`)**
      * Silhouette Score: `0.3650`
    * **Stage 1: Purchase Classifier**
      * Accuracy: `74.3%`
      * ROC-AUC: `0.8112`
    * **Stage 2: Spend Regressor**
      * R² (Log Scale): `0.3677`
      * Active Buyers MAE: `{curr_symbol}{418.72 * curr_rate:,.2f}`
    """)
    st.markdown("---")
    st.caption("Tip: Switch to the **Live Predictor** tab to simulate any customer profile.")

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown('<div class="main-title">Customer Intelligence & CLV Studio</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">End-to-end RFM Segmentation, 90-Day Purchase Probability & Expected Spend Prediction</div>',
    unsafe_allow_html=True
)

tab1, tab2 = st.tabs(["📈 Analytics Dashboard", "🔮 Live Customer Predictor"])

# =========================================================
# TAB 1: ANALYTICS DASHBOARD
# =========================================================
with tab1:
    total_customers = len(df_seg)
    total_revenue = df_seg["Monetary"].sum() * curr_rate
    avg_order_freq = df_seg["Frequency"].mean()
    vip_share = (df_seg[df_seg["Segment"] == "Champions (VIP)"]["Monetary"].sum() / df_seg["Monetary"].sum()) * 100

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Total Customers</div><div class="metric-value">{total_customers:,}</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Total Revenue</div><div class="metric-value">{curr_symbol}{total_revenue:,.0f}</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Avg. Orders / Customer</div><div class="metric-value">{avg_order_freq:.1f}</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">VIP Revenue Share</div><div class="metric-value">{vip_share:.1f}%</div></div>', unsafe_allow_html=True)

    st.markdown("")

    # Row 1: Charts
    col_left, col_right = st.columns(2)

    seg_summary = df_seg.groupby("Segment").agg(
        Customers=("Customer ID", "count"),
        Revenue=("Monetary", "sum"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean")
    ).reset_index()

    seg_summary["Revenue_Display"] = seg_summary["Revenue"] * curr_rate
    seg_summary["Avg_Monetary_Display"] = seg_summary["Avg_Monetary"] * curr_rate

    with col_left:
        fig_count = px.bar(
            seg_summary.sort_values("Customers", ascending=False),
            x="Segment",
            y="Customers",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            text="Customers",
            title="Customer Count by Segment"
        )
        fig_count.update_traces(textposition="outside")
        fig_count.update_layout(showlegend=False, xaxis_title="", yaxis_title="Customers", height=380)
        st.plotly_chart(fig_count, use_container_width=True)

    with col_right:
        fig_rev = px.pie(
            seg_summary,
            names="Segment",
            values="Revenue_Display",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            hole=0.48,
            title=f"Revenue Share by Segment ({selected_currency})"
        )
        fig_rev.update_traces(textinfo="percent+label")
        fig_rev.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_rev, use_container_width=True)

    # Row 2: RFM Scatter
    st.markdown("### RFM Behavioral Map")
    sample_df = df_seg.sample(min(2000, len(df_seg)), random_state=42).copy()
    sample_df["Monetary_Display"] = sample_df["Monetary"] * curr_rate
    fig_scatter = px.scatter(
        sample_df,
        x="Recency",
        y="Frequency",
        size="Monetary_Display",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        hover_data=["Customer ID", "Monetary_Display"],
        log_y=True,
        opacity=0.7,
        title="Recency vs Frequency (Bubble Size = Monetary Spend)"
    )
    fig_scatter.update_layout(height=420, xaxis_title="Recency (Days Since Last Order)", yaxis_title="Frequency (Orders, log scale)")
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Segment Profile Table
    st.markdown("### Segment Summary Table")
    display_summary = seg_summary[["Segment", "Customers", "Revenue_Display", "Avg_Recency", "Avg_Frequency", "Avg_Monetary_Display"]].copy()
    display_summary.columns = ["Segment", "Customers", "Revenue", "Avg_Recency", "Avg_Frequency", "Avg_Monetary"]
    display_summary["Revenue"] = display_summary["Revenue"].map(lambda v: f"{curr_symbol}{v:,.2f}")
    display_summary["Avg_Recency"] = display_summary["Avg_Recency"].map("{:.1f} days".format)
    display_summary["Avg_Frequency"] = display_summary["Avg_Frequency"].map("{:.1f}".format)
    display_summary["Avg_Monetary"] = display_summary["Avg_Monetary"].map(lambda v: f"{curr_symbol}{v:,.2f}")
    st.dataframe(display_summary, use_container_width=True, hide_index=True)

# =========================================================
# TAB 2: LIVE CUSTOMER PREDICTOR
# =========================================================
with tab2:
    st.markdown("### Simulate a Customer Profile")
    st.caption(f"Enter customer history metrics below (Monetary in {selected_currency}). Models automatically evaluate in GBP under the hood.")

    in_col1, in_col2 = st.columns(2)
    with in_col1:
        recency = st.slider("Recency (Days since last purchase)", min_value=0, max_value=730, value=25, step=1)
        tenure = st.slider("Tenure (Days since first purchase)", min_value=1, max_value=750, value=240, step=1)
    with in_col2:
        frequency = st.number_input("Frequency (Total unique orders)", min_value=1, max_value=500, value=6, step=1)
        monetary_input = st.number_input(
            f"Monetary (Total historical spend in {selected_currency})",
            min_value=1.0,
            max_value=float(500000.0 * curr_rate),
            value=round(2200.0 * curr_rate, 2),
            step=round(50.0 * curr_rate, 2)
        )

    # Convert input back to GBP for ML models
    monetary_gbp = monetary_input / curr_rate

    # Ensure tenure >= recency logically
    if tenure < recency:
        st.warning("Note: Tenure should normally be greater than or equal to Recency. Auto-adjusting Tenure for calculation.")
        tenure_calc = max(recency, 1)
    else:
        tenure_calc = tenure

    avg_order_value = monetary_gbp / frequency
    purchase_rate = frequency / tenure_calc

    if st.button("🚀 Analyze Customer", type="primary", use_container_width=True):
        # 1. K-Means Segment Prediction
        rfm_input = pd.DataFrame([[recency, frequency, monetary_gbp]], columns=["Recency", "Frequency", "Monetary"])
        rfm_log_input = np.log1p(rfm_input)
        rfm_scaled_input = scaler.transform(rfm_log_input)
        cluster_id = int(kmeans.predict(rfm_scaled_input)[0])
        segment_name = SEGMENT_MAP.get(cluster_id, f"Cluster {cluster_id}")
        seg_color = SEGMENT_COLORS.get(segment_name, "#6366f1")

        # 2. Stage 1 & 2 Features
        ml_input = pd.DataFrame(
            [[recency, tenure_calc, frequency, monetary_gbp, avg_order_value, purchase_rate]],
            columns=["Recency", "Tenure", "Frequency", "Monetary", "AvgOrderValue", "Purchase_Rate"]
        )

        # Stage 1: Probability
        buy_prob = float(clf_model.predict_proba(ml_input)[0][1])

        # Stage 2: Expected Spend (if they buy)
        pred_spend_log = float(reg_model.predict(ml_input)[0])
        expected_spend_gbp = max(0.0, float(np.expm1(pred_spend_log)))

        # Combined Expected 90d Value
        expected_90d_gbp = buy_prob * expected_spend_gbp

        st.markdown("---")
        st.markdown(
            f'<span class="segment-badge" style="background-color:{seg_color}22; color:{seg_color}; border:1px solid {seg_color};">{segment_name}</span>',
            unsafe_allow_html=True
        )

        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(f'<div class="metric-card"><div class="metric-label">90-Day Return Probability</div><div class="metric-value">{buy_prob * 100:.1f}%</div></div>', unsafe_allow_html=True)
        with r2:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Expected Spend (If Active)</div><div class="metric-value">{curr_symbol}{expected_spend_gbp * curr_rate:,.2f}</div></div>', unsafe_allow_html=True)
        with r3:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Risk-Adjusted 90d CLV</div><div class="metric-value">{curr_symbol}{expected_90d_gbp * curr_rate:,.2f}</div></div>', unsafe_allow_html=True)

        # Probability Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=buy_prob * 100,
            number={"suffix": "%"},
            title={"text": "Likelihood to Purchase in Next 90 Days"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": seg_color},
                "steps": [
                    {"range": [0, 40], "color": "#374151"},
                    {"range": [40, 70], "color": "#4b5563"},
                    {"range": [70, 100], "color": "#6b7280"}
                ]
            }
        ))
        fig_gauge.update_layout(height=280, margin=dict(t=50, b=10, l=20, r=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Recommended Action
        action_title, action_desc = SEGMENT_ACTIONS[segment_name]
        st.markdown(f"""
        <div class="action-box">
            <strong>Recommended Strategy — {action_title}</strong><br>
            {action_desc}
        </div>
        """, unsafe_allow_html=True)

        with st.expander("View Engineered Features Sent to ML Models (in GBP)"):
            st.dataframe(ml_input.round(4), use_container_width=True, hide_index=True)
