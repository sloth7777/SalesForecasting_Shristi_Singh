import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Sales Forecasting Dashboard", page_icon="📈", layout="wide")
st.title("📈 Intelligent Sales Forecasting Dashboard")
st.write("Sales Forecasting, Anomaly Detection and Product Demand Segmentation")

# ---------------------------------------------------------------------------
# Data loading (cached so it only runs once per session)
# ---------------------------------------------------------------------------
@st.cache_data
def load_raw_data():
    data = pd.read_csv("train.csv")
    data["Order Date"] = pd.to_datetime(data["Order Date"], dayfirst=True)
    data["Ship Date"] = pd.to_datetime(data["Ship Date"], dayfirst=True)
    return data


@st.cache_data
def load_precomputed():
    """Load the CSVs produced by data_prep.py"""
    monthly = pd.read_csv("monthly_sales.csv", parse_dates=["Month"])
    weekly = pd.read_csv("weekly_sales.csv", parse_dates=["Week Start"])
    anomalies = pd.read_csv("anomaly_results.csv", parse_dates=["Week Start"])
    clusters = pd.read_csv("cluster_results.csv")
    try:
        comparison = pd.read_csv("model_comparison.csv")
    except FileNotFoundError:
        comparison = None
    return monthly, weekly, anomalies, clusters, comparison


df = load_raw_data()
monthly_sales, weekly_sales, anomaly_results, cluster_results, model_comparison = load_precomputed()

page = st.sidebar.radio(
    "Navigation",
    ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Demand Segments"],
)

# 
# PAGE 1 — Sales Overview

if page == "Sales Overview":
    st.header("📊 Sales Overview Dashboard")

    yearly_sales = df.groupby(df["Order Date"].dt.year)["Sales"].sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    yearly_sales.plot(kind="bar", ax=ax)
    ax.set_xlabel("Year")
    ax.set_ylabel("Sales")
    ax.set_title("Total Sales by Year")
    st.pyplot(fig)

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        region = st.selectbox("Select Region", ["All"] + sorted(df["Region"].unique().tolist()))
    with col2:
        category = st.selectbox("Select Category", ["All"] + sorted(df["Category"].unique().tolist()))

    filtered_df = df.copy()
    if region != "All":
        filtered_df = filtered_df[filtered_df["Region"] == region]
    if category != "All":
        filtered_df = filtered_df[filtered_df["Category"] == category]

    st.subheader("Filtered Data")
    st.dataframe(filtered_df.head())


# PAGE 2 — Forecast Explorer
elif page == "Forecast Explorer":
    st.header("📈 Forecast Explorer")

    forecast_by = st.selectbox("Forecast By", ["Category", "Region"])

    if forecast_by == "Category":
        selected = st.selectbox("Select Category", sorted(df["Category"].unique()))
        filtered_df = df[df["Category"] == selected]
    else:
        selected = st.selectbox("Select Region", sorted(df["Region"].unique()))
        filtered_df = df[df["Region"] == selected]

    horizon = st.slider("Forecast Horizon (Months)", min_value=1, max_value=3, value=3)

    # --- XGBoost forecasting helpers (live, since these depend on the
    #     dropdown selection and can't be precomputed for every combination) ---
    def create_features(data):
        fdf = data.copy()
        fdf["Lag_1"] = fdf["Total Sales"].shift(1)
        fdf["Lag_2"] = fdf["Total Sales"].shift(2)
        fdf["Lag_3"] = fdf["Total Sales"].shift(3)
        fdf["Rolling_Mean_3"] = fdf["Total Sales"].shift(1).rolling(3).mean()
        fdf["Month_Num"] = fdf.index.month
        fdf["Quarter"] = fdf.index.quarter
        fdf["Season"] = np.select(
            [fdf.index.month.isin([12, 1, 2]), fdf.index.month.isin([3, 4, 5]),
             fdf.index.month.isin([6, 7, 8])],
            [0, 1, 2], default=3,
        )
        return fdf

    xgb_feature_cols = ["Lag_1", "Lag_2", "Lag_3", "Rolling_Mean_3", "Month_Num", "Quarter", "Season"]

    def future_xgb_forecast(model, full_series, months):
        history = full_series.copy()
        forecasts = []
        for _ in range(months):
            next_date = history.index[-1] + pd.offsets.MonthEnd(1)
            lag_1 = history["Total Sales"].iloc[-1]
            lag_2 = history["Total Sales"].iloc[-2]
            lag_3 = history["Total Sales"].iloc[-3]
            rolling_mean = history["Total Sales"].iloc[-3:].mean()
            month, quarter = next_date.month, next_date.quarter
            season = 0 if month in [12, 1, 2] else 1 if month in [3, 4, 5] else 2 if month in [6, 7, 8] else 3
            future_row = pd.DataFrame([{
                "Lag_1": lag_1, "Lag_2": lag_2, "Lag_3": lag_3, "Rolling_Mean_3": rolling_mean,
                "Month_Num": month, "Quarter": quarter, "Season": season,
            }])
            pred = model.predict(future_row)[0]
            forecasts.append(pred)
            history.loc[next_date, "Total Sales"] = pred
        return pd.Series(forecasts, index=history.index[-months:])

    def xgb_forecast_with_metrics(data, months):
        sub_ts = (
            data.groupby(pd.Grouper(key="Order Date", freq="ME"))["Sales"]
            .sum().to_frame(name="Total Sales")
        )
        sub_ts.index = sub_ts.index.to_period("M").to_timestamp()
        feats = create_features(sub_ts).dropna()

        if len(feats) < 6:
            model = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                  objective="reg:squarederror", random_state=42)
            model.fit(feats[xgb_feature_cols], feats["Total Sales"])
            forecast = future_xgb_forecast(model, sub_ts[["Total Sales"]], months)
            return forecast, None, None

        ftr, fte = feats.iloc[:-3], feats.iloc[-3:]
        eval_model = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                   objective="reg:squarederror", random_state=42)
        eval_model.fit(ftr[xgb_feature_cols], ftr["Total Sales"])
        test_pred = eval_model.predict(fte[xgb_feature_cols])
        mae = mean_absolute_error(fte["Total Sales"], test_pred)
        rmse = np.sqrt(mean_squared_error(fte["Total Sales"], test_pred))

        final_model = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                    objective="reg:squarederror", random_state=42)
        final_model.fit(feats[xgb_feature_cols], feats["Total Sales"])
        forecast = future_xgb_forecast(final_model, sub_ts[["Total Sales"]], months)
        return forecast, mae, rmse

    st.write("Generating Forecast...")
    with st.spinner("Training model and forecasting..."):
        forecast, xgb_mae, xgb_rmse = xgb_forecast_with_metrics(filtered_df, months=horizon)
    st.success("Forecast Generated!")

    monthly_sub = (
        filtered_df.groupby(pd.Grouper(key="Order Date", freq="ME"))["Sales"].sum()
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly_sub.index, monthly_sub.values, label="Historical Sales", marker="o")
    ax.plot(forecast.index, forecast.values, marker="o", linewidth=3, label="Forecast")
    ax.legend()
    ax.set_title(f"{selected} Forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    st.pyplot(fig)

    st.subheader("Model Performance")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("MAE", f"{xgb_mae:.2f}" if xgb_mae is not None else "N/A (too little history)")
    with col2:
        st.metric("RMSE", f"{xgb_rmse:.2f}" if xgb_rmse is not None else "N/A (too little history)")

    st.subheader("Forecast Values")
    st.dataframe(forecast.rename("Forecast Sales"))

    if model_comparison is not None:
        with st.expander("How does XGBoost compare to other models? (full-dataset benchmark)"):
            st.dataframe(model_comparison)


# PAGE 3 — Anomaly Report
elif page == "Anomaly Report":
    st.header("🚨 Sales Anomaly Report")

    weekly_ts = anomaly_results.copy()
    anomaly_points = weekly_ts[weekly_ts["Anomaly"]]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(weekly_ts["Week Start"], weekly_ts["Total Sales"], label="Weekly Sales")
    ax.scatter(
        anomaly_points["Week Start"], anomaly_points["Total Sales"],
        color="red", s=80, label="Anomaly", zorder=3,
    )
    ax.legend()
    ax.set_xlabel("Week")
    ax.set_ylabel("Sales")
    ax.set_title("Weekly Sales with Detected Anomalies")
    st.pyplot(fig)

    st.subheader("Detected Anomalies")
    st.dataframe(
        anomaly_points[["Week Start", "Total Sales", "Anomaly_Method"]]
        .sort_values("Week Start")
        .reset_index(drop=True)
    )


# PAGE 4 — Demand Segments
elif page == "Demand Segments":
    st.header("📦 Product Demand Segments")

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        cluster_results["PCA_1"], cluster_results["PCA_2"],
        c=cluster_results["Cluster"], cmap="tab10", s=100,
    )
    for _, row in cluster_results.iterrows():
        ax.annotate(row["Sub-Category"], (row["PCA_1"], row["PCA_2"]),
                    xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title("Product Demand Clusters")
    st.pyplot(fig)

    st.subheader("Sub-Categories by Demand Cluster")
    st.dataframe(
        cluster_results[["Sub-Category", "Cluster", "Demand_Segment",
                          "Total_Sales", "Average_Order_Value", "YoY_Growth_Rate",
                          "Monthly_Sales_Volatility"]]
        .sort_values(["Cluster", "Sub-Category"])
        .reset_index(drop=True)
    )