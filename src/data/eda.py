"""Exploratory Data Analysis (EDA) figure builders and summary statistics."""

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from src.utils.config import FIGURES_DIR, SEASON_MAP, WEATHER_MAP, WEEKDAY_MAP

PALETTE = {
    "navy": "#101B2D",
    "dark_blue": "#172A45",
    "teal": "#14B8A6",
    "cyan": "#38BDF8",
    "amber": "#F59E0B",
    "slate": "#718096",
    "red": "#EF4444",
    "green": "#16A34A",
}

WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def prepare_eda_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Enrich raw dataframe with readable labels for descriptive EDA only."""
    df = raw_df.reset_index(drop=True).copy()
    df["timestamp"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"].astype(int), unit="h")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["season_label"] = df["season"].map(SEASON_MAP)
    df["weather_label"] = df["weathersit"].map(WEATHER_MAP)
    df["weekday_label"] = df["weekday"].map(WEEKDAY_MAP)
    df["day_type"] = np.where(df["weekday"].isin([0, 6]), "Weekend", "Weekday")
    df["holiday_label"] = np.where(df["holiday"] == 1, "Holiday", "Non-Holiday")
    df["year_label"] = df["yr"].map({0: "2011", 1: "2012"})
    df["year_month"] = df["timestamp"].dt.to_period("M").astype(str)
    df["temp_c"] = df["temp"] * 41.0
    df["hum_pct"] = df["hum"] * 100.0
    return df


def _style_plotly(fig: go.Figure, title: str, xaxis_title: str = "", yaxis_title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=PALETTE["navy"])),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#172033", size=12),
        margin=dict(l=40, r=20, t=55, b=40),
        hovermode="x unified",
    )
    return fig


def build_plotly_eda_figures(raw_df: pd.DataFrame) -> Dict[str, go.Figure]:
    """Build interactive Plotly EDA charts for notebooks and the Data Insights page."""
    df = prepare_eda_dataframe(raw_df)
    figs: Dict[str, go.Figure] = {}

    # 1. Daily/hourly rental demand over time (daily total + 14-day rolling average for clarity)
    daily = df.set_index("timestamp")["cnt"].resample("D").sum().reset_index()
    daily["rolling_14d"] = daily["cnt"].rolling(14, min_periods=1).mean()
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=daily["timestamp"], y=daily["cnt"], name="Daily Total", line=dict(color="rgba(56,189,248,0.45)", width=1.2)))
    fig1.add_trace(go.Scatter(x=daily["timestamp"], y=daily["rolling_14d"], name="14-Day Moving Avg", line=dict(color=PALETTE["navy"], width=2.5)))
    figs["demand_over_time"] = _style_plotly(fig1, "Daily Rental Demand Over Time (2011–2012)", "Date", "Daily Rentals")

    # 2. Average rentals by hour
    hr_avg = df.groupby("hr")["cnt"].agg(["mean", "std"]).reset_index()
    fig2 = px.bar(hr_avg, x="hr", y="mean", color_discrete_sequence=[PALETTE["teal"]])
    figs["avg_by_hour"] = _style_plotly(fig2, "Average Hourly Demand Profile", "Hour of Day (0–23)", "Average Rentals")

    # 3. Average demand by weekday
    wd_avg = df.groupby("weekday_label")["cnt"].mean().reindex(WEEKDAY_ORDER).reset_index()
    fig3 = px.bar(wd_avg, x="weekday_label", y="cnt", color_discrete_sequence=[PALETTE["dark_blue"]])
    figs["avg_by_weekday"] = _style_plotly(fig3, "Average Hourly Demand by Day of Week", "Day of Week", "Average Hourly Rentals")

    # 4. Weekday vs weekend hourly profile
    wk_hr = df.groupby(["day_type", "hr"])["cnt"].mean().reset_index()
    fig4 = px.line(
        wk_hr,
        x="hr",
        y="cnt",
        color="day_type",
        markers=True,
        color_discrete_map={"Weekday": PALETTE["navy"], "Weekend": PALETTE["teal"]},
    )
    figs["weekday_vs_weekend"] = _style_plotly(fig4, "Weekday vs. Weekend Hourly Demand Profile", "Hour of Day", "Average Rentals")

    # 5. Seasonal demand
    seas_avg = df.groupby("season_label")["cnt"].mean().reindex(["Spring", "Summer", "Fall", "Winter"]).reset_index()
    fig5 = px.bar(seas_avg, x="season_label", y="cnt", color_discrete_sequence=[PALETTE["cyan"]])
    figs["seasonal_demand"] = _style_plotly(fig5, "Average Hourly Demand by Season", "Season", "Average Rentals")

    # 6. Holiday vs non-holiday
    hol_hr = df.groupby(["holiday_label", "hr"])["cnt"].mean().reset_index()
    fig6 = px.line(
        hol_hr,
        x="hr",
        y="cnt",
        color="holiday_label",
        markers=True,
        color_discrete_map={"Non-Holiday": PALETTE["navy"], "Holiday": PALETTE["amber"]},
    )
    figs["holiday_vs_nonholiday"] = _style_plotly(fig6, "Holiday vs. Non-Holiday Hourly Profile", "Hour of Day", "Average Rentals")

    # 7. Weather condition vs demand (descriptive historical analysis only)
    wx_avg = df.groupby("weather_label")["cnt"].agg(["mean", "count"]).reset_index().sort_values("mean", ascending=False)
    fig7 = px.bar(wx_avg, x="weather_label", y="mean", color_discrete_sequence=[PALETTE["amber"]])
    figs["weather_vs_demand"] = _style_plotly(fig7, "Historical Demand by Weather Condition (Descriptive Only)", "Weather Condition", "Average Rentals")

    # 8. Temperature vs demand (binned average + scatter sample)
    df["temp_bin"] = pd.cut(df["temp_c"], bins=12)
    temp_trend = df.groupby("temp_bin", observed=False).agg(temp_mid=("temp_c", "mean"), cnt=("cnt", "mean")).dropna().reset_index()
    fig8 = px.line(temp_trend, x="temp_mid", y="cnt", markers=True, color_discrete_sequence=[PALETTE["teal"]])
    figs["temp_vs_demand"] = _style_plotly(fig8, "Average Hourly Demand vs. Temperature (°C)", "Temperature (°C)", "Average Rentals")

    # 9. Humidity vs demand
    df["hum_bin"] = pd.cut(df["hum_pct"], bins=10)
    hum_trend = df.groupby("hum_bin", observed=False).agg(hum_mid=("hum_pct", "mean"), cnt=("cnt", "mean")).dropna().reset_index()
    fig9 = px.line(hum_trend, x="hum_mid", y="cnt", markers=True, color_discrete_sequence=[PALETTE["dark_blue"]])
    figs["hum_vs_demand"] = _style_plotly(fig9, "Average Hourly Demand vs. Relative Humidity (%)", "Relative Humidity (%)", "Average Rentals")

    # 10. Hourly demand distribution
    fig10 = px.histogram(df, x="cnt", nbins=50, color_discrete_sequence=[PALETTE["teal"]])
    figs["demand_distribution"] = _style_plotly(fig10, "Distribution of Hourly Rental Counts", "Hourly Rentals (cnt)", "Frequency (Hours)")

    # 11. Monthly demand trends
    mo = df.groupby(["year_label", "mnth"])["cnt"].mean().reset_index()
    fig11 = px.line(
        mo,
        x="mnth",
        y="cnt",
        color="year_label",
        markers=True,
        color_discrete_map={"2011": PALETTE["slate"], "2012": PALETTE["teal"]},
    )
    figs["monthly_trends"] = _style_plotly(fig11, "Monthly Average Hourly Demand (2011 vs. 2012)", "Month", "Average Hourly Rentals")

    # 12. Correlation heatmap
    corr_cols = ["hr", "weekday", "workingday", "holiday", "mnth", "season", "yr", "temp", "hum", "windspeed", "cnt"]
    corr = df[corr_cols].corr(numeric_only=True).round(2)
    fig12 = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="Teal",
        aspect="auto",
    )
    figs["correlation_heatmap"] = _style_plotly(fig12, "Feature Correlation Matrix (Historical Dataset)", "", "")
    figs["correlation_heatmap"].update_layout(hovermode="closest")

    return figs


def generate_and_save_eda_figures(raw_df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> Dict[str, Path]:
    """Generate and save all 12 static publication-quality PNG EDA plots to results/figures/."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = prepare_eda_dataframe(raw_df)
    sns.set_theme(style="whitegrid", font_scale=1.0)
    saved: Dict[str, Path] = {}

    def _save(name: str, fig: plt.Figure) -> None:
        path = output_dir / f"{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved[name] = path

    # 1. Hourly / daily demand over time
    daily = df.set_index("timestamp")["cnt"].resample("D").sum()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily.index, daily.values, color=PALETTE["cyan"], alpha=0.45, linewidth=1.0, label="Daily Total")
    ax.plot(daily.index, daily.rolling(14, min_periods=1).mean(), color=PALETTE["navy"], linewidth=2.2, label="14-Day Moving Avg")
    ax.set_title("1. Daily Bike Rental Demand Over Time (2011–2012)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Rentals")
    ax.legend()
    _save("01_demand_over_time", fig)

    # 2. Average rentals by hour
    fig, ax = plt.subplots(figsize=(9, 4))
    hr_avg = df.groupby("hr")["cnt"].mean()
    ax.bar(hr_avg.index, hr_avg.values, color=PALETTE["teal"])
    ax.set_title("2. Average Rentals by Hour of Day")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Rentals")
    ax.set_xticks(range(0, 24))
    _save("02_avg_by_hour", fig)

    # 3. Average demand by weekday
    fig, ax = plt.subplots(figsize=(9, 4))
    wd_avg = df.groupby("weekday_label")["cnt"].mean().reindex(WEEKDAY_ORDER)
    ax.bar(wd_avg.index, wd_avg.values, color=PALETTE["dark_blue"])
    ax.set_title("3. Average Hourly Rentals by Day of Week")
    ax.set_ylabel("Average Hourly Rentals")
    plt.xticks(rotation=20)
    _save("03_avg_by_weekday", fig)

    # 4. Weekday vs weekend
    fig, ax = plt.subplots(figsize=(9, 4))
    for label, color in [("Weekday", PALETTE["navy"]), ("Weekend", PALETTE["teal"])]:
        sub = df[df["day_type"] == label].groupby("hr")["cnt"].mean()
        ax.plot(sub.index, sub.values, marker="o", linewidth=2, color=color, label=label)
    ax.set_title("4. Weekday vs. Weekend Hourly Demand Profile")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Rentals")
    ax.set_xticks(range(0, 24))
    ax.legend()
    _save("04_weekday_vs_weekend", fig)

    # 5. Seasonal demand
    fig, ax = plt.subplots(figsize=(8, 4))
    seas = df.groupby("season_label")["cnt"].mean().reindex(["Spring", "Summer", "Fall", "Winter"])
    ax.bar(seas.index, seas.values, color=PALETTE["cyan"])
    ax.set_title("5. Average Hourly Demand by Season")
    ax.set_ylabel("Average Rentals")
    _save("05_seasonal_demand", fig)

    # 6. Holiday vs non-holiday
    fig, ax = plt.subplots(figsize=(9, 4))
    for label, color in [("Non-Holiday", PALETTE["navy"]), ("Holiday", PALETTE["amber"])]:
        sub = df[df["holiday_label"] == label].groupby("hr")["cnt"].mean()
        ax.plot(sub.index, sub.values, marker="o", linewidth=2, color=color, label=label)
    ax.set_title("6. Holiday vs. Non-Holiday Demand Profile")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Rentals")
    ax.set_xticks(range(0, 24))
    ax.legend()
    _save("06_holiday_vs_nonholiday", fig)

    # 7. Weather condition vs demand
    fig, ax = plt.subplots(figsize=(9, 4))
    wx = df.groupby("weather_label")["cnt"].mean().sort_values(ascending=False)
    ax.bar(wx.index, wx.values, color=PALETTE["amber"])
    ax.set_title("7. Historical Demand by Weather Condition (Descriptive Only)")
    ax.set_ylabel("Average Rentals")
    plt.xticks(rotation=15)
    _save("07_weather_vs_demand", fig)

    # 8. Temperature vs demand
    fig, ax = plt.subplots(figsize=(9, 4))
    df["temp_bin"] = pd.cut(df["temp_c"], bins=12)
    t_trend = df.groupby("temp_bin", observed=False).agg(t=("temp_c", "mean"), cnt=("cnt", "mean")).dropna()
    ax.plot(t_trend["t"], t_trend["cnt"], marker="o", color=PALETTE["teal"], linewidth=2.2)
    ax.set_title("8. Temperature vs. Average Hourly Demand")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Average Rentals")
    _save("08_temperature_vs_demand", fig)

    # 9. Humidity vs demand
    fig, ax = plt.subplots(figsize=(9, 4))
    df["hum_bin"] = pd.cut(df["hum_pct"], bins=10)
    h_trend = df.groupby("hum_bin", observed=False).agg(h=("hum_pct", "mean"), cnt=("cnt", "mean")).dropna()
    ax.plot(h_trend["h"], h_trend["cnt"], marker="o", color=PALETTE["dark_blue"], linewidth=2.2)
    ax.set_title("9. Relative Humidity vs. Average Hourly Demand")
    ax.set_xlabel("Relative Humidity (%)")
    ax.set_ylabel("Average Rentals")
    _save("09_humidity_vs_demand", fig)

    # 10. Hourly demand distribution
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(df["cnt"], bins=45, kde=True, color=PALETTE["teal"], ax=ax)
    ax.set_title("10. Distribution of Hourly Rental Counts")
    ax.set_xlabel("Hourly Rentals (cnt)")
    ax.set_ylabel("Hours")
    _save("10_demand_distribution", fig)

    # 11. Monthly demand trends
    fig, ax = plt.subplots(figsize=(9, 4))
    for yr_label, color in [("2011", PALETTE["slate"]), ("2012", PALETTE["teal"])]:
        sub = df[df["year_label"] == yr_label].groupby("mnth")["cnt"].mean()
        ax.plot(sub.index, sub.values, marker="o", linewidth=2, color=color, label=yr_label)
    ax.set_title("11. Monthly Average Hourly Demand (2011 vs. 2012)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Hourly Rentals")
    ax.set_xticks(range(1, 13))
    ax.legend()
    _save("11_monthly_trends", fig)

    # 12. Correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 7))
    corr_cols = ["hr", "weekday", "workingday", "holiday", "mnth", "season", "yr", "temp", "hum", "windspeed", "cnt"]
    corr = df[corr_cols].corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGnBu", center=0, ax=ax)
    ax.set_title("12. Correlation Heatmap (Historical Features & Target)")
    _save("12_correlation_heatmap", fig)

    return saved
