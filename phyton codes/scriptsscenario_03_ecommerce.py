import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import descriptive_stats, anomaly_analysis, simple_linear_regression, grouped_freq_table

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "03_ecommerce.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "cleaned", "03_ecommerce_cleaned.csv")
OUT_DIR = os.path.join(BASE_DIR, "results", "scenario_03")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)

print("==========================================================")
print("SCENARIO 3: E-COMMERCE AND DIGITAL MARKETING")
print("==========================================================")

# --- TASK A: Data Understanding and Cleaning ---
df_raw = pd.read_csv(RAW_PATH)
print(f"\n[Task A] Raw dimensions: {df_raw.shape}")
print("Missing values before cleaning:\n", df_raw.isnull().sum()[df_raw.isnull().sum() > 0])
print(f"Exact duplicates before cleaning: {df_raw.duplicated().sum()}")

df = df_raw.copy().drop_duplicates().reset_index(drop=True)
df["Marketing_Platform"] = df["Marketing_Platform"].astype(str).str.strip().replace({"tiktok": "TikTok"})
df["Campaign"] = df["Campaign"].astype(str).str.strip().str.title()
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

med_op = df["Operating_Cost"].median()
df["Operating_Cost"] = df["Operating_Cost"].fillna(med_op)

assert (df["Orders_Returned"] <= df["Orders_Received"]).all(), "Returned orders cannot exceed received"
print(f"Cleaned dimensions: {df.shape} | Median Operating_Cost imputed: PKR {med_op:.2f}")

# --- TASK B: Financial Calculations ---
df["Retained_Orders"] = df["Orders_Received"] - df["Orders_Returned"]
df["Net_Revenue"] = df["Retained_Orders"] * df["Average_Order_Value"]
df["Total_Cost"] = df["Advertising_Cost"] + df["Product_Cost"] + df["Delivery_Cost"] + df["Operating_Cost"]
df["Profit"] = df["Net_Revenue"] - df["Total_Cost"]
df["Margin_%"] = np.where(df["Net_Revenue"] == 0, np.nan, 100 * df["Profit"] / df["Net_Revenue"])
df["Conversion_%"] = np.where(df["Website_Visitors"] == 0, np.nan, 100 * df["Orders_Received"] / df["Website_Visitors"])
df["Return_Rate_%"] = np.where(df["Orders_Received"] == 0, np.nan, 100 * df["Orders_Returned"] / df["Orders_Received"])
df["Ad_Cost_Per_Retained"] = np.where(df["Retained_Orders"] == 0, np.nan, df["Advertising_Cost"] / df["Retained_Orders"])

df.to_csv(CLEAN_PATH, index=False)
row0 = df.iloc[0]
print(f"\n[Task B] Worked Example ({row0['Date'].strftime('%Y-%m-%d')}):")
print(f"  Retained Orders = {row0['Orders_Received']} - {row0['Orders_Returned']} = {row0['Retained_Orders']}")
print(f"  Net Revenue     = {row0['Retained_Orders']} * {row0['Average_Order_Value']} = PKR {row0['Net_Revenue']:.2f}")
print(f"  Total Cost      = PKR {row0['Total_Cost']:.2f} | Profit = PKR {row0['Profit']:.2f} | Margin = {row0['Margin_%']:.2f}%")
print(f"  Conversion      = {row0['Conversion_%']:.2f}% | Return Rate = {row0['Return_Rate_%']:.2f}% | Ad/Retained = PKR {row0['Ad_Cost_Per_Retained']:.2f}")

# --- TASK C: Descriptive Statistics ---
desc_df = pd.DataFrame([
    descriptive_stats(df["Net_Revenue"], "Net Revenue (PKR)", allow_cv=True),
    descriptive_stats(df["Profit"], "Profit (PKR)", allow_cv=False),
    descriptive_stats(df["Return_Rate_%"], "Return Rate (%)", allow_cv=True),
])
desc_df.to_csv(os.path.join(OUT_DIR, "task_c_descriptive_stats.csv"), index=False)
print("\n[Task C] Descriptive Statistics:\n", desc_df.to_string(index=False))

plat_comp = df.groupby("Marketing_Platform")[["Profit", "Ad_Cost_Per_Retained", "Return_Rate_%"]].mean().round(2)
plat_comp.to_csv(os.path.join(OUT_DIR, "task_c_platform_comparison.csv"))
print("\nMean Performance by Marketing Platform:\n", plat_comp)

# --- TASK D: Exploratory Visualization ---
freq_table = grouped_freq_table(df["Profit"], bins=8)
freq_table.to_csv(os.path.join(OUT_DIR, "task_d_frequency_table.csv"), index=False)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
axes[0, 0].hist(df["Profit"], bins=10, color="#2b5c8f", edgecolor="white")
axes[0, 0].axvline(0, color="red", linestyle="--", label="Break-even (PKR 0)")
axes[0, 0].set_title("Daily E-Commerce Profit Distribution")
axes[0, 0].set_xlabel("Daily Profit (PKR)")
axes[0, 0].set_ylabel("Frequency (Days)")
axes[0, 0].legend()

df.boxplot(column="Profit", by="Marketing_Platform", ax=axes[0, 1], grid=False)
axes[0, 1].set_title("Profit by Marketing Platform")
axes[0, 1].set_xlabel("Marketing Platform")
axes[0, 1].set_ylabel("Daily Profit (PKR)")

plat_comp["Profit"].plot(kind="bar", ax=axes[1, 0], color=["#1b9e77", "#d95f02", "#7570b3"], rot=0)
axes[1, 0].set_title("Mean Daily Profit by Platform")
axes[1, 0].set_xlabel("Marketing Platform")
axes[1, 0].set_ylabel("Mean Profit (PKR)")

axes[1, 1].scatter(df["Website_Visitors"], df["Orders_Received"], alpha=0.75, color="#e7298a")
m, b = np.polyfit(df["Website_Visitors"], df["Orders_Received"], 1)
axes[1, 1].plot(df["Website_Visitors"], m * df["Website_Visitors"] + b, color="black", linestyle="--")
axes[1, 1].set_title("Orders Received vs. Website Visitors")
axes[1, 1].set_xlabel("Website Visitors")
axes[1, 1].set_ylabel("Orders Received")

plt.suptitle("")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task_d_visualizations.png"), dpi=300)
plt.close()

# --- TASK E: Anomalies and Ranking ---
summary_e, outliers_e, top3_e, bot3_e = anomaly_analysis(df, "Profit", "Date")
print("\n[Task E] Five-Number Summary & Fences (Profit):", summary_e)
print("IQR/Z Outliers:\n", outliers_e)
print("Top 3 Days:\n", top3_e)
print("Bottom 3 Days:\n", bot3_e)

# --- TASK F: Probability and Normal Distribution ---
emp_prob = (df["Profit"] < 0).mean()
mu_p, sd_p = df["Profit"].mean(), df["Profit"].std(ddof=1)
norm_prob = stats.norm.cdf(0, loc=mu_p, scale=sd_p)
emp_p90 = df["Profit"].quantile(0.90)
norm_p90 = stats.norm.ppf(0.90, loc=mu_p, scale=sd_p)
print(f"\n[Task F] Empirical P(Profit < 0): {emp_prob:.4f} ({(df['Profit'] < 0).sum()}/90 days)")
print(f"Normal Model P(Profit < 0): {norm_prob:.4f}")
print(f"Empirical P90: PKR {emp_p90:.2f} | Normal Model P90: PKR {norm_p90:.2f}")

fig, ax = plt.subplots(figsize=(6, 5))
stats.probplot(df["Profit"], dist="norm", plot=ax)
ax.set_title("Q-Q Plot: Daily E-Commerce Profit (PKR)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task_f_qqplot.png"), dpi=300)
plt.close()

# --- TASK G: Correlation and Regression ---
corr_cols = ["Advertising_Cost", "Website_Visitors", "Orders_Received", "Net_Revenue", "Profit"]
corr_mat = df[corr_cols].corr().round(4)
corr_mat.to_csv(os.path.join(OUT_DIR, "task_g_correlation.csv"))
reg_res = simple_linear_regression(df["Website_Visitors"], df["Orders_Received"], x_pred=2500)
print("\n[Task G] Correlation Matrix:\n", corr_mat)
print("Regression (Orders_Received on Website_Visitors):", reg_res)

# --- TASK H: Time Series ---
df["MA_7"] = df["Net_Revenue"].rolling(window=7).mean()
forecast_h = df["MA_7"].iloc[-1]
print(f"\n[Task H] Latest 7-Day MA Forecast (Retained-Order Revenue): PKR {forecast_h:.2f}")

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(df["Date"], df["Net_Revenue"], label="Daily Retained-Order Revenue", alpha=0.6)
ax.plot(df["Date"], df["MA_7"], label="7-Day Trailing MA", linewidth=2, color="darkred")
ax.set_title("E-Commerce Retained-Order Revenue & 7-Day Moving Average")
ax.set_xlabel("Date")
ax.set_ylabel("Net Revenue (PKR)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task_h_timeseries.png"), dpi=300)
plt.close()

# --- TASK I: What-If Analysis (+20% Advertising Cost) ---
new_ad_cost = df["Advertising_Cost"] * 1.20
new_total_cost = new_ad_cost + df["Product_Cost"] + df["Delivery_Cost"] + df["Operating_Cost"]
new_profit = df["Net_Revenue"] - new_total_cost

orig_total_profit = df["Profit"].sum()
new_total_profit = new_profit.sum()
orig_agg_margin = 100 * orig_total_profit / df["Net_Revenue"].sum()
new_agg_margin = 100 * new_total_profit / df["Net_Revenue"].sum()

print("\n[Task I] What-If (+20% Advertising Cost, orders/returns held fixed):")
print(f"  Total Profit: PKR {orig_total_profit:,.2f} -> PKR {new_total_profit:,.2f} (Diff: PKR {new_total_profit - orig_total_profit:,.2f})")
print(f"  Aggregate Margin: {orig_agg_margin:.2f}% -> {new_agg_margin:.2f}%")