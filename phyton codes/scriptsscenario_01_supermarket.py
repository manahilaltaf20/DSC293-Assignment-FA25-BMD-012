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
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "01_supermarket.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "cleaned", "01_supermarket_cleaned.csv")
OUT_DIR = os.path.join(BASE_DIR, "results", "scenario_01")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)

print("==========================================================")
print("SCENARIO 1: SUPERMARKET SALES AND PROFITABILITY")
print("==========================================================")

# --- TASK A: Data Understanding and Cleaning ---
df_raw = pd.read_csv(RAW_PATH)
print(f"\n[Task A] Raw dimensions: {df_raw.shape}")
print("Data types:\n", df_raw.dtypes)
print("Missing values before cleaning:\n", df_raw.isnull().sum()[df_raw.isnull().sum() > 0])
print(f"Exact duplicates before cleaning: {df_raw.duplicated().sum()}")

df = df_raw.copy()
df = df.drop_duplicates().reset_index(drop=True)
df["Promotion"] = df["Promotion"].astype(str).str.strip().str.title()
df["Payment_Method"] = df["Payment_Method"].astype(str).str.strip().str.title()
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Median imputation for Marketing_Expenses (skewed distribution)
med_mkt = df["Marketing_Expenses"].median()
df["Marketing_Expenses"] = df["Marketing_Expenses"].fillna(med_mkt)

# Logical constraint checks
assert (df["Customers"] > 0).all(), "Customers must be > 0"
assert (df["Discounts"] <= df["Gross_Sales"]).all(), "Discounts cannot exceed Gross_Sales"
print(f"Cleaned dimensions: {df.shape} | Median Marketing_Expenses imputed: PKR {med_mkt:.2f}")

# --- TASK B: Financial Calculations ---
df["Net_Revenue"] = df["Gross_Sales"] - df["Discounts"]
df["Total_Cost"] = df["Product_Cost"] + df["Operating_Expenses"] + df["Marketing_Expenses"]
df["Profit"] = df["Net_Revenue"] - df["Total_Cost"]
df["Margin_%"] = np.where(df["Net_Revenue"] == 0, np.nan, 100 * df["Profit"] / df["Net_Revenue"])
df["Spending_Per_Customer"] = np.where(df["Customers"] == 0, np.nan, df["Net_Revenue"] / df["Customers"])

df.to_csv(CLEAN_PATH, index=False)
row0 = df.iloc[0]
print(f"\n[Task B] Worked Example ({row0['Date'].strftime('%Y-%m-%d')}):")
print(f"  Net Revenue = {row0['Gross_Sales']} - {row0['Discounts']} = PKR {row0['Net_Revenue']:.2f}")
print(f"  Total Cost  = {row0['Product_Cost']} + {row0['Operating_Expenses']} + {row0['Marketing_Expenses']} = PKR {row0['Total_Cost']:.2f}")
print(f"  Profit      = {row0['Net_Revenue']:.2f} - {row0['Total_Cost']:.2f} = PKR {row0['Profit']:.2f}")
print(f"  Margin (%)  = 100 * ({row0['Profit']:.2f} / {row0['Net_Revenue']:.2f}) = {row0['Margin_%']:.2f}%")
print(f"  Spend/Cust  = {row0['Net_Revenue']:.2f} / {row0['Customers']} = PKR {row0['Spending_Per_Customer']:.2f}")

# --- TASK C: Descriptive Statistics ---
desc_df = pd.DataFrame([
    descriptive_stats(df["Net_Revenue"], "Net Revenue (PKR)", allow_cv=True),
    descriptive_stats(df["Total_Cost"], "Total Cost (PKR)", allow_cv=True),
    descriptive_stats(df["Profit"], "Profit (PKR)", allow_cv=False),
])
desc_df.to_csv(os.path.join(OUT_DIR, "task_c_descriptive_stats.csv"), index=False)
print("\n[Task C] Descriptive Statistics:\n", desc_df.to_string(index=False))

promo_comp = df.groupby("Promotion")[["Net_Revenue", "Profit", "Margin_%"]].mean().round(2)
promo_comp.to_csv(os.path.join(OUT_DIR, "task_c_promotion_comparison.csv"))
print("\nMean Performance by Promotion:\n", promo_comp)

# --- TASK D: Exploratory Visualization ---
freq_table = grouped_freq_table(df["Profit"], bins=8)
freq_table.to_csv(os.path.join(OUT_DIR, "task_d_frequency_table.csv"), index=False)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
axes[0, 0].hist(df["Profit"], bins=10, color="#2b5c8f", edgecolor="white")
axes[0, 0].axvline(0, color="red", linestyle="--", label="Break-even (PKR 0)")
axes[0, 0].set_title("Daily Profit Distribution")
axes[0, 0].set_xlabel("Daily Profit (PKR)")
axes[0, 0].set_ylabel("Frequency (Days)")
axes[0, 0].legend()

df.boxplot(column="Profit", by="Promotion", ax=axes[0, 1], grid=False)
axes[0, 1].set_title("Profit by Promotion Status")
axes[0, 1].set_xlabel("Promotion")
axes[0, 1].set_ylabel("Daily Profit (PKR)")

promo_comp["Profit"].plot(kind="bar", ax=axes[1, 0], color=["#5c8f2b", "#d95f02"], rot=0)
axes[1, 0].set_title("Mean Daily Profit by Promotion")
axes[1, 0].set_xlabel("Promotion")
axes[1, 0].set_ylabel("Mean Profit (PKR)")

axes[1, 1].scatter(df["Customers"], df["Net_Revenue"], alpha=0.75, color="#1b9e77")
m, b = np.polyfit(df["Customers"], df["Net_Revenue"], 1)
axes[1, 1].plot(df["Customers"], m * df["Customers"] + b, color="black", linestyle="--")
axes[1, 1].set_title("Net Revenue vs. Customers")
axes[1, 1].set_xlabel("Daily Customers")
axes[1, 1].set_ylabel("Net Revenue (PKR)")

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
ax.set_title("Q-Q Plot: Daily Supermarket Profit (PKR)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task_f_qqplot.png"), dpi=300)
plt.close()

# --- TASK G: Correlation and Regression ---
corr_cols = ["Customers", "Units_Sold", "Marketing_Expenses", "Net_Revenue", "Profit"]
corr_mat = df[corr_cols].corr().round(4)
corr_mat.to_csv(os.path.join(OUT_DIR, "task_g_correlation.csv"))
reg_res = simple_linear_regression(df["Customers"], df["Net_Revenue"], x_pred=160)
print("\n[Task G] Correlation Matrix:\n", corr_mat)
print("Regression (Net_Revenue on Customers):", reg_res)

# --- TASK H: Time Series ---
df["MA_7"] = df["Net_Revenue"].rolling(window=7).mean()
forecast_h = df["MA_7"].iloc[-1]
print(f"\n[Task H] Latest 7-Day Moving Average Forecast (Net Revenue): PKR {forecast_h:.2f}")

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(df["Date"], df["Net_Revenue"], label="Daily Net Revenue", alpha=0.6)
ax.plot(df["Date"], df["MA_7"], label="7-Day Trailing MA", linewidth=2, color="darkred")
ax.set_title("Supermarket Daily Net Revenue & 7-Day Moving Average")
ax.set_xlabel("Date")
ax.set_ylabel("Net Revenue (PKR)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task_h_timeseries.png"), dpi=300)
plt.close()

# --- TASK I: What-If Analysis (+15% Operating Expenses) ---
new_opex = df["Operating_Expenses"] * 1.15
new_cost = df["Product_Cost"] + new_opex + df["Marketing_Expenses"]
new_profit = df["Net_Revenue"] - new_cost

orig_total_profit = df["Profit"].sum()
new_total_profit = new_profit.sum()
orig_agg_margin = 100 * orig_total_profit / df["Net_Revenue"].sum()
new_agg_margin = 100 * new_total_profit / df["Net_Revenue"].sum()
orig_loss_days = int((df["Profit"] < 0).sum())
new_loss_days = int((new_profit < 0).sum())

print("\n[Task I] What-If (+15% Operating Expenses):")
print(f"  Total Profit: PKR {orig_total_profit:,.2f} -> PKR {new_total_profit:,.2f} (Diff: PKR {new_total_profit - orig_total_profit:,.2f})")
print(f"  Aggregate Margin: {orig_agg_margin:.2f}% -> {new_agg_margin:.2f}%")
print(f"  Loss-Making Days: {orig_loss_days} -> {new_loss_days}")