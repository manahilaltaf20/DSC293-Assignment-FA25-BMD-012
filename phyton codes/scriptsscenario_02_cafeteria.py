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
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "02_cafeteria.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "cleaned", "02_cafeteria_cleaned.csv")
OUT_DIR = os.path.join(BASE_DIR, "results", "scenario_02")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)

print("==========================================================")
print("SCENARIO 2: UNIVERSITY CAFETERIA FINANCIAL PERFORMANCE")
print("==========================================================")

# --- TASK A: Data Understanding and Cleaning ---
df_raw = pd.read_csv(RAW_PATH)
print(f"\n[Task A] Raw dimensions: {df_raw.shape}")
print("Missing values before cleaning:\n", df_raw.isnull().sum()[df_raw.isnull().sum() > 0])
print(f"Exact duplicates before cleaning: {df_raw.duplicated().sum()}")

df = df_raw.copy().drop_duplicates().reset_index(drop=True)
df["Academic_Activity"] = df["Academic_Activity"].astype(str).str.strip().str.title()
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

med_util = df["Utility_Cost"].median()
df["Utility_Cost"] = df["Utility_Cost"].fillna(med_util)

assert (df["Meals_Sold"] <= df["Meals_Prepared"]).all(), "Meals sold cannot exceed meals prepared"
print(f"Cleaned dimensions: {df.shape} | Median Utility_Cost imputed: PKR {med_util:.2f}")

# --- TASK B: Financial Calculations ---
df["Customers"] = df["Student_Customers"] + df["Staff_Customers"]
df["Revenue"] = df["Meals_Sold"] * df["Average_Meal_Price"]
df["Cost"] = df["Ingredient_Cost"] + df["Staff_Cost"] + df["Utility_Cost"]
df["Profit"] = df["Revenue"] - df["Cost"]
df["Margin_%"] = np.where(df["Revenue"] == 0, np.nan, 100 * df["Profit"] / df["Revenue"])
df["Waste_Rate_%"] = np.where(df["Meals_Prepared"] == 0, np.nan, 100 * (df["Meals_Prepared"] - df["Meals_Sold"]) / df["Meals_Prepared"])

df.to_csv(CLEAN_PATH, index=False)
row0 = df.iloc[0]
print(f"\n[Task B] Worked Example ({row0['Date'].strftime('%Y-%m-%d')}):")
print(f"  Customers = {row0['Student_Customers']} + {row0['Staff_Customers']} = {row0['Customers']}")
print(f"  Revenue   = {row0['Meals_Sold']} * {row0['Average_Meal_Price']} = PKR {row0['Revenue']:.2f}")
print(f"  Cost      = {row0['Ingredient_Cost']} + {row0['Staff_Cost']} + {row0['Utility_Cost']} = PKR {row0['Cost']:.2f}")
print(f"  Profit    = PKR {row0['Profit']:.2f} | Margin = {row0['Margin_%']:.2f}% | Waste Rate = {row0['Waste_Rate_%']:.2f}%")

# --- TASK C: Descriptive Statistics ---
desc_df = pd.DataFrame([
    descriptive_stats(df["Meals_Sold"], "Meals Sold", allow_cv=True),
    descriptive_stats(df["Profit"], "Profit (PKR)", allow_cv=False),
    descriptive_stats(df["Waste_Rate_%"], "Waste Rate (%)", allow_cv=True),
])
desc_df.to_csv(os.path.join(OUT_DIR, "task_c_descriptive_stats.csv"), index=False)
print("\n[Task C] Descriptive Statistics:\n", desc_df.to_string(index=False))

act_comp = df.groupby("Academic_Activity")[["Meals_Sold", "Waste_Rate_%", "Profit"]].mean().round(2)
act_comp.to_csv(os.path.join(OUT_DIR, "task_c_activity_comparison.csv"))
print("\nMean Performance by Academic Activity:\n", act_comp)

# --- TASK D: Exploratory Visualization ---
freq_table = grouped_freq_table(df["Meals_Sold"], bins=8)
freq_table.to_csv(os.path.join(OUT_DIR, "task_d_frequency_table.csv"), index=False)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
axes[0, 0].hist(df["Meals_Sold"], bins=10, color="#2b5c8f", edgecolor="white")
axes[0, 0].axvline(220, color="red", linestyle="--", label="Threshold (220 meals)")
axes[0, 0].set_title("Daily Meals Sold Distribution")
axes[0, 0].set_xlabel("Meals Sold")
axes[0, 0].set_ylabel("Frequency (Days)")
axes[0, 0].legend()

df.boxplot(column="Meals_Sold", by="Academic_Activity", ax=axes[0, 1], grid=False)
axes[0, 1].set_title("Meals Sold by Academic Activity")
axes[0, 1].set_xlabel("Academic Activity")
axes[0, 1].set_ylabel("Meals Sold")

act_comp["Profit"].plot(kind="bar", ax=axes[1, 0], color=["#1b9e77", "#d95f02", "#7570b3"], rot=0)
axes[1, 0].set_title("Mean Daily Profit by Academic Activity")
axes[1, 0].set_xlabel("Academic Activity")
axes[1, 0].set_ylabel("Mean Profit (PKR)")

axes[1, 1].scatter(df["Customers"], df["Meals_Sold"], alpha=0.75, color="#e7298a")
m, b = np.polyfit(df["Customers"], df["Meals_Sold"], 1)
axes[1, 1].plot(df["Customers"], m * df["Customers"] + b, color="black", linestyle="--")
axes[1, 1].set_title("Meals Sold vs. Total Customers")
axes[1, 1].set_xlabel("Total Customers")
axes[1, 1].set_ylabel("Meals Sold")

plt.suptitle("")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task_d_visualizations.png"), dpi=300)
plt.close()

# --- TASK E: Anomalies and Ranking ---
summary_e, outliers_e, top3_e, bot3_e = anomaly_analysis(df, "Meals_Sold", "Date")
print("\n[Task E] Five-Number Summary & Fences (Meals Sold):", summary_e)
print("IQR/Z Outliers:\n", outliers_e)
print("Top 3 Days:\n", top3_e)
print("Bottom 3 Days:\n", bot3_e)

# --- TASK F: Probability and Normal Distribution ---
emp_prob = (df["Meals_Sold"] > 220).mean()
mu_m, sd_m = df["Meals_Sold"].mean(), df["Meals_Sold"].std(ddof=1)
norm_prob = 1 - stats.norm.cdf(220, loc=mu_m, scale=sd_m)
emp_p90 = df["Meals_Sold"].quantile(0.90)
norm_p90 = stats.norm.ppf(0.90, loc=mu_m, scale=sd_m)
print(f"\n[Task F] Empirical P(Meals Sold > 220): {emp_prob:.4f} ({(df['Meals_Sold'] > 220).sum()}/90 days)")
print(f"Normal Model P(Meals Sold > 220): {norm_prob:.4f}")
print(f"Empirical P90: {emp_p90:.2f} meals | Normal Model P90: {norm_p90:.2f} meals")

fig, ax = plt.subplots(figsize=(6, 5))
stats.probplot(df["Meals_Sold"], dist="norm", plot=ax)
ax.set_title("Q-Q Plot: Daily Meals Sold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task_f_qqplot.png"), dpi=300)
plt.close()

# --- TASK G: Correlation and Regression ---
corr_cols = ["Customers", "Meals_Prepared", "Meals_Sold", "Waste_Rate_%", "Profit"]
corr_mat = df[corr_cols].corr().round(4)
corr_mat.to_csv(os.path.join(OUT_DIR, "task_g_correlation.csv"))
reg_res = simple_linear_regression(df["Customers"], df["Meals_Sold"], x_pred=220)
print("\n[Task G] Correlation Matrix:\n", corr_mat)
print("Regression (Meals_Sold on Customers):", reg_res)

# --- TASK H: Time Series ---
df["MA_7"] = df["Meals_Sold"].rolling(window=7).mean()
forecast_h = df["MA_7"].iloc[-1]
print(f"\n[Task H] Latest 7-Operating-Day MA Forecast (Meals Sold): {forecast_h:.2f} meals")

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(df["Date"], df["Meals_Sold"], label="Daily Meals Sold", alpha=0.6)
ax.plot(df["Date"], df["MA_7"], label="7-Day Trailing MA", linewidth=2, color="darkred")
ax.set_title("Cafeteria Daily Meals Sold & 7-Day Moving Average")
ax.set_xlabel("Date")
ax.set_ylabel("Meals Sold")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task_h_timeseries.png"), dpi=300)
plt.close()

# --- TASK I: What-If Analysis (-10% Meals Prepared, floored at Meals_Sold) ---
reduced_prep = np.round(df["Meals_Prepared"] * 0.90)
new_prep = np.maximum(reduced_prep, df["Meals_Sold"])
prep_ratio = new_prep / df["Meals_Prepared"]
new_ing_cost = df["Ingredient_Cost"] * prep_ratio
new_cost = new_ing_cost + df["Staff_Cost"] + df["Utility_Cost"]
new_profit = df["Revenue"] - new_cost
new_waste_rate = 100 * (new_prep - df["Meals_Sold"]) / new_prep

print("\n[Task I] What-If (-10% Prepared Meals, floored at Meals_Sold):")
print(f"  Total Profit: PKR {df['Profit'].sum():,.2f} -> PKR {new_profit.sum():,.2f} (Diff: +PKR {new_profit.sum() - df['Profit'].sum():,.2f})")
print(f"  Mean Waste Rate: {df['Waste_Rate_%'].mean():.2f}% -> {new_waste_rate.mean():.2f}%")