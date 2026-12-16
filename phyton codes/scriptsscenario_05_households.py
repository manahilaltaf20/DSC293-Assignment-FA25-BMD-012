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
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "05_households.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "cleaned", "05_households_cleaned.csv")
OUT_DIR = os.path.join(BASE_DIR, "results", "scenario_05")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)

print("==========================================================")
print("SCENARIO 5: HOUSEHOLD BUDGETS AND SAVINGS")
print("==========================================================")

# --- TASK A: Data Understanding and Cleaning ---
df_raw = pd.read_csv(RAW_PATH)
print(f"\n[Task A] Raw dimensions: {df_raw.shape}")
print("Missing values before cleaning:\n", df_raw.isnull().sum()[df_raw.isnull().sum() > 0])
print(f"Exact duplicates before cleaning: {df_raw.duplicated().sum()}")

df = df_raw.copy().drop_duplicates().reset_index(drop=True)
df["Income_Category"] = df["Income_Category"].astype(str).str.strip().str.title()
df["Residential_Area"] = df["Residential_Area"].astype(str).str.strip().str.title()

med_other = df["Other_Expenses"].median()
df["Other_Expenses"] = df["Other_Expenses"].fillna(med_other)

assert (df["Monthly_Income"] > 0).all()
assert (df["Family_Size"] >= 1).all()
print(f"Cleaned dimensions: {df.shape} | Median Other_Expenses imputed: PKR {med_other:.2f}")

# --- TASK B: Financial Calculations ---
exp_cols = [
    "Food_Expenses", "Electricity_Bill", "Gas_Bill", "Housing_Cost",
    "Education_Expenses", "Transport_Expenses", "Healthcare_Expenses", "Other_Expenses"
]
df["Total_Expense"] = df[exp_cols].sum(axis=1)
df["Savings"] = df["Monthly_Income"] - df["Total_Expense"]
df["Savings_Rate_%"] = np.where(df["Monthly_Income"] == 0, np.nan, 100 * df["Savings"] / df["Monthly_Income"])
df["Per_Capita_Income"] = np.where(df["Family_Size"] == 0, np.nan, df["Monthly_Income"] / df["Family_Size"])
df["Deficit_Flag"] = df["Savings"] < 0

df.to_csv(CLEAN_PATH, index=False)
row0 = df.iloc[0]
print(f"\n[Task B] Worked Example ({row0['Household_ID']}):")
print(f"  Total Expense     = PKR {row0['Total_Expense']:.2f}")
print(f"  Savings           = {row0['Monthly_Income']} - {row0['Total_Expense']:.2f} = PKR {row0['Savings']:.2f}")
print(f"  Savings Rate (%)  = 100 * ({row0['Savings']:.2f} / {row0['Monthly_Income']}) = {row0['Savings_Rate_%']:.2f}%")
print(f"  Per-Capita Income = {row0['Monthly_Income']} / {row0['Family_Size']} = PKR {row0['Per_Capita_Income']:.2f}")

# --- TASK C: Descriptive Statistics ---
desc_df = pd.DataFrame([
    descriptive_stats(df["Monthly_Income"], "Monthly Income (PKR)", allow_cv=True),
    descriptive_stats(df["Total_Expense"], "Total Expense (PKR)", allow_cv=True),
    descriptive_stats(df["Savings"], "Monthly Savings (PKR)", allow_cv=False),
])
desc_df.to_csv(os.path.join(OUT_DIR, "task_c_descriptive_stats.csv"), index=False)
print("\n[Task C] Descriptive Statistics:\n", desc_df.to_string(index=False))

cat_comp = df.groupby("Income_Category").agg(
    Mean_Savings=("Savings", "mean"),
    Deficit_Proportion=("Deficit_Flag", "mean"),
    Mean_Savings_Rate=("Savings_Rate_%", "mean"),
).round(4)
cat_comp["Deficit_%"] = (cat_comp["Deficit_Proportion"] * 100).round(2)
cat_comp.to_csv(os.path.join(OUT_DIR, "task_c_income_category_comparison.csv"))
print("\nPerformance by Income Category:\n", cat_comp)

# --- TASK D: Exploratory Visualization ---
freq_table = grouped_freq_table(df["Savings"], bins=8)
freq_table.to_csv(os.path.join(OUT_DIR, "task_d_frequency_table.csv"), index=False)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
axes[0, 0].hist(df["Savings"], bins=12, color="#2b5c8f", edgecolor="white")
axes[0, 0].axvline(0, color="red", linestyle="--", label="Zero Savings (PKR 0)")
axes[0, 0].set_title("Monthly Household Savings Distribution")
axes[0, 0].set_xlabel("Monthly Savings (PKR)")
axes[0, 0].set_ylabel("Frequency (Households)")
axes[0, 0].legend()

order_cats = ["Low", "Middle", "High"]
df.boxplot(column="Savings", by="Income_Category", ax=axes[0, 1], grid=False)
axes[0, 1].set_title("Monthly Savings by Income Category")
axes[0, 1].set_xlabel("Income Category")
axes[0, 1].set_ylabel("Monthly Savings (PKR)")

cat_comp.reindex(order_cats)["Mean_Savings"].plot(
    kind="bar", ax=axes[1, 0], color=["#d95f02", "#7570b3", "#1b9e77"], rot=0
)
axes[1, 0].axhline(0, color="black", linewidth=0.8)
axes[1, 0].set_title("Mean Monthly Savings by Income Category")
axes[1, 0].set_xlabel("Income Category")
axes[1, 0].set_ylabel("Mean Savings (PKR)")

axes[1, 1].scatter(df["Monthly_Income"], df["Total_Expense"], alpha=0.75, color="#e7298a")
m, b = np.polyfit(df["Monthly_Income"], df["Total_Expense"], 1)
axes[1, 1].plot(df["Monthly_Income"], m * df["Monthly_Income"] + b, color="black", linestyle="--")
axes[1, 1].set_title("Total Monthly Expense vs. Monthly Income")
axes[1, 1].set_xlabel("Monthly Income (PKR)")
axes[1, 1].set_ylabel("Total Expense (PKR)")

plt.suptitle("")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task_d_visualizations.png"), dpi=300)
plt.close()

# --- TASK E: Anomalies and Ranking ---
summary_e, outliers_e, top3_e, bot3_e = anomaly_analysis(df, "Savings", "Household_ID")
print("\n[Task E] Five-Number Summary & Fences (Savings):", summary_e)
print("IQR/Z Outliers:\n", outliers_e)
print("Top 3 Households:\n", top3_e)
print("Bottom 3 Households:\n", bot3_e)

# --- TASK F: Probability and Normal Distribution ---
emp_prob = (df["Savings"] < 0).mean()
mu_s, sd_s = df["Savings"].mean(), df["Savings"].std(ddof=1)
norm_prob = stats.norm.cdf(0, loc=mu_s, scale=sd_s)
emp_p90 = df["Savings"].quantile(0.90)
norm_p90 = stats.norm.ppf(0.90, loc=mu_s, scale=sd_s)
print(f"\n[Task F] Empirical P(Savings < 0): {emp_prob:.4f} ({(df['Savings'] < 0).sum()}/120 households)")
print(f"Normal Model P(Savings < 0): {norm_prob:.4f}")
print(f"Empirical P90: PKR {emp_p90:.2f} | Normal Model P90: PKR {norm_p90:.2f}")

fig, ax = plt.subplots(figsize=(6, 5))
stats.probplot(df["Savings"], dist="norm", plot=ax)
ax.set_title("Q-Q Plot: Monthly Household Savings (PKR)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task_f_qqplot.png"), dpi=300)
plt.close()

# --- TASK G: Correlation and Regression ---
corr_cols = ["Monthly_Income", "Family_Size", "Total_Expense", "Savings"]
corr_mat = df[corr_cols].corr().round(4)
corr_mat.to_csv(os.path.join(OUT_DIR, "task_g_correlation.csv"))
reg_res = simple_linear_regression(df["Monthly_Income"], df["Total_Expense"], x_pred=100000)
print("\n[Task G] Correlation Matrix:\n", corr_mat)
print("Regression (Total_Expense on Monthly_Income at PKR 100,000):", reg_res)

# --- TASK H: Group Analysis (Urban vs Rural) ---
area_comp = df.groupby("Residential_Area").agg(
    Count=("Household_ID", "count"),
    Median_Savings=("Savings", "median"),
    Mean_Savings_Rate=("Savings_Rate_%", "mean"),
    Deficit_Count=("Deficit_Flag", "sum"),
).round(2)
area_comp.to_csv(os.path.join(OUT_DIR, "task_h_urban_rural_comparison.csv"))
print("\n[Task H] Urban vs. Rural Comparison:\n", area_comp)

# --- TASK I: What-If Analysis (+15% Food, +20% Electricity) ---
new_food = df["Food_Expenses"] * 1.15
new_elec = df["Electricity_Bill"] * 1.20
new_total_exp = (
    new_food + new_elec + df["Gas_Bill"] + df["Housing_Cost"] +
    df["Education_Expenses"] + df["Transport_Expenses"] +
    df["Healthcare_Expenses"] + df["Other_Expenses"]
)
new_savings = df["Monthly_Income"] - new_total_exp
new_savings_rate = 100 * new_savings / df["Monthly_Income"]

print("\n[Task I] What-If (+15% Food Expenses, +20% Electricity Bill):")
print(f"  Total Monthly Savings: PKR {df['Savings'].sum():,.2f} -> PKR {new_savings.sum():,.2f} (Diff: PKR {new_savings.sum() - df['Savings'].sum():,.2f})")
print(f"  Mean Savings Rate: {df['Savings_Rate_%'].mean():.2f}% -> {new_savings_rate.mean():.2f}%")
print(f"  Deficit Households: {int((df['Savings'] < 0).sum())} -> {int((new_savings < 0).sum())} (out of 120)")