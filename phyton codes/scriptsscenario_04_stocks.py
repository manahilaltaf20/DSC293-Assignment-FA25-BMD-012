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
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "04_stocks.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "cleaned", "04_stocks_cleaned.csv")
OUT_DIR = os.path.join(BASE_DIR, "results", "scenario_04")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)

print("==========================================================")
print("SCENARIO 4: STOCK MARKET RETURNS AND FINANCIAL RISK")
print("==========================================================")

# --- TASK A: Data Understanding and Cleaning ---
df_raw = pd.read_csv(RAW_PATH)
print(f"\n[Task A] Raw dimensions: {df_raw.shape}")
print("Missing values before cleaning:\n", df_raw.isnull().sum()[df_raw.isnull().sum() > 0])
print(f"Exact duplicates before cleaning: {df_raw.duplicated().sum()}")

df = df_raw.copy().drop_duplicates().reset_index(drop=True)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

med_vol = df["Tech_Stock_Volume"].median()
df["Tech_Stock_Volume"] = df["Tech_Stock_Volume"].fillna(med_vol)

assert (df[["Bank_Stock_Close", "Tech_Stock_Close", "Energy_Stock_Close", "Market_Index"]] > 0).all().all()
print(f"Cleaned dimensions: {df.shape} | Median Tech_Stock_Volume imputed: {med_vol:.0f}")

# --- TASK B: Financial Calculations ---
df["Bank_Return_%"] = np.where(df["Bank_Stock_Close"].shift(1) == 0, np.nan,
                               100 * (df["Bank_Stock_Close"] / df["Bank_Stock_Close"].shift(1) - 1))
df["Tech_Return_%"] = np.where(df["Tech_Stock_Close"].shift(1) == 0, np.nan,
                               100 * (df["Tech_Stock_Close"] / df["Tech_Stock_Close"].shift(1) - 1))
df["Energy_Return_%"] = np.where(df["Energy_Stock_Close"].shift(1) == 0, np.nan,
                                 100 * (df["Energy_Stock_Close"] / df["Energy_Stock_Close"].shift(1) - 1))
df["Market_Return_%"] = np.where(df["Market_Index"].shift(1) == 0, np.nan,
                                 100 * (df["Market_Index"] / df["Market_Index"].shift(1) - 1))

df.to_csv(CLEAN_PATH, index=False)
r1 = df.iloc[1]
r0 = df.iloc[0]
print(f"\n[Task B] Worked Example ({r1['Date'].strftime('%Y-%m-%d')}):")
print(f"  Bank Return   = 100 * ({r1['Bank_Stock_Close']} / {r0['Bank_Stock_Close']} - 1) = {r1['Bank_Return_%']:.4f}%")
print(f"  Tech Return   = 100 * ({r1['Tech_Stock_Close']} / {r0['Tech_Stock_Close']} - 1) = {r1['Tech_Return_%']:.4f}%")
print(f"  Energy Return = 100 * ({r1['Energy_Stock_Close']} / {r0['Energy_Stock_Close']} - 1) = {r1['Energy_Return_%']:.4f}%")
print(f"  Market Return = 100 * ({r1['Market_Index']} / {r0['Market_Index']} - 1) = {r1['Market_Return_%']:.4f}%")

# --- TASK C: Descriptive Statistics (Avoid CV for signed returns) ---
desc_df = pd.DataFrame([
    descriptive_stats(df["Bank_Return_%"], "Bank Daily Return (%)", allow_cv=False),
    descriptive_stats(df["Tech_Return_%"], "Tech Daily Return (%)", allow_cv=False),
    descriptive_stats(df["Energy_Return_%"], "Energy Daily Return (%)", allow_cv=False),
])
desc_df.to_csv(os.path.join(OUT_DIR, "task_c_descriptive_stats.csv"), index=False)
print("\n[Task C] Descriptive Statistics (CV omitted for signed returns):\n", desc_df.to_string(index=False))

# --- TASK D: Exploratory Visualization ---
freq_table = grouped_freq_table(df["Tech_Return_%"], bins=8)
freq_table.to_csv(os.path.join(OUT_DIR, "task_d_frequency_table.csv"), index=False)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
axes[0, 0].hist(df["Tech_Return_%"].dropna(), bins=10, color="#2b5c8f", edgecolor="white")
axes[0, 0].axvline(-2.0, color="red", linestyle="--", label="-2% Threshold")
axes[0, 0].set_title("Tech Stock Daily Return Distribution")
axes[0, 0].set_xlabel("Daily Return (%)")
axes[0, 0].set_ylabel("Frequency (Days)")
axes[0, 0].legend()

ret_data = df[["Bank_Return_%", "Tech_Return_%", "Energy_Return_%"]].dropna()
ret_data.columns = ["Bank", "Tech", "Energy"]
ret_data.boxplot(ax=axes[0, 1], grid=False)
axes[0, 1].set_title("Daily Return Comparison Across Stocks")
axes[0, 1].set_ylabel("Daily Return (%)")

ret_data.mean().plot(kind="bar", ax=axes[1, 0], color=["#1b9e77", "#d95f02", "#7570b3"], rot=0)
axes[1, 0].axhline(0, color="black", linewidth=0.8)
axes[1, 0].set_title("Mean Daily Return (%) by Stock")
axes[1, 0].set_ylabel("Mean Daily Return (%)")

valid_reg = df[["Market_Return_%", "Tech_Return_%"]].dropna()
axes[1, 1].scatter(valid_reg["Market_Return_%"], valid_reg["Tech_Return_%"], alpha=0.75, color="#e7298a")
m, b = np.polyfit(valid_reg["Market_Return_%"], valid_reg["Tech_Return_%"], 1)
axes[1, 1].plot(valid_reg["Market_Return_%"], m * valid_reg["Market_Return_%"] + b, color="black", linestyle="--")
axes[1, 1].set_title("Tech Return vs. Market Index Return")
axes[1, 1].set_xlabel("Market Return (%)")
axes[1, 1].set_ylabel("Tech Return (%)")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task_d_visualizations.png"), dpi=300)
plt.close()

# --- TASK E: Anomalies and Ranking ---
summary_e, outliers_e, top3_e, bot3_e = anomaly_analysis(df, "Tech_Return_%", "Date")
print("\n[Task E] Five-Number Summary & Fences (Tech Return %):", summary_e)
print("IQR/Z Outliers:\n", outliers_e)
print("Top 3 Days:\n", top3_e)
print("Bottom 3 Days:\n", bot3_e)

# --- TASK F: Probability and Normal Distribution ---
tech_ret = df["Tech_Return_%"].dropna()
emp_prob = (tech_ret < -2.0).mean()
mu_t, sd_t = tech_ret.mean(), tech_ret.std(ddof=1)
norm_prob = stats.norm.cdf(-2.0, loc=mu_t, scale=sd_t)
emp_p90 = tech_ret.quantile(0.90)
norm_p90 = stats.norm.ppf(0.90, loc=mu_t, scale=sd_t)
print(f"\n[Task F] Empirical P(Tech Return < -2%): {emp_prob:.4f} ({(tech_ret < -2.0).sum()}/{len(tech_ret)} days)")
print(f"Normal Model P(Tech Return < -2%): {norm_prob:.4f}")
print(f"Empirical P90: {emp_p90:.4f}% | Normal Model P90: {norm_p90:.4f}%")

fig, ax = plt.subplots(figsize=(6, 5))
stats.probplot(tech_ret, dist="norm", plot=ax)
ax.set_title("Q-Q Plot: Tech Stock Daily Return (%)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task_f_qqplot.png"), dpi=300)
plt.close()

# --- TASK G: Correlation and Regression ---
corr_cols = ["Bank_Return_%", "Tech_Return_%", "Energy_Return_%", "Market_Return_%"]
corr_mat = df[corr_cols].corr().round(4)
corr_mat.to_csv(os.path.join(OUT_DIR, "task_g_correlation.csv"))
reg_res = simple_linear_regression(df["Market_Return_%"], df["Tech_Return_%"], x_pred=1.0)
print("\n[Task G] Correlation Matrix:\n", corr_mat)
print("Regression (Tech_Return on Market_Return at +1%):", reg_res)

# --- TASK H: Time Series ---
df["Tech_MA_7"] = df["Tech_Stock_Close"].rolling(window=7).mean()
forecast_h = df["Tech_MA_7"].iloc[-1]
print(f"\n[Task H] Latest 7-Trading-Day MA Forecast (Tech Close): PKR {forecast_h:.2f}")

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(df["Date"], df["Tech_Stock_Close"], label="Tech Daily Close", alpha=0.6)
ax.plot(df["Date"], df["Tech_MA_7"], label="7-Trading-Day Trailing MA", linewidth=2, color="darkred")
ax.set_title("Tech Stock Closing Price & 7-Trading-Day Moving Average")
ax.set_xlabel("Date")
ax.set_ylabel("Closing Price (PKR)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task_h_timeseries.png"), dpi=300)
plt.close()

# --- TASK I: What-If Portfolio Comparison ---
valid_rets = df[["Bank_Return_%", "Tech_Return_%", "Energy_Return_%"]].dropna()
portfolios = {
    "Portfolio A (60/20/20)": [0.60, 0.20, 0.20],
    "Portfolio B (33.3/33.3/33.3)": [1/3, 1/3, 1/3],
    "Portfolio C (20/60/20)": [0.20, 0.60, 0.20],
}

port_results = []
initial_capital = 500000.0
for name, w in portfolios.items():
    p_ret = (valid_rets["Bank_Return_%"] * w[0] +
             valid_rets["Tech_Return_%"] * w[1] +
             valid_rets["Energy_Return_%"] * w[2])
    terminal_val = initial_capital * (1 + p_ret / 100.0).prod()
    port_results.append({
        "Portfolio": name,
        "Mean_Daily_Return_%": round(float(p_ret.mean()), 4),
        "Daily_SD_%": round(float(p_ret.std(ddof=1)), 4),
        "Terminal_Value_PKR": round(float(terminal_val), 2),
        "Net_Gain_PKR": round(float(terminal_val - initial_capital), 2),
    })

port_df = pd.DataFrame(port_results)
port_df.to_csv(os.path.join(OUT_DIR, "task_i_portfolios.csv"), index=False)
print("\n[Task I] Portfolio Risk-Return & Terminal Value (Initial PKR 500,000):\n", port_df.to_string(index=False))