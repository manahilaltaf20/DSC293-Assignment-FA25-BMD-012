import numpy as np
import pandas as pd
from scipy import stats


def descriptive_stats(series, label, allow_cv=True):
    """Calculate comprehensive descriptive statistics required in Task C."""
    s = series.dropna()
    mean_val = s.mean()
    median_val = s.median()
    modes = s.mode()
    mode_val = round(float(modes.iloc[0]), 2) if len(modes) == 1 else "No unique mode"
    min_val = s.min()
    max_val = s.max()
    range_val = max_val - min_val
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    var_val = s.var(ddof=1)
    sd_val = s.std(ddof=1)
    p90 = s.quantile(0.90)
    skew_val = s.skew()
    if allow_cv and abs(mean_val) > 1e-6:
        cv_val = round((sd_val / abs(mean_val)) * 100, 2)
    else:
        cv_val = "N/A (signed/near-zero)"

    return {
        "Variable": label,
        "Count": int(len(s)),
        "Mean": round(float(mean_val), 2),
        "Median": round(float(median_val), 2),
        "Mode": mode_val,
        "Min": round(float(min_val), 2),
        "Max": round(float(max_val), 2),
        "Range": round(float(range_val), 2),
        "Q1": round(float(q1), 2),
        "Q3": round(float(q3), 2),
        "IQR": round(float(iqr), 2),
        "Sample_Var": round(float(var_val), 2),
        "Sample_SD": round(float(sd_val), 2),
        "P90": round(float(p90), 2),
        "Skewness": round(float(skew_val), 3),
        "CV_%": cv_val,
    }


def anomaly_analysis(df, col, id_col):
    """Calculate 5-number summary, 1.5*IQR fences, Z-scores, outliers, and top/bottom 3."""
    s = df[col].dropna()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    temp = df[[id_col, col]].dropna().copy()
    temp["Z_Score"] = (temp[col] - temp[col].mean()) / temp[col].std(ddof=1)
    temp["IQR_Outlier"] = (temp[col] < lower_fence) | (temp[col] > upper_fence)
    temp["Z_Outlier"] = temp["Z_Score"].abs() > 3

    outliers = temp[temp["IQR_Outlier"] | temp["Z_Outlier"]]
    top3 = temp.sort_values(by=col, ascending=False).head(3)
    bottom3 = temp.sort_values(by=col, ascending=True).head(3)

    summary = {
        "Min": round(float(s.min()), 2),
        "Q1": round(float(q1), 2),
        "Median": round(float(s.median()), 2),
        "Q3": round(float(q3), 2),
        "Max": round(float(s.max()), 2),
        "IQR": round(float(iqr), 2),
        "Lower_Fence": round(float(lower_fence), 2),
        "Upper_Fence": round(float(upper_fence), 2),
    }
    return summary, outliers, top3, bottom3


def simple_linear_regression(x, y, x_pred):
    """Fit simple linear regression Y on X and return slope, intercept, R2, and prediction."""
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    slope, intercept, r_val, p_val, std_err = stats.linregress(valid["x"], valid["y"])
    r2 = r_val ** 2
    y_pred = intercept + slope * x_pred
    return {
        "Intercept": round(float(intercept), 4),
        "Slope": round(float(slope), 4),
        "R_Squared": round(float(r2), 4),
        "P_Value": round(float(p_val), 6),
        "X_Input": x_pred,
        "Predicted_Y": round(float(y_pred), 2),
    }


def grouped_freq_table(series, bins=8):
    """Create a grouped frequency table with frequency, relative freq, and cumulative freq."""
    s = series.dropna()
    counts, bin_edges = np.histogram(s, bins=bins)
    intervals = [f"{bin_edges[i]:.2f} to {bin_edges[i+1]:.2f}" for i in range(len(counts))]
    freq_df = pd.DataFrame({
        "Class_Interval": intervals,
        "Frequency": counts,
        "Relative_Freq_%": np.round((counts / len(s)) * 100, 2),
        "Cumulative_Freq": np.cumsum(counts),
    })
    return freq_df