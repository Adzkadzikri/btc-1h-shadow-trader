from pathlib import Path
import pandas as pd
from statsmodels.tsa.stattools import adfuller

DATA_DIR = Path(__file__).resolve().parent
LOG_RET_CSV = DATA_DIR / "btc_usdt_1h_5y_log_return.csv"


def run_adf(series, label: str, regression: str = "c"):
    stat, pval, usedlag, nobs, crit_vals, icbest = adfuller(
        series, autolag="AIC", regression=regression
    )
    passed = pval < 0.05
    print(f"=== {label} (regression='{regression}') ===")
    print(f"ADF Statistic   : {stat:.6f}")
    print(f"p-value         : {pval:.6e}")
    print(f"Lags Used       : {usedlag}")
    print(f"Observations    : {nobs}")
    print("Critical Values :", ", ".join(f"{k}: {v:.4f}" for k, v in crit_vals.items()))
    print(f"Status (p<0.05) : {'PASS (STASIONER)' if passed else 'FAIL (NON-STASIONER)'}")
    print()


def main():
    df = pd.read_csv(LOG_RET_CSV)
    run_adf(df["log_return"].dropna().values, "Log Return 1H (Constant)", regression="c")
    run_adf(df["log_return"].dropna().values, "Log Return 1H (Constant + Trend)", regression="ct")
    run_adf(df["log_return"].dropna().values, "Log Return 1H (No Constant)", regression="n")


if __name__ == "__main__":
    main()
