from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.ar_model import AutoReg

DATA_DIR = Path(__file__).resolve().parent
LOG_RET_CSV = DATA_DIR / "btc_usdt_1h_5y_log_return.csv"
OUT_PNG = DATA_DIR / "btc_1h_ar1_prediction.png"


def eval_preds(y_true: np.ndarray, y_pred: np.ndarray):
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    dir_acc = float(np.mean(np.sign(y_true) == np.sign(y_pred)) * 100.0)
    return rmse, mae, r2, dir_acc


def main():
    df = pd.read_csv(LOG_RET_CSV)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    r = df["log_return"].values
    n = len(r)
    split = int(n * 0.8)
    train_r, test_r = r[:split], r[split:]
    test_dates = df["timestamp_utc"].iloc[split:].reset_index(drop=True)

    # 1. Fit AR(1) on Train
    ar1_res = AutoReg(train_r, lags=1, trend="c").fit()
    c_ar1 = float(ar1_res.params[0])
    phi1_ar1 = float(ar1_res.params[1])
    se_c = float(ar1_res.bse[0])
    se_phi1 = float(ar1_res.bse[1])
    p_c = float(ar1_res.pvalues[0])
    p_phi1 = float(ar1_res.pvalues[1])
    sigma_eps = float(np.sqrt(ar1_res.sigma2))

    # 1-step-ahead out-of-sample rolling prediction for AR(1) using fixed train params
    prev_for_test = np.concatenate([[train_r[-1]], test_r[:-1]])
    pred_ar1_test = c_ar1 + phi1_ar1 * prev_for_test
    rmse1, mae1, r2_1, dir1 = eval_preds(test_r, pred_ar1_test)

    # 2. Fit Sparse AR with PACF significant lags [21, 23, 24, 25, 36, 43]
    sig_lags = [21, 23, 24, 25, 36, 43]
    ar_pacf_res = AutoReg(train_r, lags=sig_lags, trend="c").fit()
    params_pacf = ar_pacf_res.params  # [const, lag21, lag23, lag24, lag25, lag36, lag43]

    # Build 1-step-ahead predictions on test_r using history
    full_r = r
    pred_pacf_test = np.empty(len(test_r))
    for i in range(len(test_r)):
        idx = split + i
        val = params_pacf[0]
        for k, lag in enumerate(sig_lags, start=1):
            val += params_pacf[k] * full_r[idx - lag]
        pred_pacf_test[i] = val
    rmse2, mae2, r2_2, dir2 = eval_preds(test_r, pred_pacf_test)

    # 3. Fit AR(1) on FULL dataset for next-hour forecast (t+1)
    ar1_full = AutoReg(r, lags=1, trend="c").fit()
    c_full = float(ar1_full.params[0])
    phi1_full = float(ar1_full.params[1])
    last_close = float(df["close"].iloc[-1])
    last_ret = float(r[-1])
    last_ts = df["timestamp_utc"].iloc[-1]
    next_ret_ar1 = c_full + phi1_full * last_ret
    next_price_ar1 = last_close * np.exp(next_ret_ar1)

    # Print detailed results
    print("=== AR(1) Model (80% Train) ===")
    print(f"c (const)   = {c_ar1:.8e} (SE={se_c:.3e}, p={p_c:.4f})")
    print(f"phi_1 (L1)  = {phi1_ar1:.6f} (SE={se_phi1:.6f}, p={p_phi1:.4f})")
    print(f"sigma_eps   = {sigma_eps:.6f}")
    print(f"AIC         = {ar1_res.aic:.2f}")
    print(f"Test RMSE   = {rmse1:.6f} | MAE = {mae1:.6f} | R2 = {r2_1:.6f} | DirAcc = {dir1:.2f}%")

    print("\n=== Sparse AR (PACF Lags [21,23,24,25,36,43], 80% Train) ===")
    for name, val, pval in zip(["const"] + [f"L{l}" for l in sig_lags], ar_pacf_res.params, ar_pacf_res.pvalues):
        print(f"{name:6s} = {val:+.8f} (p={pval:.4f})")
    print(f"AIC         = {ar_pacf_res.aic:.2f}")
    print(f"Test RMSE   = {rmse2:.6f} | MAE = {mae2:.6f} | R2 = {r2_2:.6f} | DirAcc = {dir2:.2f}%")

    print("\n=== Next 1H Forecast (Full Data AR(1)) ===")
    print(f"c_full      = {c_full:.8e}, phi1_full = {phi1_full:.6f}")
    print(f"Last bar    = {last_ts.strftime('%Y-%m-%d %H:%M:%S')} UTC | Close={last_close:.2f} | r_t={last_ret:+.6f}")
    print(f"Forecast t+1= {(last_ts + pd.Timedelta(hours=1)).strftime('%Y-%m-%d %H:%M:%S')} UTC | r_hat={next_ret_ar1:+.8f} ({next_ret_ar1*100:+.6f}%) | Implied Close={next_price_ar1:.2f}")

    # Plot last 200 hours of Test set: Actual vs AR(1) & Sparse PACF-AR
    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "text.color": "#f8fafc",
        "grid.color": "#1e293b",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    })

    fig, axes = plt.subplots(2, 1, figsize=(14, 8.5), dpi=180)
    plt.subplots_adjust(hspace=0.35)

    win = 200
    ax1 = axes[0]
    ax1.plot(test_dates.iloc[-win:], test_r[-win:], color="#38bdf8", linewidth=0.9, alpha=0.85, label="Aktual r_t")
    ax1.plot(test_dates.iloc[-win:], pred_ar1_test[-win:], color="#facc15", linewidth=1.3, label="Prediksi AR(1)")
    ax1.plot(test_dates.iloc[-win:], pred_pacf_test[-win:], color="#f472b6", linewidth=1.1, alpha=0.9, label="Prediksi Sparse AR (PACF Lags)")
    ax1.axhline(0, color="#64748b", linewidth=0.7, linestyle=":")
    ax1.set_title(f"Out-of-Sample Prediksi Return 1 Jam ({win} Jam Terakhir Test Set)", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Log Return")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=9)

    ax2 = axes[1]
    ax2.scatter(pred_ar1_test, test_r, s=6, alpha=0.35, color="#34d399", label="AR(1) Pred vs Actual")
    ax2.axhline(0, color="#64748b", linewidth=0.8, linestyle="--")
    ax2.axvline(0, color="#64748b", linewidth=0.8, linestyle="--")
    ax2.set_title(f"Scatter Prediksi AR(1) vs Aktual (Test Set N={len(test_r):,}, R²={r2_1:.5f}, DirAcc={dir1:.2f}%)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Prediksi Log Return AR(1)")
    ax2.set_ylabel("Aktual Log Return")
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="upper right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=9)

    fig.suptitle("Evaluasi Model Prediksi Dasar AR(1) vs Sparse PACF-AR — BTC/USDT 1H", fontsize=13.5, fontweight="bold", y=0.96)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"Saved PNG   : {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
