from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

DATA_DIR = Path(__file__).resolve().parent
LOG_RET_CSV = DATA_DIR / "btc_usdt_1h_5y_log_return.csv"
OUT_PNG = DATA_DIR / "btc_1h_execution_residual_audit.png"


def backtest_metrics(strat_ret: np.ndarray, pos: np.ndarray, fee_bps: float = 5.0):
    # Fee applied on position changes (|pos_t - pos_{t-1}| * fee)
    pos_prev = np.concatenate([[0.0], pos[:-1]])
    turnover = np.abs(pos - pos_prev)
    fee_rate = fee_bps / 10000.0
    net_ret = strat_ret - turnover * fee_rate

    n_trades = int(np.sum(turnover > 0))
    active_bars = int(np.sum(pos != 0))
    active_mask = pos != 0
    win_rate = float(np.mean(strat_ret[active_mask] > 0) * 100.0) if active_bars > 0 else 0.0

    gross_cum = float(np.exp(np.sum(strat_ret)) - 1.0) * 100.0
    net_cum = float(np.exp(np.sum(net_ret)) - 1.0) * 100.0

    ann_factor = np.sqrt(8760.0)
    gross_sharpe = float(np.mean(strat_ret) / np.std(strat_ret, ddof=1) * ann_factor) if np.std(strat_ret, ddof=1) > 0 else 0.0
    net_sharpe = float(np.mean(net_ret) / np.std(net_ret, ddof=1) * ann_factor) if np.std(net_ret, ddof=1) > 0 else 0.0

    eq_net = np.exp(np.cumsum(net_ret))
    peak = np.maximum.accumulate(eq_net)
    max_dd = float(np.min((eq_net - peak) / peak) * 100.0)

    return {
        "active_bars": active_bars,
        "active_pct": active_bars / len(pos) * 100.0,
        "n_trades": n_trades,
        "win_rate": win_rate,
        "gross_cum_pct": gross_cum,
        "net_cum_pct": net_cum,
        "gross_sharpe": gross_sharpe,
        "net_sharpe": net_sharpe,
        "max_dd_pct": max_dd,
        "eq_gross": np.exp(np.cumsum(strat_ret)),
        "eq_net": eq_net,
    }


def main():
    df = pd.read_csv(LOG_RET_CSV)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    r = df["log_return"].values
    n = len(r)
    split = int(n * 0.8)
    train_r, test_r = r[:split], r[split:]
    test_dates = df["timestamp_utc"].iloc[split:].reset_index(drop=True)

    # Fit AR(1) on train
    ar1 = AutoReg(train_r, lags=1, trend="c").fit()
    c_val, phi1_val = float(ar1.params[0]), float(ar1.params[1])

    # Out-of-sample 1-step-ahead predictions & residuals
    prev_test = np.concatenate([[train_r[-1]], test_r[:-1]])
    pred_test = c_val + phi1_val * prev_test
    resid_test = test_r - pred_test

    # 1. Execution Filter Sweep (in bps of |pred_test|)
    thresholds_bps = [0.0, 1.0, 2.0, 3.0, 5.0]
    fee_bps = 5.0  # 0.05% per side (typical maker/taker blend)
    print(f"=== FILTER EKSEKUSI (Out-of-Sample N={len(test_r):,}, Fee={fee_bps:.1f} bps/side) ===")
    results = {}
    for th_bps in thresholds_bps:
        th = th_bps / 10000.0
        pos = np.where(pred_test > th, 1.0, np.where(pred_test < -th, -1.0, 0.0))
        strat_ret = pos * test_r
        m = backtest_metrics(strat_ret, pos, fee_bps=fee_bps)
        results[th_bps] = m
        print(
            f"Threshold > {th_bps:4.1f} bps | Active: {m['active_bars']:4d} ({m['active_pct']:5.1f}%) | "
            f"Trades: {m['n_trades']:5d} | WinRate: {m['win_rate']:5.2f}% | "
            f"Gross: {m['gross_cum_pct']:+7.2f}% (SR={m['gross_sharpe']:+.2f}) | "
            f"Net: {m['net_cum_pct']:+7.2f}% (SR={m['net_sharpe']:+.2f}) | MaxDD: {m['max_dd_pct']:6.2f}%"
        )

    bh_cum = float(np.exp(np.sum(test_r)) - 1.0) * 100.0
    print(f"Buy & Hold (Test)     | Gross: {bh_cum:+7.2f}%")

    # 2. Residual Audit (on Test residuals)
    res_mean = float(np.mean(resid_test))
    res_std = float(np.std(resid_test, ddof=1))
    res_skew = float(stats.skew(resid_test))
    res_kurt = float(stats.kurtosis(resid_test))
    jb_stat, jb_pval = stats.jarque_bera(resid_test)
    lb_res = acorr_ljungbox(resid_test, lags=[1, 6, 12, 24], return_df=True)
    lb_res_sq = acorr_ljungbox(resid_test ** 2, lags=[1, 6, 12, 24], return_df=True)
    arch_stat, arch_pval, _, _ = het_arch(resid_test, nlags=12)

    print("\n=== AUDIT RESIDUAL AR(1) (Out-of-Sample Test) ===")
    print(f"Mean      : {res_mean:+.6e}")
    print(f"Std       : {res_std:.6f}")
    print(f"Skewness  : {res_skew:.3f} | Excess Kurtosis: {res_kurt:.2f}")
    print(f"Jarque-Bera: stat={jb_stat:.2f}, p={jb_pval:.2e}")
    print(f"ARCH-LM(12): stat={arch_stat:.2f}, p={arch_pval:.2e}")
    print("Ljung-Box Residual (epsilon_t):")
    print(lb_res.to_string())
    print("Ljung-Box Squared Residual (epsilon_t^2):")
    print(lb_res_sq.to_string())

    # Plot 2x2 Audit Chart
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

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=180)
    plt.subplots_adjust(hspace=0.35, wspace=0.22)

    # Panel 1: Equity Curves
    ax1 = axes[0, 0]
    ax1.plot(test_dates, np.exp(np.cumsum(test_r)), color="#64748b", linewidth=1.0, alpha=0.8, label="Buy & Hold")
    ax1.plot(test_dates, results[0.0]["eq_gross"], color="#38bdf8", linewidth=1.1, label="AR(1) Gross (0 bps)")
    ax1.plot(test_dates, results[0.0]["eq_net"], color="#f43f5e", linewidth=1.1, label="AR(1) Net (5 bps fee)")
    ax1.plot(test_dates, results[2.0]["eq_net"], color="#facc15", linewidth=1.1, label="AR(1) Filter >2 bps Net")
    ax1.set_title("Simulasi Filter Eksekusi Out-of-Sample (Test Set)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Ekuitas (Start = 1.0)")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)

    # Panel 2: Residuals Over Time
    ax2 = axes[0, 1]
    ax2.plot(test_dates, resid_test, color="#34d399", linewidth=0.45, alpha=0.85)
    ax2.axhline(0, color="#facc15", linestyle="--", linewidth=0.8)
    ax2.set_title(f"Residual AR(1) Test Set (ARCH-LM p={arch_pval:.2e})", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Residual (ε_t)")
    ax2.grid(True, alpha=0.5)

    # Panel 3: Q-Q Plot of Standardized Residuals
    ax3 = axes[1, 0]
    std_res = (resid_test - res_mean) / res_std
    (osm, osr), (slope, intercept, _) = stats.probplot(std_res, dist="norm")
    ax3.scatter(osm, osr, s=6, color="#818cf8", alpha=0.55, label="Residual Standar")
    line_x = np.array([osm.min(), osm.max()])
    ax3.plot(line_x, slope * line_x + intercept, color="#f472b6", linewidth=1.4, label="Garis Normal")
    ax3.set_title(f"Q-Q Plot Residual (Ex. Kurtosis={res_kurt:.2f}, JB p={jb_pval:.1e})", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Kuantil Teoritis Normal")
    ax3.set_ylabel("Kuantil Residual")
    ax3.grid(True, alpha=0.5)
    ax3.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)

    # Panel 4: ACF of Squared Residuals
    ax4 = axes[1, 1]
    lags = np.arange(1, 25)
    acf_sq = acf(resid_test ** 2, nlags=24, fft=True)[1:]
    conf = 1.96 / np.sqrt(len(resid_test))
    ax4.axhspan(-conf, conf, color="#334155", alpha=0.45, label=f"95% CI (±{conf:.4f})")
    for lag, val in zip(lags, acf_sq):
        c = "#f43f5e" if abs(val) > conf else "#fb923c"
        ax4.vlines(lag, 0, val, color=c, linewidth=1.8)
        ax4.plot(lag, val, "o", color=c, markersize=4)
    ax4.set_title("ACF Kuadrat Residual (ε_t²) — Bukti Efek ARCH/GARCH", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Lag (Jam)")
    ax4.set_ylabel("ACF(ε_t²)")
    ax4.grid(True, alpha=0.5)
    ax4.legend(loc="upper right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)

    fig.suptitle("Filter Eksekusi & Audit Residual Model AR(1) — BTC/USDT 1H", fontsize=13.5, fontweight="bold", y=0.96)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"\nSaved PNG : {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
