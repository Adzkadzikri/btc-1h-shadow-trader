from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

DATA_DIR = Path(__file__).resolve().parent
LOG_RET_CSV = DATA_DIR / "btc_usdt_1h_5y_log_return.csv"
OUT_PNG = DATA_DIR / "btc_1h_acf_pacf.png"
MAX_LAG = 48


def plot_corr(ax, lags, vals, conf, title, bar_color):
    ax.axhline(0.0, color="#94a3b8", linewidth=0.8)
    ax.axhspan(-conf, conf, color="#334155", alpha=0.45, label=f"95% CI (±{conf:.4f})")
    ax.axhline(conf, color="#64748b", linestyle="--", linewidth=0.8)
    ax.axhline(-conf, color="#64748b", linestyle="--", linewidth=0.8)

    sig_mask = np.abs(vals) > conf
    # Plot non-significant vs significant stems
    for lag, val, is_sig in zip(lags[1:], vals[1:], sig_mask[1:]):
        c = "#f43f5e" if is_sig else bar_color
        ax.vlines(lag, 0, val, color=c, linewidth=1.6, alpha=0.9)
        ax.plot(lag, val, "o", color=c, markersize=3.8)

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Lag (Jam)")
    ax.set_ylabel("Korelasi")
    ax.set_xlim(0, MAX_LAG + 1)
    ax.grid(True, alpha=0.5)
    ax.legend(loc="upper right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)


def main():
    df = pd.read_csv(LOG_RET_CSV)
    r = df["log_return"].dropna().values
    r_sq = r ** 2
    n = len(r)
    conf = 1.96 / np.sqrt(n)

    acf_r = acf(r, nlags=MAX_LAG, fft=True)
    pacf_r = pacf(r, nlags=MAX_LAG, method="ywm")

    acf_sq = acf(r_sq, nlags=MAX_LAG, fft=True)
    pacf_sq = pacf(r_sq, nlags=MAX_LAG, method="ywm")

    lags = np.arange(MAX_LAG + 1)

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

    plot_corr(axes[0, 0], lags, acf_r, conf, "ACF — Log Return 1 Jam (Mean Equation)", "#38bdf8")
    plot_corr(axes[0, 1], lags, pacf_r, conf, "PACF — Log Return 1 Jam (Mean Equation)", "#34d399")
    plot_corr(axes[1, 0], lags, acf_sq, conf, "ACF — Squared Log Return (Volatilitas / ARCH)", "#fb923c")
    plot_corr(axes[1, 1], lags, pacf_sq, conf, "PACF — Squared Log Return (Volatilitas / GARCH)", "#c084fc")

    fig.suptitle(
        f"Identifikasi Pola ACF & PACF — BTC/USDT 1H (N={n:,}, Lag 1–{MAX_LAG} Jam)",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )

    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=180)
    plt.close(fig)

    # Print diagnostic summary
    sig_acf_r = [(int(i), float(acf_r[i])) for i in range(1, MAX_LAG + 1) if abs(acf_r[i]) > conf]
    sig_pacf_r = [(int(i), float(pacf_r[i])) for i in range(1, MAX_LAG + 1) if abs(pacf_r[i]) > conf]
    sig_acf_sq = [(int(i), float(acf_sq[i])) for i in range(1, MAX_LAG + 1) if abs(acf_sq[i]) > conf]
    sig_pacf_sq = [(int(i), float(pacf_sq[i])) for i in range(1, MAX_LAG + 1) if abs(pacf_sq[i]) > conf]

    lb_r = acorr_ljungbox(r, lags=[1, 6, 12, 24, 48], return_df=True)
    lb_sq = acorr_ljungbox(r_sq, lags=[1, 6, 12, 24, 48], return_df=True)

    print(f"Saved PNG       : {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")
    print(f"95% CI          : ±{conf:.5f}")
    print(f"Sig ACF (r)     : {sig_acf_r[:10]} (total {len(sig_acf_r)}/{MAX_LAG})")
    print(f"Sig PACF (r)    : {sig_pacf_r[:10]} (total {len(sig_pacf_r)}/{MAX_LAG})")
    print(f"Sig ACF (r^2)   : {len(sig_acf_sq)}/{MAX_LAG} lags; top 5 = {sorted(sig_acf_sq, key=lambda x: -abs(x[1]))[:5]}")
    print(f"Sig PACF (r^2)  : {len(sig_pacf_sq)}/{MAX_LAG} lags; top 5 = {sorted(sig_pacf_sq, key=lambda x: -abs(x[1]))[:5]}")
    print("\nLjung-Box (Log Return):")
    print(lb_r.to_string())
    print("\nLjung-Box (Squared Log Return):")
    print(lb_sq.to_string())


if __name__ == "__main__":
    main()
