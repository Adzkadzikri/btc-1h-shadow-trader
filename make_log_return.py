from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
from statsmodels.tsa.stattools import adfuller

DATA_DIR = Path(__file__).resolve().parent
CLEAN_CSV = DATA_DIR / "btc_usdt_1h_5y_clean.csv"
OUT_CSV = DATA_DIR / "btc_usdt_1h_5y_log_return.csv"
OUT_PNG = DATA_DIR / "btc_1h_log_return_stationarity.png"


def main():
    df = pd.read_csv(CLEAN_CSV)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    # Compute 1-hour log return: r_t = ln(P_t / P_{t-1})
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df["log_return_pct"] = df["log_return"] * 100.0

    # Drop the first row (NaN log_return)
    df_ret = df.dropna(subset=["log_return"]).copy().reset_index(drop=True)

    # Save stationary dataset
    out_cols = [
        "timestamp_utc",
        "open_time_ms",
        "close",
        "log_return",
        "log_return_pct",
        "volume",
        "trades",
        "is_imputed",
    ]
    save_df = df_ret[out_cols].copy()
    save_df["timestamp_utc"] = save_df["timestamp_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
    save_df.to_csv(OUT_CSV, index=False)

    # Stationarity tests (ADF)
    adf_price = adfuller(df_ret["close"].values, maxlag=24, autolag="AIC")
    adf_ret = adfuller(df_ret["log_return"].values, maxlag=24, autolag="AIC")

    # Summary statistics of log_return
    r = df_ret["log_return"].values
    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1))
    skew_r = float(stats.skew(r))
    kurt_r = float(stats.kurtosis(r))  # excess kurtosis
    min_r = float(np.min(r))
    max_r = float(np.max(r))

    # Rolling 30-day (720h) mean & volatility
    roll_mean = df_ret["log_return"].rolling(720).mean()
    roll_vol = df_ret["log_return"].rolling(720).std()

    # Plotting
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

    fig = plt.figure(figsize=(15, 10), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.32, wspace=0.22)

    dates = df_ret["timestamp_utc"]

    # Panel 1: Raw Close Price (Non-Stationary)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(dates, df_ret["close"], color="#38bdf8", linewidth=0.9)
    ax1.set_title(
        f"Harga Penutupan BTC/USDT (Non-Stasioner)\nADF stat = {adf_price[0]:.2f}, p-value = {adf_price[1]:.4f}",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Harga (USDT)")
    ax1.grid(True, alpha=0.6)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Panel 2: 1h Log Return (Stationary)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(dates, df_ret["log_return"], color="#34d399", linewidth=0.45, alpha=0.85)
    ax2.axhline(mean_r, color="#facc15", linestyle="--", linewidth=1.0, label=f"Mean = {mean_r:.2e}")
    ax2.set_title(
        f"Log Return 1 Jam BTC/USDT (Stasioner)\nADF stat = {adf_ret[0]:.2f}, p-value = {adf_ret[1]:.2e}",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.set_ylabel("Log Return ln(Pt / Pt-1)")
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=9)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Panel 3: Distribution of Log Returns vs Normal
    ax3 = fig.add_subplot(gs[1, 0])
    clipped = np.clip(r, -0.05, 0.05)
    ax3.hist(clipped, bins=140, density=True, color="#818cf8", alpha=0.72, edgecolor="none", label="Empiris (clipped ±0.05)")
    x_grid = np.linspace(-0.05, 0.05, 400)
    ax3.plot(x_grid, stats.norm.pdf(x_grid, mean_r, std_r), color="#f472b6", linewidth=1.6, label="Normal Fit")
    ax3.set_title("Distribusi Log Return 1 Jam", fontsize=11, fontweight="bold", pad=10)
    ax3.set_xlabel("Log Return")
    ax3.set_ylabel("Density")
    ax3.grid(True, alpha=0.6)
    ax3.legend(loc="upper right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=9)
    stats_text = (
        f"N = {len(r):,}\n"
        f"Std = {std_r:.5f}\n"
        f"Skew = {skew_r:.2f}\n"
        f"Ex. Kurt = {kurt_r:.2f}\n"
        f"Min = {min_r:.4f}\n"
        f"Max = {max_r:.4f}"
    )
    ax3.text(
        0.03,
        0.95,
        stats_text,
        transform=ax3.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#1e293b", edgecolor="#475569", alpha=0.9),
    )

    # Panel 4: Rolling 30-Day (720h) Mean & Volatility
    ax4 = fig.add_subplot(gs[1, 1])
    l1 = ax4.plot(dates, roll_vol, color="#fb923c", linewidth=1.0, label="Rolling Std (720h)")
    ax4.set_ylabel("Rolling Std (Volatilitas)", color="#fb923c")
    ax4.tick_params(axis="y", labelcolor="#fb923c")
    ax4.grid(True, alpha=0.6)
    ax4.xaxis.set_major_locator(mdates.YearLocator())
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    ax4_r = ax4.twinx()
    l2 = ax4_r.plot(dates, roll_mean, color="#22d3ee", linewidth=0.9, alpha=0.9, label="Rolling Mean (720h)")
    ax4_r.axhline(0.0, color="#64748b", linestyle=":", linewidth=0.9)
    ax4_r.set_ylabel("Rolling Mean", color="#22d3ee")
    ax4_r.tick_params(axis="y", labelcolor="#22d3ee")
    ax4_r.spines["top"].set_visible(False)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax4.legend(lines, labels, loc="upper right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=9)
    ax4.set_title("Stasioneritas Rata-rata & Klaster Volatilitas (Window 720 Jam)", fontsize=11, fontweight="bold", pad=10)

    fig.suptitle(
        "Transformasi Harga BTC/USDT ke Log Return (1H, 5 Tahun: 2021–2026)",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )

    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=180)
    plt.close(fig)

    print(f"Saved log return CSV : {OUT_CSV} ({len(save_df)} rows, {OUT_CSV.stat().st_size} bytes)")
    print(f"Saved PNG chart      : {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")
    print(f"ADF Close Price      : stat={adf_price[0]:.4f}, p-value={adf_price[1]:.6f}")
    print(f"ADF Log Return       : stat={adf_ret[0]:.4f}, p-value={adf_ret[1]:.6e}")
    print(f"Log Return Stats     : mean={mean_r:.6e}, std={std_r:.6f}, skew={skew_r:.3f}, ex_kurt={kurt_r:.2f}, min={min_r:.5f}, max={max_r:.5f}")


if __name__ == "__main__":
    main()
