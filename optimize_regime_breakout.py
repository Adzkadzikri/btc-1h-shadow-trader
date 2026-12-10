from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent
CLEAN_CSV = DATA_DIR / "btc_usdt_1h_5y_clean.csv"
OUT_PNG = DATA_DIR / "btc_1h_regime_breakout_optimized.png"


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    high, low, close, open_ = df["high"], df["low"], df["close"], df["open"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    df["atr_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["atr_pct"] = df["atr_14"] / close
    df["atr_regime_pct"] = df["atr_pct"].rolling(720, min_periods=168).rank(pct=True)

    df["vol_ma_24"] = df["volume"].rolling(24).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma_24"].replace(0, np.nan)
    df["taker_buy_ratio"] = df["taker_buy_base_volume"] / df["volume"].replace(0, np.nan)
    df["ema_200"] = close.ewm(span=200, adjust=False).mean()

    for n in [24, 48, 72]:
        df[f"dh_{n}"] = high.rolling(n).max()
        df[f"dl_{n}"] = low.rolling(n).min()

    return df


def backtest_breakout(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atrs: np.ndarray,
    regs: np.ndarray,
    vols: np.ndarray,
    tbrs: np.ndarray,
    ema200: np.ndarray,
    dh: np.ndarray,
    dl: np.ndarray,
    reg_max: float,
    vol_min: float,
    tbr_edge: float,
    use_ema: bool,
    trail_atr: float,
    max_hold: int,
    fee_bps: float = 5.0,
):
    n = len(closes)
    # Vectorized signal generation (for bar i, condition uses i-1 and i-2)
    reg_p = np.roll(regs, 1)
    vol_p = np.roll(vols, 1)
    tbr_p = np.roll(tbrs, 1)
    c_p = np.roll(closes, 1)
    atr_p = np.roll(atrs, 1)
    ema_p = np.roll(ema200, 1)
    dh_p2 = np.roll(dh, 2)
    dl_p2 = np.roll(dl, 2)

    valid = (
        (np.arange(n) >= 2)
        & (np.arange(n) < n - 1)
        & ~np.isnan(reg_p) & ~np.isnan(vol_p) & ~np.isnan(tbr_p)
        & ~np.isnan(atr_p) & ~np.isnan(dh_p2) & ~np.isnan(dl_p2)
        & (atr_p > 0)
        & (reg_p < reg_max)
        & (vol_p > vol_min)
    )

    long_sig = valid & (c_p > dh_p2) & (tbr_p > (0.5 + tbr_edge))
    short_sig = valid & (c_p < dl_p2) & (tbr_p < (0.5 - tbr_edge))
    if use_ema:
        long_sig &= (c_p > ema_p)
        short_sig &= (c_p < ema_p)

    sig_indices = np.where(long_sig | short_sig)[0]
    if len(sig_indices) < 20:
        return None

    bar_rets = np.zeros(n, dtype=float)
    trade_nets = []
    fee_rt = (2.0 * fee_bps) / 10000.0
    next_free_idx = 0

    for i in sig_indices:
        if i < next_free_idx:
            continue
        side = 1 if long_sig[i] else -1
        entry_px = opens[i]
        exit_idx = min(i + max_hold - 1, n - 1)
        exit_px = closes[exit_idx]
        atr_prev = atr_p[i]

        if trail_atr > 0:
            if side == 1:
                peak_px = entry_px
                stop_px = entry_px - trail_atr * atr_prev
                for j in range(i, exit_idx + 1):
                    if lows[j] <= stop_px:
                        exit_idx = j
                        exit_px = opens[j] if opens[j] < stop_px else stop_px
                        break
                    if highs[j] > peak_px:
                        peak_px = highs[j]
                        stop_px = max(stop_px, peak_px - trail_atr * atrs[j])
            else:
                trough_px = entry_px
                stop_px = entry_px + trail_atr * atr_prev
                for j in range(i, exit_idx + 1):
                    if highs[j] >= stop_px:
                        exit_idx = j
                        exit_px = opens[j] if opens[j] > stop_px else stop_px
                        break
                    if lows[j] < trough_px:
                        trough_px = lows[j]
                        stop_px = min(stop_px, trough_px + trail_atr * atrs[j])

        gross_r = (exit_px - entry_px) / entry_px if side == 1 else (entry_px - exit_px) / entry_px
        net_r = gross_r - fee_rt
        trade_nets.append(net_r)
        bar_rets[exit_idx] += net_r
        next_free_idx = exit_idx + 1

    if len(trade_nets) < 20:
        return None

    tn = np.array(trade_nets)
    win_rate = float(np.mean(tn > 0) * 100.0)
    avg_bps = float(np.mean(tn) * 10000.0)
    net_cum = float((np.prod(1.0 + tn) - 1.0) * 100.0)
    eq = np.cumprod(1.0 + bar_rets)
    peak = np.maximum.accumulate(eq)
    max_dd = float(np.min((eq - peak) / peak) * 100.0)
    std_b = float(np.std(bar_rets, ddof=1))
    sharpe = float(np.mean(bar_rets) / std_b * np.sqrt(8760.0)) if std_b > 0 else 0.0

    gains = float(np.sum(tn[tn > 0]))
    losses = float(np.abs(np.sum(tn[tn < 0])))
    pf = gains / losses if losses > 0 else 0.0

    return {
        "n_trades": len(tn),
        "win_rate": win_rate,
        "avg_bps": avg_bps,
        "net_cum": net_cum,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "pf": pf,
        "eq": eq,
    }


def extract_arrays(seg: pd.DataFrame, n_donchian: int):
    return (
        seg["open"].values,
        seg["high"].values,
        seg["low"].values,
        seg["close"].values,
        seg["atr_14"].values,
        seg["atr_regime_pct"].values,
        seg["vol_ratio"].values,
        seg["taker_buy_ratio"].values,
        seg["ema_200"].values,
        seg[f"dh_{n_donchian}"].values,
        seg[f"dl_{n_donchian}"].values,
    )


def main():
    df = pd.read_csv(CLEAN_CSV)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    df = prepare_data(df)

    split = int(len(df) * 0.8)
    train_df = df.iloc[:split].reset_index(drop=True)
    test_df = df.iloc[split:].reset_index(drop=True)

    grid = list(itertools.product(
        [24, 48, 72],       # donchian_n
        [0.55, 0.70, 1.01], # reg_max
        [1.2, 1.5],         # vol_min
        [0.0, 0.02],        # tbr_edge
        [False, True],      # use_ema
        [0.0, 2.5, 3.5],    # trail_atr
        [24, 48, 72],       # max_hold
    ))

    print(f"Running In-Sample Grid Search ({len(grid)} combinations) on {len(train_df):,} bars...")
    is_results = []
    arr_cache = {n_d: extract_arrays(train_df, n_d) for n_d in [24, 48, 72]}

    for n_d, reg_max, vol_min, tbr_edge, use_ema, trail_atr, max_hold in grid:
        res = backtest_breakout(*arr_cache[n_d], reg_max, vol_min, tbr_edge, use_ema, trail_atr, max_hold, fee_bps=5.0)
        if res is not None:
            is_results.append({
                "donchian": n_d,
                "reg_max": reg_max,
                "vol_min": vol_min,
                "tbr_edge": tbr_edge,
                "use_ema": use_ema,
                "trail_atr": trail_atr,
                "max_hold": max_hold,
                **{k: v for k, v in res.items() if k != "eq"},
            })

    res_df = pd.DataFrame(is_results).sort_values("sharpe", ascending=False).reset_index(drop=True)
    print("\n=== TOP 8 IN-SAMPLE CONFIGURATIONS (Sorted by Sharpe, Fee=5 bps/side) ===")
    cols = ["donchian", "reg_max", "vol_min", "tbr_edge", "use_ema", "trail_atr", "max_hold", "n_trades", "win_rate", "avg_bps", "net_cum", "sharpe", "max_dd", "pf"]
    print(res_df[cols].head(8).to_string(index=False))

    print(f"\n=== OUT-OF-SAMPLE (20%, N={len(test_df):,} bars) EVALUATION OF TOP 3 IN-SAMPLE ===")
    test_cache = {n_d: extract_arrays(test_df, n_d) for n_d in [24, 48, 72]}
    oos_curves = []
    for idx in range(min(3, len(res_df))):
        row = res_df.iloc[idx]
        oos = backtest_breakout(
            *test_cache[int(row["donchian"])],
            float(row["reg_max"]),
            float(row["vol_min"]),
            float(row["tbr_edge"]),
            bool(row["use_ema"]),
            float(row["trail_atr"]),
            int(row["max_hold"]),
            fee_bps=5.0,
        )
        label = (
            f"Rank #{idx+1}: DC({int(row['donchian'])}) Reg<{row['reg_max']:.2f} "
            f"Vol>{row['vol_min']:.1f} TBR+{row['tbr_edge']:.2f} EMA={row['use_ema']} "
            f"Trail={row['trail_atr']:.1f} Hold={int(row['max_hold'])}h"
        )
        if oos is not None:
            print(
                f"{label}\n"
                f"   OOS -> Trades: {oos['n_trades']:3d} | WinRate: {oos['win_rate']:5.2f}% | "
                f"AvgNet: {oos['avg_bps']:+6.2f} bps | NetCum: {oos['net_cum']:+7.2f}% | "
                f"Sharpe: {oos['sharpe']:+5.2f} | MaxDD: {oos['max_dd']:6.2f}% | PF: {oos['pf']:.2f}"
            )
            oos_curves.append((label, oos))
        else:
            print(f"{label} -> <20 trades in OOS")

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

    fig, ax = plt.subplots(figsize=(13.5, 6.5), dpi=180)
    dates = test_df["timestamp_utc"]
    bh_eq = (test_df["close"] / test_df["close"].iloc[0]).values
    ax.plot(dates, bh_eq, color="#64748b", linewidth=1.1, alpha=0.8, label=f"Buy & Hold ({(bh_eq[-1]-1)*100:+.2f}%)")

    colors = ["#34d399", "#38bdf8", "#facc15"]
    for (lbl, oos), col in zip(oos_curves, colors):
        ax.plot(dates, oos["eq"], color=col, linewidth=1.45, label=f"{lbl} ({oos['net_cum']:+.2f}%, SR={oos['sharpe']:+.2f})")

    ax.axhline(1.0, color="#475569", linestyle=":", linewidth=0.9)
    ax.set_title("Optimasi Regime Breakout (Top-3 In-Sample Diuji pada Out-of-Sample BTC/USDT 1H)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Ekuitas Bersih Setelah Fee (Start = 1.0)")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.0)

    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"\nSaved PNG : {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
