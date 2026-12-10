from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent
CLEAN_CSV = DATA_DIR / "btc_usdt_1h_5y_clean.csv"
OUT_PNG = DATA_DIR / "btc_1h_breakout_v3_audit.png"


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    high, low, close = df["high"], df["low"], df["close"]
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

    df["dh_24"] = high.rolling(24).max()
    df["dl_24"] = low.rolling(24).min()
    df["dmid_24"] = 0.5 * (df["dh_24"] + df["dl_24"])
    return df


def run_strategy(
    df_seg: pd.DataFrame,
    mode: str = "baseline",
    direction: str = "both",
    risk_target: float = 0.0125,
    max_weight: float = 1.0,
    fee_bps: float = 5.0,
):
    """
    Entry signal (causal, at i-1):
      - atr_regime_pct[i-1] < 0.70
      - vol_ratio[i-1] > 1.5
      - Long: close[i-1] > dh_24[i-2]
      - Short: close[i-1] < dl_24[i-2]
    Modes:
      - baseline: 100% fixed size, fixed 72h exit
      - vol_fixed72: Inverse-ATR vol-targeted sizing (risk_target / (2.0 * atr_pct)), fixed 72h exit
      - early_inval: Inverse-ATR sizing + close re-entering Donchian channel (dh_24/dl_24) invalidation + 2.0 ATR stop + max 72h
      - asym_trail: Inverse-ATR sizing + 2.0 ATR initial stop + 3.5 ATR trailing stop once profit > 1.5 ATR + max 72h
    """
    opens = df_seg["open"].values
    highs = df_seg["high"].values
    lows = df_seg["low"].values
    closes = df_seg["close"].values
    atrs = df_seg["atr_14"].values
    atr_pcts = df_seg["atr_pct"].values
    regs = df_seg["atr_regime_pct"].values
    vols = df_seg["vol_ratio"].values
    dh = df_seg["dh_24"].values
    dl = df_seg["dl_24"].values
    dmid = df_seg["dmid_24"].values

    n = len(closes)
    bar_rets = np.zeros(n, dtype=float)
    trade_nets = []
    trade_weighted_nets = []
    weights = []
    fee_rt = (2.0 * fee_bps) / 10000.0
    next_free_idx = 2

    for i in range(2, n - 1):
        if i < next_free_idx:
            continue

        reg = regs[i - 1]
        v_rat = vols[i - 1]
        c_prev = closes[i - 1]
        atr_prev = atrs[i - 1]
        atr_pct_prev = atr_pcts[i - 1]
        dh_prev2 = dh[i - 2]
        dl_prev2 = dl[i - 2]

        if (
            np.isnan(reg) or np.isnan(v_rat) or np.isnan(atr_prev)
            or np.isnan(dh_prev2) or np.isnan(dl_prev2) or atr_prev <= 0
        ):
            continue

        side = 0
        if reg < 0.70 and v_rat > 1.5:
            if c_prev > dh_prev2 and direction in ("both", "long"):
                side = 1
            elif c_prev < dl_prev2 and direction in ("both", "short"):
                side = -1

        if side == 0:
            continue

        entry_px = opens[i]
        # Position sizing
        if mode == "baseline":
            w = 1.0
        else:
            # Target risk_target equity at 2.0 * ATR stop distance
            stop_dist_pct = 2.0 * atr_pct_prev
            w = min(max_weight, risk_target / stop_dist_pct) if stop_dist_pct > 0 else max_weight

        max_exit_idx = min(i + 71, n - 1)
        exit_idx = max_exit_idx
        exit_px = closes[exit_idx]

        if mode == "early_inval":
            init_stop = entry_px - 2.0 * atr_prev if side == 1 else entry_px + 2.0 * atr_prev
            for j in range(i, max_exit_idx + 1):
                if side == 1:
                    if lows[j] <= init_stop:
                        exit_idx = j
                        exit_px = opens[j] if opens[j] < init_stop else init_stop
                        break
                    # Early invalidation: close drops back below Donchian midpoint (failed breakout)
                    if j > i and closes[j] < dmid[j]:
                        exit_idx = j
                        exit_px = closes[j]
                        break
                else:
                    if highs[j] >= init_stop:
                        exit_idx = j
                        exit_px = opens[j] if opens[j] > init_stop else init_stop
                        break
                    if j > i and closes[j] > dmid[j]:
                        exit_idx = j
                        exit_px = closes[j]
                        break

        elif mode == "asym_trail":
            if side == 1:
                stop_px = entry_px - 2.0 * atr_prev
                peak_px = entry_px
                trailing_active = False
                for j in range(i, max_exit_idx + 1):
                    if lows[j] <= stop_px:
                        exit_idx = j
                        exit_px = opens[j] if opens[j] < stop_px else stop_px
                        break
                    if highs[j] > peak_px:
                        peak_px = highs[j]
                    if peak_px - entry_px >= 1.5 * atr_prev:
                        trailing_active = True
                    if trailing_active:
                        stop_px = max(stop_px, peak_px - 3.5 * atrs[j])
            else:
                stop_px = entry_px + 2.0 * atr_prev
                trough_px = entry_px
                trailing_active = False
                for j in range(i, max_exit_idx + 1):
                    if highs[j] >= stop_px:
                        exit_idx = j
                        exit_px = opens[j] if opens[j] > stop_px else stop_px
                        break
                    if lows[j] < trough_px:
                        trough_px = lows[j]
                    if entry_px - trough_px >= 1.5 * atr_prev:
                        trailing_active = True
                    if trailing_active:
                        stop_px = min(stop_px, trough_px + 3.5 * atrs[j])

        gross_r = (exit_px - entry_px) / entry_px if side == 1 else (entry_px - exit_px) / entry_px
        net_unweighted = gross_r - fee_rt
        net_weighted = w * net_unweighted

        trade_nets.append(net_unweighted)
        trade_weighted_nets.append(net_weighted)
        weights.append(w)
        bar_rets[exit_idx] += net_weighted
        next_free_idx = exit_idx + 1

    if not trade_weighted_nets:
        return None

    tn = np.array(trade_weighted_nets)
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
        "avg_weight": float(np.mean(weights) * 100.0),
        "win_rate": float(np.mean(tn > 0) * 100.0),
        "avg_net_bps": float(np.mean(tn) * 10000.0),
        "net_cum": float((np.prod(1.0 + tn) - 1.0) * 100.0),
        "sharpe": sharpe,
        "max_dd": max_dd,
        "pf": pf,
        "eq": eq,
    }


def print_row(label: str, res: dict):
    if res is None:
        print(f"{label:42s} | No trades")
        return
    print(
        f"{label:42s} | Trd: {res['n_trades']:3d} | AvgW: {res['avg_weight']:5.1f}% | "
        f"WR: {res['win_rate']:5.2f}% | AvgNet: {res['avg_net_bps']:+6.2f} bps | "
        f"NetCum: {res['net_cum']:+7.2f}% | SR: {res['sharpe']:+5.2f} | "
        f"MDD: {res['max_dd']:6.2f}% | PF: {res['pf']:.2f}"
    )


def main():
    df = pd.read_csv(CLEAN_CSV)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    df = prepare_data(df)

    split = int(len(df) * 0.8)
    train_df = df.iloc[:split].reset_index(drop=True)
    test_df = df.iloc[split:].reset_index(drop=True)

    modes = [
        ("baseline", "1. Baseline (Fixed 100%, Fixed 72h)"),
        ("vol_fixed72", "2. Vol-Target (1.25% Risk) + Fixed 72h"),
        ("early_inval", "3. Vol-Target + Early Inval (Mid) + 72h"),
        ("asym_trail", "4. Vol-Target + Asym Trail (2/3.5 ATR)"),
    ]

    for seg_name, seg in [("IN-SAMPLE (80%)", train_df), ("OUT-OF-SAMPLE (20%)", test_df)]:
        print(f"\n=== {seg_name} — PERBANDINGAN SIZING & EXIT (Both Directions) ===")
        for m_key, m_lbl in modes:
            res = run_strategy(seg, mode=m_key, direction="both")
            print_row(m_lbl, res)

    # Pick best non-baseline mode by In-Sample Sharpe for Long vs Short breakdown
    is_scores = {m_key: run_strategy(train_df, mode=m_key, direction="both")["sharpe"] for m_key, _ in modes[1:]}
    best_mode = max(is_scores, key=is_scores.get)
    best_lbl = dict(modes)[best_mode]
    print(f"\n=== PEMISAHAN ARAH LONG vs SHORT ({best_lbl}) ===")
    for seg_name, seg in [("IN-SAMPLE (80%)", train_df), ("OUT-OF-SAMPLE (20%)", test_df)]:
        print(f"--- {seg_name} ---")
        for d in ["both", "long", "short"]:
            res = run_strategy(seg, mode=best_mode, direction=d)
            print_row(f"Direction: {d.upper()}", res)

    # Also check baseline Long vs Short in OOS for clarity
    print("\n--- OUT-OF-SAMPLE (Baseline Fixed 100%, Fixed 72h) Long vs Short ---")
    for d in ["both", "long", "short"]:
        res = run_strategy(test_df, mode="baseline", direction=d)
        print_row(f"Baseline {d.upper()}", res)

    # Plot OOS comparison
    oos_base = run_strategy(test_df, mode="baseline", direction="both")
    oos_vol = run_strategy(test_df, mode="vol_fixed72", direction="both")
    oos_best = run_strategy(test_df, mode=best_mode, direction="both")
    oos_long = run_strategy(test_df, mode=best_mode, direction="long")
    oos_short = run_strategy(test_df, mode=best_mode, direction="short")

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

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 9.5), dpi=180)
    plt.subplots_adjust(hspace=0.32)
    dates = test_df["timestamp_utc"]

    ax1 = axes[0]
    bh_eq = (test_df["close"] / test_df["close"].iloc[0]).values
    ax1.plot(dates, bh_eq, color="#64748b", linewidth=1.0, alpha=0.75, label=f"Buy & Hold ({(bh_eq[-1]-1)*100:+.2f}%)")
    ax1.plot(dates, oos_base["eq"], color="#f43f5e", linewidth=1.2, label=f"Baseline Fixed 100% ({oos_base['net_cum']:+.2f}%, MDD={oos_base['max_dd']:.1f}%)")
    ax1.plot(dates, oos_vol["eq"], color="#38bdf8", linewidth=1.3, label=f"Vol-Target + Fixed 72h ({oos_vol['net_cum']:+.2f}%, MDD={oos_vol['max_dd']:.1f}%)")
    ax1.plot(dates, oos_best["eq"], color="#34d399", linewidth=1.5, label=f"{best_lbl} ({oos_best['net_cum']:+.2f}%, PF={oos_best['pf']:.2f}, MDD={oos_best['max_dd']:.1f}%)")
    ax1.axhline(1.0, color="#475569", linestyle=":", linewidth=0.9)
    ax1.set_title("Out-of-Sample: Dampak Vol-Targeted Sizing & Asymmetric Exit (DC(24), Reg<0.70, Vol>1.5)", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Ekuitas Bersih (Start = 1.0)")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)

    ax2 = axes[1]
    ax2.plot(dates, oos_best["eq"], color="#facc15", linewidth=1.4, label=f"Combined ({oos_best['net_cum']:+.2f}%, PF={oos_best['pf']:.2f})")
    ax2.plot(dates, oos_long["eq"], color="#34d399", linewidth=1.3, label=f"Long-Only Breakout ({oos_long['net_cum']:+.2f}%, PF={oos_long['pf']:.2f})")
    ax2.plot(dates, oos_short["eq"], color="#f472b6", linewidth=1.3, label=f"Short-Only Breakdown ({oos_short['net_cum']:+.2f}%, PF={oos_short['pf']:.2f})")
    ax2.axhline(1.0, color="#475569", linestyle=":", linewidth=0.9)
    ax2.set_title(f"Out-of-Sample: Dekomposisi Long Breakout vs Short Breakdown ({best_lbl})", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Ekuitas Bersih (Start = 1.0)")
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)

    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"\nSaved PNG : {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
