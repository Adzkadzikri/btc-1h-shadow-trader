from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent
CLEAN_CSV = DATA_DIR / "btc_usdt_1h_5y_clean.csv"
OUT_PNG = DATA_DIR / "btc_1h_strategy_v2_backtest.png"


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    vol = df["volume"].replace(0, np.nan)

    # True Range & ATR(14)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["atr_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["atr_pct"] = df["atr_14"] / close

    # Microstructure: wick ratios, body z-score, volume spike, taker buy imbalance
    candle_range = (high - low).replace(0, np.nan)
    df["lower_wick_ratio"] = (np.minimum(open_, close) - low) / candle_range
    df["upper_wick_ratio"] = (high - np.maximum(open_, close)) / candle_range
    df["body_atr"] = (close - open_) / df["atr_14"]

    df["vol_ma_24"] = df["volume"].rolling(24).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma_24"].replace(0, np.nan)
    df["taker_buy_ratio"] = df["taker_buy_base_volume"] / vol

    # Breakout & Regime features
    df["donchian_high_24"] = high.rolling(24).max()
    df["donchian_low_24"] = low.rolling(24).min()
    df["atr_regime_pct"] = df["atr_pct"].rolling(720, min_periods=168).rank(pct=True)

    return df


def summarize_trades(trades: list[dict], total_bars: int, name: str):
    if not trades:
        return {
            "name": name,
            "n_trades": 0,
            "win_rate": 0.0,
            "avg_net_bps": 0.0,
            "net_cum_pct": 0.0,
            "sharpe": 0.0,
            "max_dd_pct": 0.0,
            "eq_curve": np.ones(total_bars),
        }

    bar_rets = np.zeros(total_bars, dtype=float)
    trade_nets = []
    for tr in trades:
        net_r = tr["net_ret"]
        trade_nets.append(net_r)
        # Attribute trade return at exit bar for equity curve
        bar_rets[tr["exit_idx"]] += net_r

    trade_nets = np.array(trade_nets)
    win_rate = float(np.mean(trade_nets > 0) * 100.0)
    avg_net_bps = float(np.mean(trade_nets) * 10000.0)
    net_cum_pct = float((np.prod(1.0 + trade_nets) - 1.0) * 100.0)

    eq = np.cumprod(1.0 + bar_rets)
    peak = np.maximum.accumulate(eq)
    max_dd_pct = float(np.min((eq - peak) / peak) * 100.0)

    std_b = float(np.std(bar_rets, ddof=1))
    sharpe = float(np.mean(bar_rets) / std_b * np.sqrt(8760.0)) if std_b > 0 else 0.0

    return {
        "name": name,
        "n_trades": len(trades),
        "win_rate": win_rate,
        "avg_net_bps": avg_net_bps,
        "net_cum_pct": net_cum_pct,
        "sharpe": sharpe,
        "max_dd_pct": max_dd_pct,
        "eq_curve": eq,
    }


def run_passive_maker_mr(df_seg: pd.DataFrame, k_atr: float = 1.5, hold_h: int = 3, maker_bps: float = 1.0, exit_bps: float = 5.0):
    """
    1. Passive Maker Mean-Reversion:
    Place limit buy at open_t - k * ATR_{t-1} and limit sell at open_t + k * ATR_{t-1}.
    Conservative fill: low_t < limit_buy (or high_t > limit_sell), skip if both trigger in same bar.
    Hold until close_{t + hold_h - 1}.
    """
    trades = []
    n = len(df_seg)
    i = 1
    while i <= n - hold_h:
        atr_prev = df_seg["atr_14"].iloc[i - 1]
        if np.isnan(atr_prev) or atr_prev <= 0:
            i += 1
            continue

        op = df_seg["open"].iloc[i]
        lo = df_seg["low"].iloc[i]
        hi = df_seg["high"].iloc[i]

        lim_buy = op - k_atr * atr_prev
        lim_sell = op + k_atr * atr_prev
        buy_fill = lo < lim_buy
        sell_fill = hi > lim_sell

        if buy_fill and not sell_fill:
            exit_idx = i + hold_h - 1
            exit_px = df_seg["close"].iloc[exit_idx]
            gross_r = (exit_px - lim_buy) / lim_buy
            net_r = gross_r - (maker_bps + exit_bps) / 10000.0
            trades.append({"entry_idx": i, "exit_idx": exit_idx, "side": 1, "net_ret": net_r})
            i = exit_idx + 1
        elif sell_fill and not buy_fill:
            exit_idx = i + hold_h - 1
            exit_px = df_seg["close"].iloc[exit_idx]
            gross_r = (lim_sell - exit_px) / lim_sell
            net_r = gross_r - (maker_bps + exit_bps) / 10000.0
            trades.append({"entry_idx": i, "exit_idx": exit_idx, "side": -1, "net_ret": net_r})
            i = exit_idx + 1
        else:
            i += 1
    return trades


def run_state_conditioned_mr(df_seg: pd.DataFrame, hold_h: int = 3, fee_bps: float = 5.0):
    """
    2. State-Conditioned Mean-Reversion:
    Detect liquidation cascade absorption at t-1:
    - Long: body_atr_{t-1} < -1.2, vol_ratio_{t-1} > 1.8, lower_wick_ratio_{t-1} > 0.30
    - Short: body_atr_{t-1} > +1.2, vol_ratio_{t-1} > 1.8, upper_wick_ratio_{t-1} > 0.30
    Enter at open_t, hold for hold_h bars.
    """
    trades = []
    n = len(df_seg)
    i = 1
    while i <= n - hold_h:
        b_atr = df_seg["body_atr"].iloc[i - 1]
        v_rat = df_seg["vol_ratio"].iloc[i - 1]
        lw = df_seg["lower_wick_ratio"].iloc[i - 1]
        uw = df_seg["upper_wick_ratio"].iloc[i - 1]

        if np.isnan(b_atr) or np.isnan(v_rat):
            i += 1
            continue

        long_sig = (b_atr < -1.2) and (v_rat > 1.8) and (lw > 0.30)
        short_sig = (b_atr > 1.2) and (v_rat > 1.8) and (uw > 0.30)

        if long_sig:
            entry_px = df_seg["open"].iloc[i]
            exit_idx = i + hold_h - 1
            exit_px = df_seg["close"].iloc[exit_idx]
            net_r = (exit_px - entry_px) / entry_px - (2.0 * fee_bps) / 10000.0
            trades.append({"entry_idx": i, "exit_idx": exit_idx, "side": 1, "net_ret": net_r})
            i = exit_idx + 1
        elif short_sig:
            entry_px = df_seg["open"].iloc[i]
            exit_idx = i + hold_h - 1
            exit_px = df_seg["close"].iloc[exit_idx]
            net_r = (entry_px - exit_px) / entry_px - (2.0 * fee_bps) / 10000.0
            trades.append({"entry_idx": i, "exit_idx": exit_idx, "side": -1, "net_ret": net_r})
            i = exit_idx + 1
        else:
            i += 1
    return trades


def run_regime_breakout(df_seg: pd.DataFrame, hold_h: int = 4, fee_bps: float = 5.0):
    """
    3. Regime-Filtered Breakout / Momentum:
    In low/normal volatility regime (atr_regime_pct_{t-1} < 0.65):
    - Long: close_{t-1} > donchian_high_24_{t-2}, vol_ratio_{t-1} > 1.5, taker_buy_ratio_{t-1} > 0.52
    - Short: close_{t-1} < donchian_low_24_{t-2}, vol_ratio_{t-1} > 1.5, taker_buy_ratio_{t-1} < 0.48
    Enter at open_t, hold for hold_h bars.
    """
    trades = []
    n = len(df_seg)
    i = 2
    while i <= n - hold_h:
        reg = df_seg["atr_regime_pct"].iloc[i - 1]
        c_prev = df_seg["close"].iloc[i - 1]
        dh_prev2 = df_seg["donchian_high_24"].iloc[i - 2]
        dl_prev2 = df_seg["donchian_low_24"].iloc[i - 2]
        v_rat = df_seg["vol_ratio"].iloc[i - 1]
        tb_rat = df_seg["taker_buy_ratio"].iloc[i - 1]

        if any(np.isnan(x) for x in [reg, dh_prev2, dl_prev2, v_rat, tb_rat]):
            i += 1
            continue

        if reg < 0.65 and v_rat > 1.5:
            if c_prev > dh_prev2 and tb_rat > 0.52:
                entry_px = df_seg["open"].iloc[i]
                exit_idx = i + hold_h - 1
                exit_px = df_seg["close"].iloc[exit_idx]
                net_r = (exit_px - entry_px) / entry_px - (2.0 * fee_bps) / 10000.0
                trades.append({"entry_idx": i, "exit_idx": exit_idx, "side": 1, "net_ret": net_r})
                i = exit_idx + 1
                continue
            elif c_prev < dl_prev2 and tb_rat < 0.48:
                entry_px = df_seg["open"].iloc[i]
                exit_idx = i + hold_h - 1
                exit_px = df_seg["close"].iloc[exit_idx]
                net_r = (entry_px - exit_px) / entry_px - (2.0 * fee_bps) / 10000.0
                trades.append({"entry_idx": i, "exit_idx": exit_idx, "side": -1, "net_ret": net_r})
                i = exit_idx + 1
                continue
        i += 1
    return trades


def main():
    df = pd.read_csv(CLEAN_CSV)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    df = compute_features(df)

    # Same 80/20 chronological split as AR(1) audit
    split = int(len(df) * 0.8)
    train_df = df.iloc[:split].reset_index(drop=True)
    test_df = df.iloc[split:].reset_index(drop=True)

    for label, seg in [("IN-SAMPLE (80%)", train_df), ("OUT-OF-SAMPLE (20%)", test_df)]:
        print(f"\n=== {label} (N={len(seg):,} bars) ===")
        t_maker = run_passive_maker_mr(seg, k_atr=1.5, hold_h=3, maker_bps=1.0, exit_bps=5.0)
        t_state = run_state_conditioned_mr(seg, hold_h=3, fee_bps=5.0)
        t_break = run_regime_breakout(seg, hold_h=4, fee_bps=5.0)

        s_maker = summarize_trades(t_maker, len(seg), "1. Passive Maker MR (1.5 ATR, 3h)")
        s_state = summarize_trades(t_state, len(seg), "2. State-Conditioned MR (Cascade, 3h)")
        s_break = summarize_trades(t_break, len(seg), "3. Regime Breakout (Compression, 4h)")

        for s in [s_maker, s_state, s_break]:
            print(
                f"{s['name']:38s} | Trades: {s['n_trades']:4d} | WinRate: {s['win_rate']:5.2f}% | "
                f"AvgNet: {s['avg_net_bps']:+6.2f} bps | NetCum: {s['net_cum_pct']:+7.2f}% | "
                f"Sharpe: {s['sharpe']:+5.2f} | MaxDD: {s['max_dd_pct']:6.2f}%"
            )

        if label.startswith("OUT-OF-SAMPLE"):
            oos_summaries = [s_maker, s_state, s_break]

    # Plot Out-of-Sample Equity Curves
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

    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=180)
    dates = test_df["timestamp_utc"]
    bh_eq = (test_df["close"] / test_df["close"].iloc[0]).values
    ax.plot(dates, bh_eq, color="#64748b", linewidth=1.1, alpha=0.8, label="Buy & Hold (OOS)")

    colors = ["#38bdf8", "#34d399", "#facc15"]
    for s, col in zip(oos_summaries, colors):
        ax.plot(dates, s["eq_curve"], color=col, linewidth=1.4, label=f"{s['name']} ({s['net_cum_pct']:+.2f}%)")

    ax.axhline(1.0, color="#475569", linestyle=":", linewidth=0.9)
    ax.set_title("Out-of-Sample Backtest: 3 Peningkatan Strategi 1–5 Jam (BTC/USDT 1H)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylabel("Ekuitas Bersih Setelah Fee (Start = 1.0)")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=9.5)

    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"\nSaved PNG : {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
