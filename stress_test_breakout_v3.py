from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent
CLEAN_CSV = DATA_DIR / "btc_usdt_1h_5y_clean.csv"
FUND_CSV = DATA_DIR / "btc_usdt_funding_rate_5y.csv"
OUT_PNG = DATA_DIR / "btc_1h_breakout_stress_test.png"

DC_LIST = [20, 22, 24, 26, 28]
HOLD_LIST = [48, 60, 72, 84, 96]


def prepare_data() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_CSV)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    fund = pd.read_csv(FUND_CSV)
    fund["timestamp_utc"] = pd.to_datetime(fund["timestamp_utc"], utc=True)
    mean_fund = float(fund["funding_rate"].mean())

    df = df.merge(fund[["timestamp_utc", "funding_rate"]], on="timestamp_utc", how="left")
    # 8h funding applies only at 00:00, 08:00, 16:00 UTC; fill missing Dec 2026 8h slots with historical mean
    is_8h = df["timestamp_utc"].dt.hour.isin([0, 8, 16])
    df["funding_8h"] = 0.0
    df.loc[is_8h, "funding_8h"] = df.loc[is_8h, "funding_rate"].fillna(mean_fund)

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

    for dc in DC_LIST:
        dh = high.rolling(dc).max()
        dl = low.rolling(dc).min()
        df[f"dh_{dc}"] = dh
        df[f"dl_{dc}"] = dl
        df[f"dmid_{dc}"] = 0.5 * (dh + dl)

    return df


def run_segment(
    df_seg: pd.DataFrame,
    dc: int = 24,
    max_hold: int = 72,
    risk_target: float = 0.0125,
    max_weight: float = 1.0,
    fee_bps: float = 5.0,
    asym_loss_slip_bps: float = 0.0,
    use_funding: bool = False,
):
    opens = df_seg["open"].values
    highs = df_seg["high"].values
    lows = df_seg["low"].values
    closes = df_seg["close"].values
    atrs = df_seg["atr_14"].values
    atr_pcts = df_seg["atr_pct"].values
    regs = df_seg["atr_regime_pct"].values
    vols = df_seg["vol_ratio"].values
    funds = df_seg["funding_8h"].values
    dh = df_seg[f"dh_{dc}"].values
    dl = df_seg[f"dl_{dc}"].values
    dmid = df_seg[f"dmid_{dc}"].values

    n = len(closes)
    reg_p = np.roll(regs, 1)
    vol_p = np.roll(vols, 1)
    c_p = np.roll(closes, 1)
    atr_p = np.roll(atrs, 1)
    atr_pct_p = np.roll(atr_pcts, 1)
    dh_p2 = np.roll(dh, 2)
    dl_p2 = np.roll(dl, 2)

    valid = (
        (np.arange(n) >= 2)
        & (np.arange(n) < n - 1)
        & ~np.isnan(reg_p) & ~np.isnan(vol_p) & ~np.isnan(atr_p)
        & ~np.isnan(dh_p2) & ~np.isnan(dl_p2) & (atr_p > 0)
        & (reg_p < 0.70) & (vol_p > 1.5)
    )
    long_sig = valid & (c_p > dh_p2)
    short_sig = valid & (c_p < dl_p2)
    sig_indices = np.where(long_sig | short_sig)[0]

    bar_rets = np.zeros(n, dtype=float)
    trade_nets = []
    funding_costs = []
    long_nets, short_nets = [], []
    fee_rt = (2.0 * fee_bps) / 10000.0
    extra_slip = asym_loss_slip_bps / 10000.0
    next_free = 2

    for i in sig_indices:
        if i < next_free:
            continue
        side = 1 if long_sig[i] else -1
        entry_px = opens[i]
        atr_prev = atr_p[i]
        stop_dist_pct = 2.0 * atr_pct_p[i]
        w = min(max_weight, risk_target / stop_dist_pct) if stop_dist_pct > 0 else max_weight

        max_exit_idx = min(i + max_hold - 1, n - 1)
        exit_idx = max_exit_idx
        exit_px = closes[exit_idx]
        init_stop = entry_px - 2.0 * atr_prev if side == 1 else entry_px + 2.0 * atr_prev

        for j in range(i, max_exit_idx + 1):
            if side == 1:
                if lows[j] <= init_stop:
                    exit_idx = j
                    exit_px = opens[j] if opens[j] < init_stop else init_stop
                    break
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

        gross_r = (exit_px - entry_px) / entry_px if side == 1 else (entry_px - exit_px) / entry_px
        # Funding paid/received at 8h timestamps strictly during holding [i, exit_idx]
        fund_cost = 0.0
        if use_funding:
            # Long pays positive funding, Short receives positive funding
            fund_cost = side * float(np.sum(funds[i : exit_idx + 1]))

        net_unw = gross_r - fee_rt - fund_cost
        # Asymmetric slippage applied on losing exits (early invalidation / stop losses)
        if asym_loss_slip_bps > 0 and net_unw < 0:
            net_unw -= extra_slip

        net_w = w * net_unw
        trade_nets.append(net_w)
        funding_costs.append(w * fund_cost)
        if side == 1:
            long_nets.append(net_w)
        else:
            short_nets.append(net_w)

        bar_rets[exit_idx] += net_w
        next_free = exit_idx + 1

    if not trade_nets:
        return None

    tn = np.array(trade_nets)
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
        "win_rate": float(np.mean(tn > 0) * 100.0),
        "avg_bps": float(np.mean(tn) * 10000.0),
        "net_cum": float((np.prod(1.0 + tn) - 1.0) * 100.0),
        "sharpe": sharpe,
        "max_dd": max_dd,
        "pf": pf,
        "eq": eq,
        "bar_rets": bar_rets,
        "total_funding_pct": float(np.sum(funding_costs) * 100.0),
        "long_pf": float(np.sum(np.array(long_nets)[np.array(long_nets) > 0]) / np.abs(np.sum(np.array(long_nets)[np.array(long_nets) < 0]))) if long_nets and np.any(np.array(long_nets) < 0) else 0.0,
        "short_pf": float(np.sum(np.array(short_nets)[np.array(short_nets) > 0]) / np.abs(np.sum(np.array(short_nets)[np.array(short_nets) < 0]))) if short_nets and np.any(np.array(short_nets) < 0) else 0.0,
    }


def main():
    df = prepare_data()
    split = int(len(df) * 0.8)
    test_df = df.iloc[split:].reset_index(drop=True)

    # 1. Parameter Plateau (5x5 Grid)
    pf_oos = np.zeros((len(DC_LIST), len(HOLD_LIST)))
    pf_full = np.zeros((len(DC_LIST), len(HOLD_LIST)))
    sr_oos = np.zeros((len(DC_LIST), len(HOLD_LIST)))

    for r_i, dc in enumerate(DC_LIST):
        for c_i, mh in enumerate(HOLD_LIST):
            res_o = run_segment(test_df, dc=dc, max_hold=mh, fee_bps=5.0)
            res_f = run_segment(df, dc=dc, max_hold=mh, fee_bps=5.0)
            pf_oos[r_i, c_i] = res_o["pf"] if res_o else 0.0
            sr_oos[r_i, c_i] = res_o["sharpe"] if res_o else 0.0
            pf_full[r_i, c_i] = res_f["pf"] if res_f else 0.0

    print("=== 1. PARAMETER PLATEAU — OUT-OF-SAMPLE PROFIT FACTOR (DC x MaxHold) ===")
    print(pd.DataFrame(pf_oos, index=[f"DC({d})" for d in DC_LIST], columns=[f"{h}h" for h in HOLD_LIST]).round(2).to_string())
    print(f"OOS cells PF > 1.00: {int(np.sum(pf_oos > 1.0))}/25 | PF > 1.15: {int(np.sum(pf_oos > 1.15))}/25")

    print("\n=== PARAMETER PLATEAU — FULL 5-YEAR PROFIT FACTOR (DC x MaxHold) ===")
    print(pd.DataFrame(pf_full, index=[f"DC({d})" for d in DC_LIST], columns=[f"{h}h" for h in HOLD_LIST]).round(2).to_string())
    print(f"Full 5Y cells PF > 1.00: {int(np.sum(pf_full > 1.0))}/25 | PF > 1.15: {int(np.sum(pf_full > 1.15))}/25")

    # 2. Rolling Walk-Forward (18m Train -> 6m Test, step 6m)
    print("\n=== 2. ROLLING WALK-FORWARD (18-Month Train -> 6-Month Test, Fee+Funding) ===")
    train_bars = 18 * 30 * 24   # 12,960 hours
    test_bars = 6 * 30 * 24     # 4,320 hours
    wf_bar_rets = []
    wf_dates = []
    wf_bh_rets = []

    start_idx = 0
    fold = 0
    while start_idx + train_bars + test_bars <= len(df):
        fold += 1
        tr_seg = df.iloc[start_idx : start_idx + train_bars].reset_index(drop=True)
        te_seg = df.iloc[start_idx + train_bars : start_idx + train_bars + test_bars].reset_index(drop=True)

        best_sr = -999.0
        best_params = (24, 72)
        for dc in DC_LIST:
            for mh in HOLD_LIST:
                res_tr = run_segment(tr_seg, dc=dc, max_hold=mh, fee_bps=5.0, use_funding=True)
                if res_tr and res_tr["n_trades"] >= 40 and res_tr["sharpe"] > best_sr:
                    best_sr = res_tr["sharpe"]
                    best_params = (dc, mh)

        res_te = run_segment(te_seg, dc=best_params[0], max_hold=best_params[1], fee_bps=5.0, use_funding=True)
        t_s = te_seg["timestamp_utc"].iloc[0].strftime("%Y-%m-%d")
        t_e = te_seg["timestamp_utc"].iloc[-1].strftime("%Y-%m-%d")
        bh_fold = (te_seg["close"].iloc[-1] / te_seg["close"].iloc[0] - 1.0) * 100.0
        print(
            f"Fold {fold} ({t_s}..{t_e}) | Picked: DC({best_params[0]}), {best_params[1]}h | "
            f"OOS Trd: {res_te['n_trades']:3d} | Net: {res_te['net_cum']:+6.2f}% (B&H: {bh_fold:+6.2f}%) | "
            f"SR: {res_te['sharpe']:+5.2f} | PF: {res_te['pf']:.2f} | MDD: {res_te['max_dd']:6.2f}%"
        )
        wf_bar_rets.append(res_te["bar_rets"])
        wf_dates.append(te_seg["timestamp_utc"].values)
        bh_r = te_seg["close"].pct_change().fillna(0.0).values
        wf_bh_rets.append(bh_r)
        start_idx += test_bars

    wf_rets_all = np.concatenate(wf_bar_rets)
    wf_dates_all = np.concatenate(wf_dates)
    wf_bh_all = np.concatenate(wf_bh_rets)
    wf_eq = np.cumprod(1.0 + wf_rets_all)
    wf_bh_eq = np.cumprod(1.0 + wf_bh_all)
    wf_peak = np.maximum.accumulate(wf_eq)
    wf_mdd = float(np.min((wf_eq - wf_peak) / wf_peak) * 100.0)
    wf_sr = float(np.mean(wf_rets_all) / np.std(wf_rets_all, ddof=1) * np.sqrt(8760.0))
    wf_net = float((wf_eq[-1] - 1.0) * 100.0)
    print(f"STITCHED WALK-FORWARD OOS -> Net: {wf_net:+.2f}% (B&H: {(wf_bh_eq[-1]-1)*100:+.2f}%) | Sharpe: {wf_sr:+.2f} | MaxDD: {wf_mdd:.2f}%")

    # 3. Asymmetric Slippage & Funding Rate Stress Test on DC(24), 72h
    print("\n=== 3. STRESS TEST: ASYMMETRIC SLIPPAGE + FUNDING RATE (DC(24), 72h) ===")
    scenarios = [
        ("Base (Fee 5 bps/side, No Slip, No Fund)", 0.0, False),
        ("Asym Exit Slippage +3 bps (Loss Trades)", 3.0, False),
        ("Asym Exit Slippage +5 bps (Loss Trades)", 5.0, False),
        ("Asym Slip +3 bps + Real 8h Funding", 3.0, True),
        ("Asym Slip +5 bps + Real 8h Funding", 5.0, True),
    ]
    stress_oos_curves = []
    for seg_lbl, seg_df in [("OUT-OF-SAMPLE (20%)", test_df), ("FULL 5-YEAR", df)]:
        print(f"--- {seg_lbl} ---")
        for name, slip, fund_flag in scenarios:
            res = run_segment(seg_df, dc=24, max_hold=72, fee_bps=5.0, asym_loss_slip_bps=slip, use_funding=fund_flag)
            print(
                f"{name:42s} | Trd: {res['n_trades']:3d} | WR: {res['win_rate']:5.2f}% | "
                f"AvgNet: {res['avg_bps']:+6.2f} bps | Net: {res['net_cum']:+7.2f}% | "
                f"SR: {res['sharpe']:+5.2f} | PF: {res['pf']:.2f} | MDD: {res['max_dd']:6.2f}% | "
                f"FundCost: {res['total_funding_pct']:+.2f}% (L_PF={res['long_pf']:.2f}, S_PF={res['short_pf']:.2f})"
            )
            if seg_lbl.startswith("OUT-OF-SAMPLE") and slip in (0.0, 5.0):
                stress_oos_curves.append((name, res))

    # Plot 2x2 Stress Test Summary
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

    for ax, mat, title in [
        (axes[0, 0], pf_oos, "Parameter Plateau — OOS Profit Factor"),
        (axes[0, 1], pf_full, "Parameter Plateau — Full 5Y Profit Factor"),
    ]:
        im = ax.imshow(mat, cmap="viridis", vmin=0.95, vmax=max(1.45, float(mat.max())))
        ax.set_xticks(range(len(HOLD_LIST)))
        ax.set_xticklabels([f"{h}h" for h in HOLD_LIST])
        ax.set_yticks(range(len(DC_LIST)))
        ax.set_yticklabels([f"DC({d})" for d in DC_LIST])
        ax.set_title(title, fontsize=11, fontweight="bold")
        for r_i in range(len(DC_LIST)):
            for c_i in range(len(HOLD_LIST)):
                val = mat[r_i, c_i]
                ax.text(c_i, r_i, f"{val:.2f}", ha="center", va="center", color="white" if val < 1.25 else "#0f172a", fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax3 = axes[1, 0]
    ax3.plot(wf_dates_all, wf_bh_eq, color="#64748b", linewidth=1.0, alpha=0.75, label=f"Buy & Hold ({(wf_bh_eq[-1]-1)*100:+.1f}%)")
    ax3.plot(wf_dates_all, wf_eq, color="#34d399", linewidth=1.4, label=f"Walk-Forward OOS ({wf_net:+.1f}%, SR={wf_sr:+.2f})")
    ax3.axhline(1.0, color="#475569", linestyle=":", linewidth=0.9)
    ax3.set_title("Rolling Walk-Forward OOS (18m Train -> 6m Test, Fee+Funding)", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Ekuitas Bersih (Start = 1.0)")
    ax3.grid(True, alpha=0.5)
    ax3.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)

    ax4 = axes[1, 1]
    dates_oos = test_df["timestamp_utc"]
    cols_st = ["#38bdf8", "#facc15", "#f472b6"]
    for (lbl, res), col in zip(stress_oos_curves, cols_st):
        ax4.plot(dates_oos, res["eq"], color=col, linewidth=1.35, label=f"{lbl[:28]} ({res['net_cum']:+.1f}%, PF={res['pf']:.2f})")
    ax4.axhline(1.0, color="#475569", linestyle=":", linewidth=0.9)
    ax4.set_title("Stress Test OOS: Slippage Asimetris & Funding Rate (DC(24), 72h)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Ekuitas Bersih (Start = 1.0)")
    ax4.grid(True, alpha=0.5)
    ax4.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.0)

    fig.suptitle("Stress Test Struktural: Parameter Plateau, Walk-Forward, Slippage & Funding Rate", fontsize=13.5, fontweight="bold", y=0.96)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"\nSaved PNG : {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
