import argparse
import csv
import html
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

DATA_DIR = Path(__file__).resolve().parent
STATE_FILE = DATA_DIR / "shadow_bot_state.json"
TRADES_LOG = DATA_DIR / "shadow_trades_log.csv"
HEARTBEAT_LOG = DATA_DIR / "shadow_heartbeat_log.csv"
CHART_FILE = DATA_DIR / "latest_h1_chart.png"

KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
BOOK_URL = "https://data-api.binance.vision/api/v3/ticker/bookTicker"

# Strategy Parameters & Capital Simulation
SYMBOL = "BTCUSDT"
INITIAL_CAPITAL_USD = 100.0
DONCHIAN_N = 24
REGIME_MAX = 0.70
VOL_RATIO_MIN = 1.5
RISK_TARGET = 0.0125
MAX_WEIGHT = 1.0
MAX_HOLD_HOURS = 72
FEE_BPS_PER_SIDE = 5.0

# Operational Circuit Breakers
MAX_DRAWDOWN_PCT = -23.0      # ~1.5x historical OOS MaxDD (-15.54%)
MAX_SPREAD_BPS = 5.0          # Halt new entries if live spread > 5 bps
API_RETRIES = 3


def send_telegram(text: str, parse_mode: str = "HTML"):
    """Send text alert to Telegram channel using env secrets. Never logs token or URL."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({
        "chat_id": chat_id,
        "text": text,
        "parse_mode": parse_mode,
        "disable_web_page_preview": True,
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "ShadowTraderBot/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            if resp.status != 200:
                print(f"Telegram warning: HTTP {resp.status}")
    except urllib.error.HTTPError as e:
        print(f"Telegram HTTP error: status={e.code}")
    except Exception:
        print("Telegram send error: network/timeout (details suppressed for token safety)")


def send_telegram_photo(image_path: Path, caption: str, parse_mode: str = "HTML"):
    """Upload PNG chart with HTML caption to Telegram channel via multipart/form-data. Never logs token."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id or not image_path.exists():
        return

    boundary = f"----WebKitFormBoundary{uuid.uuid4().hex}"
    img_bytes = image_path.read_bytes()

    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"chat_id\"\r\n\r\n{chat_id}\r\n".encode("utf-8"),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"parse_mode\"\r\n\r\n{parse_mode}\r\n".encode("utf-8"),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"caption\"\r\n\r\n{caption[:1024]}\r\n".encode("utf-8"),
        (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"{image_path.name}\"\r\n"
            f"Content-Type: image/png\r\n\r\n"
        ).encode("utf-8"),
        img_bytes,
        f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ]
    body = b"".join(parts)

    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "ShadowTraderBot/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status != 200:
                print(f"Telegram photo warning: HTTP {resp.status}")
    except urllib.error.HTTPError as e:
        print(f"Telegram photo HTTP error: status={e.code}")
    except Exception:
        print("Telegram photo error: network/timeout (details suppressed for token safety)")


def http_get_json(url: str, params: dict | None = None, timeout: int = 12):
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    last_err = None
    for attempt in range(1, API_RETRIES + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"API request failed after {API_RETRIES} retries: {type(last_err).__name__}")


def fetch_closed_klines(limit: int = 800) -> pd.DataFrame:
    raw = http_get_json(KLINES_URL, {"symbol": SYMBOL, "interval": "1h", "limit": limit})
    rows = []
    for k in raw:
        rows.append({
            "open_time_ms": int(k[0]),
            "timestamp_utc": pd.to_datetime(int(k[0]), unit="ms", utc=True),
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[5]),
        })
    df = pd.DataFrame(rows).sort_values("timestamp_utc").reset_index(drop=True)
    cur_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    df = df[df["timestamp_utc"] < pd.Timestamp(cur_hour)].copy().reset_index(drop=True)
    return df


def fetch_book_ticker():
    data = http_get_json(BOOK_URL, {"symbol": SYMBOL})
    bid = float(data["bidPrice"])
    ask = float(data["askPrice"])
    mid = 0.5 * (bid + ask)
    spread_bps = ((ask - bid) / mid) * 10000.0 if mid > 0 else 999.0
    return bid, ask, mid, spread_bps


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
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
    df["dh_24"] = high.rolling(DONCHIAN_N).max()
    df["dl_24"] = low.rolling(DONCHIAN_N).min()
    df["dmid_24"] = 0.5 * (df["dh_24"] + df["dl_24"])
    return df


def generate_h1_chart(df: pd.DataFrame, state: dict, status_label: str, out_path: Path = CHART_FILE) -> Path:
    """Render mobile-friendly 72h BTCUSDT H1 candlesticks + Donchian(24) + Volume."""
    sub = df.tail(72).copy().reset_index(drop=True)
    balance_usd = INITIAL_CAPITAL_USD * state["equity"]

    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "text.color": "#f8fafc",
        "grid.color": "#1e293b",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    })

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7.2), dpi=160, sharex=True,
        gridspec_kw={"height_ratios": [3.1, 1.0], "hspace": 0.08},
    )

    x = np.arange(len(sub))
    for idx, row in sub.iterrows():
        op, hi, lo, cl = row["open"], row["high"], row["low"], row["close"]
        col = "#22c55e" if cl >= op else "#ef4444"
        ax1.vlines(idx, lo, hi, color=col, linewidth=1.2, zorder=2)
        body_lo = min(op, cl)
        body_h = max(abs(cl - op), (hi - lo) * 0.02)
        ax1.add_patch(Rectangle((idx - 0.34, body_lo), 0.68, body_h, facecolor=col, edgecolor=col, linewidth=0.5, zorder=3))
        ax2.bar(idx, row["volume"], width=0.68, color=col, alpha=0.8)

    ax1.plot(x, sub["dh_24"], color="#38bdf8", linewidth=1.3, linestyle="--", alpha=0.9, label="Donchian High (24h)")
    ax1.plot(x, sub["dl_24"], color="#fb923c", linewidth=1.3, linestyle="--", alpha=0.9, label="Donchian Low (24h)")
    ax1.plot(x, sub["dmid_24"], color="#facc15", linewidth=1.2, linestyle=":", alpha=0.95, label="Midpoint (Early Inval)")

    pos = state.get("position")
    if pos is not None:
        side_str = "LONG" if pos["side"] == 1 else "SHORT"
        ax1.axhline(pos["entry_fill_px"], color="#c084fc", linewidth=1.3, linestyle="-.", label=f"{side_str} Entry (${pos['entry_fill_px']:,.1f})")
        ax1.axhline(pos["init_stop"], color="#f87171", linewidth=1.2, linestyle=":", label=f"2-ATR Stop (${pos['init_stop']:,.1f})")

    ax2.plot(x, sub["vol_ma_24"] * VOL_RATIO_MIN, color="#facc15", linewidth=1.2, linestyle="--", label="Ambang Volume (1.5x)")

    last_bar_dt = sub["timestamp_utc"].iloc[-1]
    wib_str = (last_bar_dt + timedelta(hours=7)).strftime("%d %b %H:%M WIB")
    last_px = sub["close"].iloc[-1]

    ax1.axhline(last_px, color="#94a3b8", linewidth=0.8, linestyle=":")
    ax1.annotate(
        f"${last_px:,.0f}",
        xy=(len(sub) - 1, last_px),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=9.5,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#38bdf8", edgecolor="none"),
    )

    fig.suptitle(
        f"BTCUSDT • 1H Regime Breakout v3 (Long-Short 1x)  (${last_px:,.2f})",
        fontsize=14, fontweight="bold", y=0.97,
    )
    ax1.set_title(
        f"{wib_str}   |   Saldo Simulasi: ${balance_usd:,.2f} (Awal $100)   |   Status: {status_label}",
        fontsize=10.5, color="#cbd5e1", pad=10,
    )
    ax1.set_ylabel("Harga (USDT)", fontsize=10.5)
    ax1.tick_params(axis="y", labelsize=9.5)
    ax1.grid(True, alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=9, ncol=2)

    ax2.set_ylabel("Volume", fontsize=10)
    ax2.tick_params(axis="y", labelsize=9)
    ax2.grid(True, alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=9)

    tick_idx = np.arange(0, len(sub), 12)
    ax2.set_xticks(tick_idx)
    ax2.set_xticklabels(
        [(sub["timestamp_utc"].iloc[i] + timedelta(hours=7)).strftime("%d/%m %H:%M") for i in tick_idx],
        rotation=12, fontsize=9,
    )

    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)
    return out_path


def load_state() -> dict:
    if STATE_FILE.exists():
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        st.setdefault("initial_capital_usd", INITIAL_CAPITAL_USD)
        st.setdefault("balance_usd", round(INITIAL_CAPITAL_USD * st.get("equity", 1.0), 4))
        return st
    return {
        "initial_capital_usd": INITIAL_CAPITAL_USD,
        "balance_usd": INITIAL_CAPITAL_USD,
        "equity": 1.0,
        "peak_equity": 1.0,
        "drawdown_pct": 0.0,
        "halted": False,
        "halt_reason": "",
        "last_processed_bar": "",
        "position": None,
    }


def save_state(state: dict):
    state["balance_usd"] = round(INITIAL_CAPITAL_USD * state["equity"], 4)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def append_csv(path: Path, headers: list[str], row: list):
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(headers)
        w.writerow(row)


def run_cycle():
    state = load_state()
    now_utc = datetime.now(timezone.utc)
    now_wib_str = (now_utc + timedelta(hours=7)).strftime("%d %b %H:%M:%S WIB")
    notify_every_hour = os.environ.get("NOTIFY_EVERY_HOUR", "false").strip().lower() in ("1", "true", "yes")
    force_chart = os.environ.get("FORCE_SEND_CHART", "false").strip().lower() in ("1", "true", "yes")

    try:
        df = fetch_closed_klines(limit=800)
        bid, ask, mid, spread_bps = fetch_book_ticker()
    except Exception as e:
        msg = f"⚠️ <b>CIRCUIT BREAKER • API ERROR</b>\n🕒 <code>{now_wib_str}</code>\n<code>{html.escape(str(e))}</code>"
        print(msg)
        send_telegram(msg)
        append_csv(
            HEARTBEAT_LOG,
            ["timestamp_utc", "bar_utc", "close", "regime_pct", "vol_ratio", "spread_bps", "equity", "drawdown_pct", "pos_side", "status"],
            [now_utc.strftime("%Y-%m-%d %H:%M:%S"), "", "", "", "", "", state["equity"], state["drawdown_pct"], state["position"]["side"] if state["position"] else 0, f"CB_API_ERROR: {e}"],
        )
        return

    if df.empty or len(df) < 200:
        print(f"[{now_utc.isoformat()}] CB_INSUFFICIENT_DATA: {len(df)} bars")
        return

    df = compute_indicators(df)

    # Catch-up: process all closed bars strictly after last_processed_bar
    last_proc = state.get("last_processed_bar", "")
    if last_proc:
        last_proc_ts = pd.Timestamp(last_proc, tz="UTC")
        new_indices = df.index[df["timestamp_utc"] > last_proc_ts].tolist()
    else:
        new_indices = [len(df) - 1]

    status = "OK"
    trade_events = []

    for idx in new_indices:
        if idx < 1:
            continue
        last = df.iloc[idx]
        prev = df.iloc[idx - 1]
        bar_dt = last["timestamp_utc"]
        bar_str = bar_dt.strftime("%Y-%m-%d %H:%M:%S")
        bar_wib = (bar_dt + timedelta(hours=7)).strftime("%d %b %Y, %H:%M WIB")
        is_latest_bar = (idx == len(df) - 1)
        status = "OK"

        # 1. Manage existing open position
        pos = state.get("position")
        if pos is not None:
            pos["bars_held"] += 1
            side = pos["side"]
            exit_reason = None

            if side == 1:
                if last["low"] <= pos["init_stop"]:
                    exit_reason = "STOP_LOSS_2ATR"
                elif last["close"] < last["dmid_24"]:
                    exit_reason = "EARLY_INVAL_MID"
                elif pos["bars_held"] >= MAX_HOLD_HOURS:
                    exit_reason = "MAX_HOLD_72H"
            else:
                if last["high"] >= pos["init_stop"]:
                    exit_reason = "STOP_LOSS_2ATR"
                elif last["close"] > last["dmid_24"]:
                    exit_reason = "EARLY_INVAL_MID"
                elif pos["bars_held"] >= MAX_HOLD_HOURS:
                    exit_reason = "MAX_HOLD_72H"

            if exit_reason is not None:
                sig_px = float(last["close"])
                if is_latest_bar:
                    fill_px = bid if side == 1 else ask
                    cur_spread = spread_bps
                else:
                    fill_px = sig_px
                    cur_spread = 0.0
                slip_bps = ((sig_px - fill_px) / sig_px * 10000.0) if side == 1 else ((fill_px - sig_px) / sig_px * 10000.0)
                gross_r = (fill_px - pos["entry_fill_px"]) / pos["entry_fill_px"] if side == 1 else (pos["entry_fill_px"] - fill_px) / pos["entry_fill_px"]
                net_unw = gross_r - (2.0 * FEE_BPS_PER_SIDE) / 10000.0
                net_w = pos["weight"] * net_unw

                prev_bal = INITIAL_CAPITAL_USD * state["equity"]
                state["equity"] = float(state["equity"] * (1.0 + net_w))
                new_bal = INITIAL_CAPITAL_USD * state["equity"]
                pnl_usd = new_bal - prev_bal

                state["peak_equity"] = max(state["peak_equity"], state["equity"])
                state["drawdown_pct"] = float((state["equity"] - state["peak_equity"]) / state["peak_equity"] * 100.0)

                if state["drawdown_pct"] <= MAX_DRAWDOWN_PCT:
                    state["halted"] = True
                    state["halt_reason"] = f"CB_MAX_DRAWDOWN ({state['drawdown_pct']:.2f}% <= {MAX_DRAWDOWN_PCT}%)"

                append_csv(
                    TRADES_LOG,
                    ["timestamp_utc", "action", "side", "reason", "weight", "signal_px", "fill_px", "spread_bps", "slippage_bps", "net_ret_pct", "pnl_usd", "balance_usd", "equity"],
                    [bar_str, "EXIT", side, exit_reason, round(pos["weight"], 4), sig_px, fill_px, round(cur_spread, 3), round(slip_bps, 3), round(net_w * 100.0, 4), round(pnl_usd, 4), round(new_bal, 4), round(state["equity"], 6)],
                )
                side_lbl = "LONG" if side == 1 else "SHORT"
                pnl_icon = "💰" if pnl_usd >= 0 else "🔻"
                cap = (
                    f"🏁 <b>SINYAL EXIT • {SYMBOL} H1</b>\n"
                    f"📌 <b>Tutup:</b> <b>{side_lbl}</b> (<code>{exit_reason}</code>)\n"
                    f"🕒 <code>{bar_wib}</code> • <i>Hold {pos['bars_held']} jam</i>\n\n"
                    f"🎯 <b>Signal:</b> <code>${sig_px:,.2f}</code>\n"
                    f"⚡ <b>Fill Aktual:</b> <code>${fill_px:,.2f}</code> <i>(Slip {slip_bps:+.2f} bps)</i>\n\n"
                    f"{pnl_icon} <b>PnL:</b> <code>{pnl_usd:+.2f} USD</code> (<code>{net_w*100:+.2f}%</code>)\n"
                    f"💼 <b>Saldo Sekarang:</b> <code>${new_bal:,.2f}</code> <i>(Awal $100)</i>\n"
                    f"📉 <b>Drawdown:</b> <code>{state['drawdown_pct']:.2f}%</code>"
                )
                trade_events.append((idx, cap, status))
                state["position"] = None
                status = f"EXITED_{exit_reason}"

        # 2. Check new Entry if flat and not halted
        if state["position"] is None:
            if state["halted"]:
                status = state["halt_reason"]
            elif is_latest_bar and spread_bps > MAX_SPREAD_BPS:
                status = f"CB_SPREAD_SPIKE ({spread_bps:.2f} bps > {MAX_SPREAD_BPS} bps)"
                send_telegram(f"⚠️ <b>CIRCUIT BREAKER • SPREAD SPIKE</b>\n🕒 <code>{bar_wib}</code>\n<code>{html.escape(status)}</code>")
            else:
                reg = last["atr_regime_pct"]
                v_rat = last["vol_ratio"]
                atr_val = last["atr_14"]
                atr_pct = last["atr_pct"]

                if not any(np.isnan(x) for x in [reg, v_rat, atr_val, prev["dh_24"], prev["dl_24"]]) and reg < REGIME_MAX and v_rat > VOL_RATIO_MIN:
                    new_side = 0
                    if last["close"] > prev["dh_24"]:
                        new_side = 1
                    elif last["close"] < prev["dl_24"]:
                        new_side = -1

                    if new_side != 0:
                        stop_dist_pct = 2.0 * atr_pct
                        w = min(MAX_WEIGHT, RISK_TARGET / stop_dist_pct) if stop_dist_pct > 0 else MAX_WEIGHT
                        bal_now = INITIAL_CAPITAL_USD * state["equity"]
                        pos_usd = bal_now * w
                        sig_px = float(last["close"])
                        if is_latest_bar:
                            fill_px = ask if new_side == 1 else bid
                            cur_spread = spread_bps
                        else:
                            fill_px = sig_px
                            cur_spread = 0.0
                        slip_bps = ((fill_px - sig_px) / sig_px * 10000.0) if new_side == 1 else ((sig_px - fill_px) / sig_px * 10000.0)
                        init_stop = fill_px - 2.0 * atr_val if new_side == 1 else fill_px + 2.0 * atr_val

                        state["position"] = {
                            "side": new_side,
                            "entry_bar": bar_str,
                            "entry_fill_px": fill_px,
                            "weight": float(w),
                            "init_stop": float(init_stop),
                            "bars_held": 0,
                        }
                        append_csv(
                            TRADES_LOG,
                            ["timestamp_utc", "action", "side", "reason", "weight", "signal_px", "fill_px", "spread_bps", "slippage_bps", "net_ret_pct", "pnl_usd", "balance_usd", "equity"],
                            [bar_str, "ENTRY", new_side, "REGIME_BREAKOUT_DC24", round(w, 4), sig_px, fill_px, round(cur_spread, 3), round(slip_bps, 3), 0.0, 0.0, round(bal_now, 4), round(state["equity"], 6)],
                        )
                        side_lbl = "LONG" if new_side == 1 else "SHORT"
                        side_icon = "🟢" if new_side == 1 else "🔴"
                        cap = (
                            f"🚀 <b>SINYAL ENTRY • {SYMBOL} H1</b>\n"
                            f"{side_icon} <b>Arah:</b> <b>{side_lbl}</b>  |  <b>Alokasi:</b> <code>{w*100:.1f}%</code> (<code>${pos_usd:,.2f}</code>)\n"
                            f"🕒 <code>{bar_wib}</code>\n\n"
                            f"🎯 <b>Signal:</b> <code>${sig_px:,.2f}</code>\n"
                            f"⚡ <b>Fill Aktual:</b> <code>${fill_px:,.2f}</code> <i>(Slip {slip_bps:+.2f} bps)</i>\n"
                            f"🛑 <b>Stop Loss (2 ATR):</b> <code>${init_stop:,.2f}</code>\n\n"
                            f"📊 <b>Regime:</b> <code>{reg:.3f}</code>  |  <b>Volume:</b> <code>{v_rat:.2f}x</code>\n"
                            f"💼 <b>Modal Aktif:</b> <code>${bal_now:,.2f}</code>"
                        )
                        trade_events.append((idx, cap, f"ENTERED_SIDE_{new_side}"))
                        status = f"ENTERED_SIDE_{new_side}"

        state["last_processed_bar"] = bar_str
        save_state(state)

        append_csv(
            HEARTBEAT_LOG,
            ["timestamp_utc", "bar_utc", "close", "regime_pct", "vol_ratio", "spread_bps", "equity", "drawdown_pct", "pos_side", "status"],
            [
                now_utc.strftime("%Y-%m-%d %H:%M:%S"),
                bar_str,
                last["close"],
                round(float(last["atr_regime_pct"]), 4) if not np.isnan(last["atr_regime_pct"]) else "",
                round(float(last["vol_ratio"]), 3) if not np.isnan(last["vol_ratio"]) else "",
                round(spread_bps, 3),
                round(state["equity"], 6),
                round(state["drawdown_pct"], 4),
                state["position"]["side"] if state["position"] else 0,
                status,
            ],
        )

    latest_row = df.iloc[-1]
    latest_bar_dt = latest_row["timestamp_utc"]
    latest_bar_str = latest_bar_dt.strftime("%Y-%m-%d %H:%M:%S")
    latest_bar_wib = (latest_bar_dt + timedelta(hours=7)).strftime("%d %b %Y, %H:%M WIB")
    bal_now = INITIAL_CAPITAL_USD * state["equity"]

    print(
        f"[{now_wib_str}] Bar={latest_bar_str} | LiveMid=${mid:,.2f} | Reg={latest_row['atr_regime_pct']:.3f} | "
        f"VolRat={latest_row['vol_ratio']:.2f} | Spread={spread_bps:.3f}bps | Bal=${bal_now:,.2f} | "
        f"DD={state['drawdown_pct']:.2f}% | Pos={state['position']['side'] if state['position'] else 0} | Status={status}"
    )

    if trade_events:
        for ev_idx, ev_cap, ev_status in trade_events:
            chart_path = generate_h1_chart(df.iloc[: ev_idx + 1], state, ev_status)
            send_telegram_photo(chart_path, ev_cap)
        if state["halted"]:
            send_telegram(f"🚨 <b>CIRCUIT BREAKER • BOT HALTED</b>\n<code>{html.escape(state['halt_reason'])}</code>")
    elif force_chart or latest_bar_dt.hour == 0 and len(new_indices) > 0:
        chart_path = generate_h1_chart(df, state, status)
        pos_obj = state.get("position")
        pos_text = "FLAT (Menunggu Sinyal)" if not pos_obj else ("LONG" if pos_obj["side"] == 1 else "SHORT")
        reg_ok = "✅" if latest_row["atr_regime_pct"] < REGIME_MAX else "⏳"
        vol_ok = "✅" if latest_row["vol_ratio"] > VOL_RATIO_MIN else "⏳"

        hb_caption = (
            f"📊 <b>{SYMBOL} • H1 SNAPSHOT</b>\n"
            f"🕒 <code>{latest_bar_wib}</code>\n\n"
            f"💵 <b>Harga Live:</b> <code>${mid:,.2f}</code> <i>(Close Bar: ${latest_row['close']:,.2f})</i>\n"
            f"{reg_ok} <b>Regime ATR:</b> <code>{latest_row['atr_regime_pct']:.3f}</code> <i>(syarat &lt; 0.70)</i>\n"
            f"{vol_ok} <b>Volume Spike:</b> <code>{latest_row['vol_ratio']:.2f}x</code> <i>(syarat &gt; 1.50x)</i>\n\n"
            f"💼 <b>Saldo Simulasi:</b> <code>${bal_now:,.2f}</code> <i>(Modal Awal $100)</i>\n"
            f"📉 <b>Drawdown:</b> <code>{state['drawdown_pct']:.2f}%</code>\n"
            f"📌 <b>Mode:</b> <code>Long-Short 1x (Taker 5bps)</code>\n?? <b>Posisi:</b> <code>{pos_text}</code>"
        )
        send_telegram_photo(chart_path, hb_caption)
    elif notify_every_hour:
        chart_path = generate_h1_chart(df, state, status)
        pos_obj = state.get("position")
        pos_text = "FLAT (Menunggu Sinyal)" if not pos_obj else ("LONG" if pos_obj["side"] == 1 else "SHORT")
        reg_ok = "✅" if latest_row["atr_regime_pct"] < REGIME_MAX else "⏳"
        vol_ok = "✅" if latest_row["vol_ratio"] > VOL_RATIO_MIN else "⏳"
        pulse_caption = (
            f"🟢 <b>BOT LIVE PULSE • {SYMBOL} H1</b>\n"
            f"🕒 <code>{now_wib_str}</code>\n\n"
            f"💵 <b>Harga Live:</b> <code>${mid:,.2f}</code> <i>(Spread {spread_bps:.2f} bps)</i>\n"
            f"{reg_ok} <b>Regime ATR:</b> <code>{latest_row['atr_regime_pct']:.3f}</code> <i>(syarat &lt; 0.70)</i>\n"
            f"{vol_ok} <b>Volume Spike:</b> <code>{latest_row['vol_ratio']:.2f}x</code> <i>(syarat &gt; 1.50x)</i>\n\n"
            f"💼 <b>Saldo Simulasi:</b> <code>${bal_now:,.2f}</code> <i>(Modal Awal $100)</i>\n"
            f"📉 <b>Drawdown:</b> <code>{state['drawdown_pct']:.2f}%</code>\n"
            f"📌 <b>Mode:</b> <code>Long-Short 1x (Taker 5bps)</code>\n?? <b>Posisi:</b> <code>{pos_text}</code>"
        )
        send_telegram_photo(chart_path, pulse_caption)


def main():
    parser = argparse.ArgumentParser(description="Shadow Paper Trader + Circuit Breaker (BTCUSDT 1H Regime Breakout)")
    parser.add_argument("--once", action="store_true", help="Run a single evaluation cycle and exit.")
    parser.add_argument("--chart-only", action="store_true", help="Generate H1 chart locally without sending Telegram.")
    parser.add_argument("--interval-sec", type=int, default=0, help="Run every N seconds (e.g. 60 for 1-minute live test).")
    args = parser.parse_args()

    if args.chart_only:
        df = compute_indicators(fetch_closed_klines(limit=800))
        state = load_state()
        out = generate_h1_chart(df, state, "LOCAL_PREVIEW")
        print(f"Generated chart: {out} ({out.stat().st_size} bytes)")
        return

    if args.once:
        run_cycle()
        return

    if args.interval_sec > 0:
        print(f"Starting Shadow Paper Trader (Test Loop every {args.interval_sec}s). Press Ctrl+C to stop.")
        while True:
            run_cycle()
            time.sleep(max(10, args.interval_sec))
        return

    print("Starting Shadow Paper Trader (24/7 Hourly Loop). Press Ctrl+C to stop.")
    while True:
        run_cycle()
        now = datetime.now(timezone.utc)
        next_hour = (now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1, seconds=3))
        sleep_sec = max(5.0, (next_hour - now).total_seconds())
        print(f"Sleeping {sleep_sec:.0f}s until {next_hour.strftime('%Y-%m-%d %H:%M:%S')} UTC...")
        time.sleep(sleep_sec)


if __name__ == "__main__":
    main()
