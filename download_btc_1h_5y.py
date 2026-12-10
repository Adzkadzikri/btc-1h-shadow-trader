import csv
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE_URL = "https://data-api.binance.vision/api/v3/klines"
SYMBOL = "BTCUSDT"
INTERVAL = "1h"
LIMIT = 1000
YEARS = 5

OUT_DIR = Path(__file__).resolve().parent
OUT_CSV = OUT_DIR / "btc_usdt_1h_5y.csv"


def fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int, limit: int = 1000):
    params = urllib.parse.urlencode({
        "symbol": symbol,
        "interval": interval,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": limit,
    })
    url = f"{BASE_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=365 * YEARS + 1)  # include leap day buffer for exact 5 years
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)

    all_rows = []
    seen_open_times = set()
    cur_start = start_ms
    batch = 0

    print(f"Downloading {SYMBOL} {INTERVAL} from {start_dt.isoformat()} to {end_dt.isoformat()}...")

    while cur_start < end_ms:
        data = fetch_klines(SYMBOL, INTERVAL, cur_start, end_ms, LIMIT)
        if not data:
            break

        batch += 1
        added = 0
        for k in data:
            open_time = int(k[0])
            if open_time not in seen_open_times:
                seen_open_times.add(open_time)
                ts_iso = datetime.fromtimestamp(open_time / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                all_rows.append([
                    ts_iso,
                    open_time,
                    k[1],  # open
                    k[2],  # high
                    k[3],  # low
                    k[4],  # close
                    k[5],  # volume
                    k[7],  # quote_volume
                    k[8],  # trades
                    k[9],  # taker_buy_base_volume
                    k[10], # taker_buy_quote_volume
                ])
                added += 1

        last_open_time = int(data[-1][0])
        next_start = last_open_time + 3600 * 1000
        if next_start <= cur_start:
            break
        cur_start = next_start

        if len(data) < LIMIT:
            break

        time.sleep(0.05)

    all_rows.sort(key=lambda r: r[1])

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp_utc",
            "open_time_ms",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "trades",
            "taker_buy_base_volume",
            "taker_buy_quote_volume",
        ])
        writer.writerows(all_rows)

    print(f"Saved {len(all_rows)} rows across {batch} batches to {OUT_CSV}")
    if all_rows:
        print(f"First row: {all_rows[0][0]} | Close: {all_rows[0][5]}")
        print(f"Last row : {all_rows[-1][0]} | Close: {all_rows[-1][5]}")


if __name__ == "__main__":
    main()
