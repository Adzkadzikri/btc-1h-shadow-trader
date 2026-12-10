from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
RAW_CSV = DATA_DIR / "btc_usdt_1h_5y.csv"
CLEAN_CSV = DATA_DIR / "btc_usdt_1h_5y_clean.csv"


def main():
    df = pd.read_csv(RAW_CSV)
    raw_count = len(df)

    # 1. Parse timestamp and sort
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc")

    # 2. Remove duplicate timestamps
    dup_count = int(df.duplicated(subset=["timestamp_utc"]).sum())
    df = df.drop_duplicates(subset=["timestamp_utc"], keep="first")

    # 3. Cast numeric columns properly
    float_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
    ]
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["trades"] = pd.to_numeric(df["trades"], errors="coerce").astype("Int64")

    # 4. Drop trailing incomplete candle if it is the current in-progress UTC hour
    now_hour_utc = pd.Timestamp.now(tz="UTC").floor("h")
    dropped_incomplete = 0
    if not df.empty and df["timestamp_utc"].iloc[-1] >= now_hour_utc:
        df = df[df["timestamp_utc"] < now_hour_utc].copy()
        dropped_incomplete = 1

    # 5. Reindex to continuous 1-hour grid to detect & fill missing candles
    df = df.set_index("timestamp_utc")
    full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq="1h", tz="UTC")
    missing_mask = ~full_index.isin(df.index)
    gap_count = int(missing_mask.sum())

    df = df.reindex(full_index)
    df.index.name = "timestamp_utc"
    df["is_imputed"] = missing_mask.astype("int64")

    # Fill missing bars without lookahead bias: flat bar at previous close, 0 volume/trades
    if gap_count > 0:
        prev_close = df["close"].ffill()
        for price_col in ["open", "high", "low", "close"]:
            df[price_col] = df[price_col].fillna(prev_close)
        for vol_col in ["volume", "quote_volume", "taker_buy_base_volume", "taker_buy_quote_volume"]:
            df[vol_col] = df[vol_col].fillna(0.0)
        df["trades"] = df["trades"].fillna(0).astype("int64")
        df["open_time_ms"] = (df.index.astype("int64") // 10**6).astype("int64")
    else:
        df["trades"] = df["trades"].astype("int64")
        df["open_time_ms"] = df["open_time_ms"].astype("int64")

    # 6. Validate OHLCV consistency
    invalid_ohlc = int(
        (
            (df["high"] < df[["open", "close"]].max(axis=1))
            | (df["low"] > df[["open", "close"]].min(axis=1))
            | (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
            | (df["volume"] < 0)
        ).sum()
    )
    null_count = int(df.isna().sum().sum())
    zero_vol_count = int((df["volume"] == 0).sum())

    # 7. Format timestamp_utc cleanly as YYYY-MM-DD HH:MM:SS (UTC) and save
    out_df = df.reset_index()
    out_df["timestamp_utc"] = out_df["timestamp_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
    ordered_cols = [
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
        "is_imputed",
    ]
    out_df = out_df[ordered_cols]
    out_df.to_csv(CLEAN_CSV, index=False)

    print(f"Raw rows            : {raw_count}")
    print(f"Duplicates removed  : {dup_count}")
    print(f"Incomplete bar drop : {dropped_incomplete}")
    print(f"Gaps filled (1h)    : {gap_count}")
    print(f"Clean rows saved    : {len(out_df)}")
    print(f"Remaining nulls     : {null_count}")
    print(f"Invalid OHLCV rows  : {invalid_ohlc}")
    print(f"Zero-volume rows    : {zero_vol_count}")
    print(f"Date range (UTC)    : {out_df['timestamp_utc'].iloc[0]} -> {out_df['timestamp_utc'].iloc[-1]}")
    print(f"Output file         : {CLEAN_CSV} ({CLEAN_CSV.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
