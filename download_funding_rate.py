import io
import zipfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
OUT_CSV = DATA_DIR / "btc_usdt_funding_rate_5y.csv"

BASE_MONTHLY = "https://data.binance.vision/data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-{ym}.zip"


def fetch_month(ym: str):
    url = BASE_MONTHLY.format(ym=ym)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            name = zf.namelist()[0]
            with zf.open(name) as f:
                df = pd.read_csv(f)
        return ym, df, None
    except Exception as e:
        return ym, None, str(e)


def main():
    months = pd.period_range("2021-12", "2026-11", freq="M").strftime("%Y-%m").tolist()
    dfs = []
    errors = []

    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(fetch_month, ym) for ym in months]
        for fut in as_completed(futs):
            ym, df, err = fut.result()
            if df is not None:
                dfs.append(df)
            else:
                errors.append((ym, err))

    if not dfs:
        raise RuntimeError(f"No funding rate files downloaded: {errors}")

    full = pd.concat(dfs, ignore_index=True)
    # Normalize column names across Binance Vision versions
    full.columns = [c.strip() for c in full.columns]
    time_col = "calc_time" if "calc_time" in full.columns else full.columns[0]
    rate_col = "last_funding_rate" if "last_funding_rate" in full.columns else full.columns[2]

    out = pd.DataFrame({
        "calc_time_ms": pd.to_numeric(full[time_col], errors="coerce").astype("int64"),
        "funding_rate": pd.to_numeric(full[rate_col], errors="coerce").astype("float64"),
    }).dropna()

    out["timestamp_utc"] = pd.to_datetime(out["calc_time_ms"], unit="ms", utc=True).dt.floor("h")
    out = out.drop_duplicates(subset=["timestamp_utc"]).sort_values("timestamp_utc").reset_index(drop=True)
    out["timestamp_utc"] = out["timestamp_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out = out[["timestamp_utc", "calc_time_ms", "funding_rate"]]
    out.to_csv(OUT_CSV, index=False)

    print(f"Downloaded months: {len(dfs)}/{len(months)} | Errors: {len(errors)}")
    if errors:
        print("Sample errors:", errors[:3])
    print(f"Saved {len(out)} funding rate rows to {OUT_CSV} ({OUT_CSV.stat().st_size} bytes)")
    print(f"Range: {out['timestamp_utc'].iloc[0]} -> {out['timestamp_utc'].iloc[-1]}")
    print(f"Mean 8h funding rate: {out['funding_rate'].mean()*100:.5f}% | Min: {out['funding_rate'].min()*100:.4f}% | Max: {out['funding_rate'].max()*100:.4f}%")


if __name__ == "__main__":
    main()
