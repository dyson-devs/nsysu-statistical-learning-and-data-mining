"""Download the raw data used by the fruit-price EDA project.

No API key is required. The script intentionally stores the API response before
exact code filtering, because the MOA ``Crop`` parameter performs a fuzzy name
match. Exact filtering is performed transparently in the notebook.
"""

from __future__ import annotations

import argparse
import json
import ssl
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGRI_DIR = PROJECT_ROOT / "data" / "raw" / "agri"
WEATHER_DIR = PROJECT_ROOT / "data" / "raw" / "weather"

YEARS = range(2016, 2026)

CROPS = {
    "A1": "香蕉",
    "P1": "番石榴",
    "I1": "木瓜",
    "R1": "芒果",
    "X69": "蘋果",
}

MARKETS = {
    "104": "台北二",
    "109": "台北一",
    "241": "三重區",
    "400": "台中市",
    "800": "高雄市",
}

# Representative stations in major production areas. Station identity is
# independently verified against the official CWA station-list endpoint.
STATIONS = {
    "C0R470": {"station_name": "高樹", "county": "屏東縣"},
    "C0V740": {"station_name": "旗山", "county": "高雄市"},
    "C0X200": {"station_name": "左鎮", "county": "臺南市"},
    "C0G820": {"station_name": "田尾", "county": "彰化縣"},
    "C0I110": {"station_name": "竹山", "county": "南投縣"},
}

MOA_ENDPOINT = "https://data.moa.gov.tw/Service/OpenData/FromM/FarmTransData.aspx"
CWA_STATION_ENDPOINT = "https://codis.cwa.gov.tw/api/station_list"
WEATHER_RAW_TEMPLATE = (
    "https://raw.githubusercontent.com/Raingel/historical_weather/main/"
    "data/{station_id}/{station_id}_{year}_daily.csv"
)

def _create_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    # Python 3.13+ 預設啟用 VERIFY_X509_STRICT，部分政府網站憑證缺少 SKI 會驗證失敗
    if hasattr(ssl, "VERIFY_X509_STRICT"):
        ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
    return ctx


SSL_CONTEXT = _create_ssl_context()

def fetch_bytes(url: str, retries: int = 4, timeout: int = 90) -> bytes:
    """Fetch URL with bounded exponential backoff."""
    headers = {"User-Agent": "NSYSU-MATH524-fruit-price-EDA/1.0"}
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urlopen(
                Request(url, headers=headers),
                timeout=timeout,
                context=SSL_CONTEXT,
            ) as response:
                return response.read()
        except (HTTPError, URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(2**attempt)
    raise RuntimeError(f"Unable to download {url}: {last_error}")


def write_if_needed(path: Path, payload: bytes, force: bool) -> str:
    if path.exists() and path.stat().st_size > 0 and not force:
        return "cached"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return "downloaded"


def download_agri(force: bool) -> None:
    print("[1/3] MOA wholesale transactions", flush=True)
    for year in YEARS:
        roc_year = year - 1911
        for crop_code, crop_name in CROPS.items():
            for market_code, market_name in MARKETS.items():
                target = AGRI_DIR / f"moa_{year}_{crop_code}_{market_code}.json"
                if target.exists() and target.stat().st_size > 0 and not force:
                    continue
                params = {
                    "$top": 9999,
                    "$skip": 0,
                    "StartDate": f"{roc_year}.01.01",
                    "EndDate": f"{roc_year}.12.31",
                    "Crop": crop_name,
                    "Market": market_name,
                }
                url = f"{MOA_ENDPOINT}?{urlencode(params)}"
                raw = fetch_bytes(url)
                # Validate before persisting a possibly transient HTML error page.
                parsed = json.loads(raw.decode("utf-8-sig"))
                if not isinstance(parsed, list):
                    raise ValueError(f"Unexpected MOA response for {year}/{crop_code}/{market_code}")
                write_if_needed(target, raw, force=True)
        print(f"  completed {year}", flush=True)


def download_station_metadata(force: bool) -> None:
    print("[2/3] Official CWA station metadata", flush=True)
    target = WEATHER_DIR / "station_metadata.json"
    if target.exists() and target.stat().st_size > 0 and not force:
        print("  station metadata cached", flush=True)
        return
    payload = json.loads(fetch_bytes(CWA_STATION_ENDPOINT).decode("utf-8-sig"))
    selected: list[dict] = []
    for station_group in payload.get("data", []):
        attribute = station_group.get("stationAttribute")
        for station in station_group.get("item", []):
            if station.get("stationID") in STATIONS:
                keep = dict(station)
                keep["stationAttribute"] = attribute
                selected.append(keep)
    found = {row.get("stationID") for row in selected}
    missing = set(STATIONS) - found
    if missing:
        raise ValueError(f"Stations missing from official CWA list: {sorted(missing)}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  saved {len(selected)} station records", flush=True)


def download_weather(force: bool) -> None:
    print("[3/3] Daily weather files (CODiS-derived open mirror)", flush=True)
    failures: list[str] = []
    for station_id in STATIONS:
        for year in YEARS:
            target = WEATHER_DIR / f"{station_id}_{year}_daily.csv"
            if target.exists() and target.stat().st_size > 0 and not force:
                continue
            url = WEATHER_RAW_TEMPLATE.format(station_id=station_id, year=year)
            try:
                raw = fetch_bytes(url)
                write_if_needed(target, raw, force=True)
            except RuntimeError as exc:
                failures.append(str(exc))
        print(f"  completed {station_id}", flush=True)
    if failures:
        raise RuntimeError("Weather downloads failed:\n" + "\n".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace already downloaded files")
    parser.add_argument("--skip-agri", action="store_true", help="skip MOA transaction files")
    parser.add_argument("--skip-weather", action="store_true", help="skip CWA/CODiS weather files")
    args = parser.parse_args()

    AGRI_DIR.mkdir(parents=True, exist_ok=True)
    WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    if not args.skip_agri:
        download_agri(force=args.force)
    if not args.skip_weather:
        download_station_metadata(force=args.force)
        download_weather(force=args.force)
    print("Done. Raw data are under data/raw/.", flush=True)


if __name__ == "__main__":
    main()
