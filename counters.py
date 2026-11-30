# -*- coding: utf-8 -*-
"""Client for the visitor-counter HTTP API (people counters at shop entrances).

The source is a separate HTTP API of the traffic-counter vendor, NOT the ERP's
MySQL database (see db.py). Configure it in .streamlit/secrets.toml:

    [counters]
    base_url = "http://your-counter-host"
    token    = "YOUR_TOKEN"
    # counter group_id → shop agent_id (db.SHOP_NAMES)
    [counters.group_to_shop]
    217 = 11

API notes:
  • An error (e.g. an unknown token) is returned as plain text with HTTP 200,
    NOT as JSON and not as 4xx — the body is checked before json.loads.
  • Zones are directions: name_zone="1" = entry, name_zone="101" = exit.
    Visitors = the number of people who ENTERED (zone "1"). The exit is used
    only as an equipment-health indicator and does not enter the numbers.
  • Hours in the response are 0-23 (not 24), local time, not UTC.

In demo mode (no database configured) synthetic traffic from demo_data.py is used.
"""
import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

import db as _db

try:
    _CFG = {k: v for k, v in st.secrets["counters"].items()}
except Exception:
    _CFG = {}

CACHE_DIR = _db.DATA_DIR / "counters_cache"

# Counter group_id → shop agent_id (db.SHOP_NAMES). Set BY HAND — automatic
# matching by name is unreliable (counter location names rarely match the shop
# names in the ERP).
if _db.DEMO_MODE:
    import demo_data as _demo
    COUNTER_GROUP_TO_SHOP = dict(_demo.COUNTER_GROUP_TO_SHOP)
else:
    COUNTER_GROUP_TO_SHOP = {int(k): int(v) for k, v in dict(_CFG.get("group_to_shop", {})).items()}

SHOPS_WITH_COUNTERS = sorted(set(COUNTER_GROUP_TO_SHOP.values()))
# In "branch only" mode (db.BRANCH_ONLY) only the branch counters remain.
SHOPS_WITH_COUNTERS = [i for i in SHOPS_WITH_COUNTERS if i in _db.SHOP_IDS]

ENTRY_ZONE_NAME = "1"
EXIT_ZONE_NAME = "101"


class CountersAPIError(Exception):
    pass


def _get_config() -> tuple[str, str]:
    base_url = str(_CFG.get("base_url", ""))
    token = str(_CFG.get("token", ""))
    if not base_url or not token:
        raise CountersAPIError("Visitor counters are not configured ([counters] in secrets.toml).")
    return base_url.rstrip("/"), token


def _fetch_raw(date_from: str, date_to: str, retries: int = 3) -> dict:
    """One HTTP request to api.php. Retries on network errors/5xx."""
    base_url, token = _get_config()
    url = f"{base_url}/api.php"
    params = {"date_from": date_from, "date_to": date_to, "token": token}

    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=60, allow_redirects=True)
        except requests.RequestException as e:
            last_err = e
            time.sleep(2 ** attempt)
            continue

        if resp.status_code >= 500:
            last_err = CountersAPIError(f"HTTP {resp.status_code} from {url}")
            time.sleep(2 ** attempt)
            continue

        body = resp.text.strip()
        if not body or body[0] not in "{[":
            raise CountersAPIError(f"The API returned an error instead of JSON: {body[:300]}")

        try:
            return json.loads(body)
        except json.JSONDecodeError as e:
            raise CountersAPIError(f"Invalid JSON from the counters API: {e}")

    raise CountersAPIError(f"Could not get counter data after {retries} attempts: {last_err}")


def _raw_to_tidy(raw: dict) -> pd.DataFrame:
    """Flattens the nested groups/stores/zones/stats/hours JSON into a flat DataFrame."""
    rows = []
    for gid_str, group in raw.get("groups", {}).items():
        gid = int(gid_str)
        group_name = group.get("name_group", "")
        for sid_str, store in group.get("stores", {}).items():
            sid = int(sid_str)
            store_name = store.get("name_store", "")
            for zid_str, zone in store.get("zones", {}).items():
                zid = int(zid_str)
                zone_name = zone.get("name_zone", "")
                for date_str, hours in zone.get("stats", {}).items():
                    for hour_str, count_str in hours.items():
                        try:
                            hour = int(hour_str)
                        except (TypeError, ValueError):
                            continue
                        if hour > 23:  # see the module docstring — index 24 has not been observed in the data
                            continue
                        rows.append({
                            "group_id": gid, "group_name": group_name,
                            "store_id": sid, "store_name": store_name,
                            "zone_id": zid, "zone_name": zone_name,
                            "date": date_str, "hour": hour, "count": count_str,
                        })

    cols = ["group_id", "group_name", "store_id", "store_name", "zone_id",
            "zone_name", "date", "hour", "count"]
    if not rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype(int)
    df["hour"] = df["hour"].astype(int)
    return df


def _month_ranges(date_from: date, date_to: date) -> list[tuple[date, date]]:
    """Splits [date_from, date_to] into calendar months."""
    ranges = []
    cur = date_from.replace(day=1)
    while cur <= date_to:
        next_month = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
        chunk_end = min(next_month - timedelta(days=1), date_to)
        chunk_start = max(cur, date_from)
        ranges.append((chunk_start, chunk_end))
        cur = next_month
    return ranges


def _cache_path(year: int, month: int) -> Path:
    return CACHE_DIR / f"{year:04d}-{month:02d}.parquet"


def _is_month_closed(year: int, month: int) -> bool:
    """A month is considered closed (immutable) if it is earlier than the current one."""
    today = date.today()
    return (year, month) < (today.year, today.month)


def _load_month(year: int, month: int) -> pd.DataFrame:
    """Fetches one calendar month, from disk if it is closed and cached."""
    path = _cache_path(year, month)
    closed = _is_month_closed(year, month)

    if closed and path.exists():
        return pd.read_parquet(path)

    if not closed and path.exists():
        age = time.time() - path.stat().st_mtime
        if age < 1800:  # 30 min TTL for the current month
            return pd.read_parquet(path)

    month_start = date(year, month, 1)
    month_end = (month_start.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
    month_end = min(month_end, date.today())

    raw = _fetch_raw(str(month_start), str(month_end))
    df = _raw_to_tidy(raw)

    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
    except OSError:
        pass  # the cache is an optimisation: without writing to disk we simply re-read from the API
    return df


def clear_cache(year: int | None = None, month: int | None = None):
    """Clears the disk cache. Without arguments — only the current month."""
    if year is None or month is None:
        today = date.today()
        year, month = today.year, today.month
    path = _cache_path(year, month)
    if path.exists():
        path.unlink()


def load_traffic(date_from: str | date, date_to: str | date) -> pd.DataFrame:
    """Hourly counter traffic for the period, in tidy format.

    Returns: [date, hour, group_id, group_name, store_id, store_name,
              zone_id, zone_name, count]
    """
    d_from = date_from if isinstance(date_from, date) else datetime.strptime(date_from, "%Y-%m-%d").date()
    d_to = date_to if isinstance(date_to, date) else datetime.strptime(date_to, "%Y-%m-%d").date()
    if d_from > d_to:
        return pd.DataFrame()
    if _db.DEMO_MODE:
        return _demo.counter_traffic(d_from, d_to)

    parts = []
    for chunk_start, chunk_end in _month_ranges(d_from, d_to):
        month_df = _load_month(chunk_start.year, chunk_start.month)
        if month_df.empty:
            continue
        mask = (month_df["date"] >= chunk_start) & (month_df["date"] <= chunk_end)
        parts.append(month_df[mask])

    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def load_visitors(date_from: str | date, date_to: str | date) -> pd.DataFrame:
    """Hourly visitors by shop: **the number of people who ENTERED**.

    visitors = entries (zone "1"), not the average (entries+exits)/2.

    Why: an exit is not a separate visit event but the same visit from the other
    side. Averaging made the indicator depend on the health of the SECOND sensor:
    if the exit counter failed, the number of "visitors" drifted too, although the
    entry sensor counted correctly. Entries are the direct and unambiguous answer to
    "how many people came into the shop".

    The exits column REMAINS in the output, as does imbalance_pct: the entry/exit
    mismatch no longer affects the numbers but is still a useful
    equipment-health indicator (counter_health).

    Returns: [date, hour, shop_id, entries, exits, visitors, imbalance_pct]
    """
    traffic = load_traffic(date_from, date_to)
    if traffic.empty:
        return pd.DataFrame(columns=["date", "hour", "shop_id", "entries", "exits",
                                      "visitors", "imbalance_pct"])

    df = traffic[traffic["group_id"].isin(COUNTER_GROUP_TO_SHOP.keys())].copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "hour", "shop_id", "entries", "exits",
                                      "visitors", "imbalance_pct"])

    df["shop_id"] = df["group_id"].map(COUNTER_GROUP_TO_SHOP)

    pivot = (
        df[df["zone_name"].isin([ENTRY_ZONE_NAME, EXIT_ZONE_NAME])]
        .groupby(["date", "hour", "shop_id", "zone_name"])["count"].sum()
        .unstack("zone_name", fill_value=0)
        .reset_index()
    )
    pivot = pivot.rename(columns={ENTRY_ZONE_NAME: "entries", EXIT_ZONE_NAME: "exits"})
    for col in ("entries", "exits"):
        if col not in pivot.columns:
            pivot[col] = 0

    pivot["visitors"] = pivot["entries"].astype(float)
    # The base for the mismatch is the average of the two sensors, not visitors: otherwise
    # after switching to "entries only" the percentage would be computed from entries and
    # interpreted differently for the same physical situation.
    avg = (pivot["entries"] + pivot["exits"]) / 2
    denom = avg.where(avg != 0)
    pivot["imbalance_pct"] = (
        (pivot["entries"] - pivot["exits"]).abs() / denom * 100
    ).fillna(0.0)

    return pivot[["date", "hour", "shop_id", "entries", "exits", "visitors", "imbalance_pct"]]
