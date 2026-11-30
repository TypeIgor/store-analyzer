# -*- coding: utf-8 -*-
"""Data access layer.

Reads sales, stock, receipts, repricing and POS-check data from the retail
ERP's MySQL database and returns tidy pandas DataFrames for the UI.

Everything installation-specific (connection, location IDs and names) comes
from `.streamlit/secrets.toml` — see `.streamlit/secrets.toml.example`.
When no database is configured, the app runs in DEMO MODE: every public
`load_*` function is replaced by a generator of synthetic data (demo_data.py),
so the whole UI works out of the box.
"""
import hashlib
import os
import time as _time
from concurrent.futures import ThreadPoolExecutor as _ThreadPool
from datetime import date as _date, datetime as _datetime, timedelta as _timedelta
from pathlib import Path as _Path

import pandas as pd
import streamlit as st

try:
    import mysql.connector
    import mysql.connector.pooling
except ImportError:  # demo mode does not need the driver
    mysql = None


def _secrets_section(name: str) -> dict:
    """A section of .streamlit/secrets.toml as a plain dict ({} if missing)."""
    try:
        return {k: v for k, v in st.secrets[name].items()}
    except Exception:
        return {}


def _int_keys(d: dict) -> dict:
    return {int(k): v for k, v in d.items()}


_DB = _secrets_section("db")
_BRANCH = _secrets_section("branch_db")
_LOC = _secrets_section("locations")

# Demo mode: no database configured, or forced via env var / secrets.
DEMO_MODE = (
    os.environ.get("STORE_ANALYZER_DEMO", "").lower() in ("1", "true", "yes")
    or not _DB.get("host")
    or bool(_LOC.get("demo", False))
)

_BASE_DB_CONFIG = dict(
    host=_DB.get("host", "localhost"),
    port=int(_DB.get("port", 3306)),
    user=_DB.get("user", ""),
    password=_DB.get("password", ""),
    charset="utf8mb4",
)

# ── OPTIONAL SECOND ("BRANCH") DATABASE ──────────────────────────────────────
# Some installations split part of the chain into a separate database (possibly
# on another MySQL port) starting from a given date. Schemas are identical.
#   • transactional data (sales, receipts, transfers, checks) = UNION of both
#     databases: main gives history before the split, branch gives after;
#   • SNAPSHOT data (stock) for branch locations comes ONLY from the branch DB.
# Cross-database JOINs are impossible, so each query runs separately in each
# database and results are merged in pandas (_query_union).
# Leave the [branch_db] section out of secrets.toml to disable all of this.
MAIN_DB = _DB.get("database", "store")
BRANCH_DB = _BRANCH.get("database") or None
_BRANCH_DB_CONFIG = dict(_BASE_DB_CONFIG, port=int(_BRANCH.get("port", _BASE_DB_CONFIG["port"])))
if _BRANCH.get("host"):
    _BRANCH_DB_CONFIG["host"] = _BRANCH["host"]

# First day for which branch data lives in the branch DB.
BRANCH_SPLIT_DATE = str(_BRANCH.get("split_date", "2099-12-31"))

# Locations (shops + warehouse) that live in the branch DB.
BRANCH_AGENT_IDS = [int(i) for i in _BRANCH.get("agent_ids", [])] if BRANCH_DB else []

# Surrogate keys (tovar_id, doc_id, zakaz_id) of the two databases overlap, so
# branch-DB keys are shifted by this offset when merged; otherwise DataFrame
# merges would silently glue different entities together.
BRANCH_ID_OFFSET = 1_000_000

DB_CONFIG = dict(_BASE_DB_CONFIG, database=MAIN_DB)  # back-compat

# "Branch only" mode: show only branch shops and the branch warehouse.
BRANCH_ONLY = bool(_BRANCH.get("branch_only", False)) and bool(BRANCH_DB)

# ── LOCATIONS ────────────────────────────────────────────────────────────────
# agent_id → display name. In demo mode they come from demo_data.
if DEMO_MODE:
    import demo_data as _demo
    _SHOPS = dict(_demo.SHOPS)
    _WAREHOUSES = dict(_demo.WAREHOUSES)
    _ONLINE = list(_demo.ONLINE_SHOP_IDS)
    _CASH_DESKS = dict(_demo.AGENT_TO_DEP)
else:
    _SHOPS = _int_keys(_LOC.get("shops", {}))
    _WAREHOUSES = _int_keys(_LOC.get("warehouses", {1: "Warehouse"}))
    _ONLINE = [int(i) for i in _LOC.get("online_shop_ids", [])]
    _CASH_DESKS = {int(k): int(v) for k, v in _LOC.get("cash_desks", {}).items()}

SHOP_IDS = sorted(_SHOPS)
WAREHOUSE_IDS = sorted(_WAREHOUSES)

if BRANCH_ONLY:
    SHOP_IDS = [i for i in SHOP_IDS if i in BRANCH_AGENT_IDS]
    WAREHOUSE_IDS = [i for i in WAREHOUSE_IDS if i in BRANCH_AGENT_IDS]
WAREHOUSE_NAMES = {i: _WAREHOUSES[i] for i in WAREHOUSE_IDS}
WAREHOUSE_ID = WAREHOUSE_IDS[0] if WAREHOUSE_IDS else 1  # main warehouse
WAREHOUSE_IDS_STR = ",".join(str(i) for i in WAREHOUSE_IDS) or "-1"

SHOP_NAMES = {**_SHOPS, **WAREHOUSE_NAMES}

# Non-physical sales channels (online shop, social media): no shelf stock,
# excluded from transfer / stock-gap analyses.
ONLINE_SHOP_IDS = [i for i in _ONLINE if i in SHOP_IDS]
ONLINE_SHOP_NAMES = [SHOP_NAMES[i] for i in ONLINE_SHOP_IDS]
PHYSICAL_SHOP_IDS = [i for i in SHOP_IDS if i not in ONLINE_SHOP_IDS]

SHOP_IDS_STR = ",".join(str(i) for i in SHOP_IDS) or "-1"

# agent_id (shop) → dep_id (cash-desk department), used to join the POS-check
# layer (r_zakaz / r_zakaz_row) to physical shops. Online channels and
# warehouses are not included — they have no cash shift.
AGENT_TO_DEP = _CASH_DESKS

# ERP operation names — used as the title of a printed document.
OPER_NAMES = {
    1: "Receipt from supplier",
    4: "Write-off",
    5: "Sale",
    6: "Transfer",
    7: "Customer return",
    10: "Sale",
    13: "Repricing",
}

# Category normalisation: alternative spellings → canonical category name.
CATEGORY_ALIASES = {
    "jean": "jeans",
    "sock": "socks",
    "t-shirts": "t-shirt",
    "glove": "gloves",
    **{str(k).lower(): str(v).lower() for k, v in _LOC.get("category_aliases", {}).items()},
}

# Small add-on items counted separately in "items per check" (UPT). Socks are
# cheap but sell in large quantities, so they inflate UPT without adding much
# money. UPT with and without them answers two different questions.
# These are the FIRST WORDS of product names as stored in the catalogue.
SOCKS_FIRST_WORDS = tuple(str(w).lower() for w in _LOC.get("socks_first_words", ["socks", "sock"]))
SOCKS_CATEGORY = "socks"
_SOCKS_SQL_IN = ",".join(f"'{w}'" for w in SOCKS_FIRST_WORDS)


def _db_config(database: str) -> dict:
    """Connection parameters for a specific database.

    The branch database may live on another host/port (see _BRANCH_DB_CONFIG), so
    the connection depends on more than just the database name.
    """
    base = _BRANCH_DB_CONFIG if database == BRANCH_DB else _BASE_DB_CONFIG
    return dict(base, database=database)


@st.cache_resource
def _get_pool(database: str = MAIN_DB):
    return mysql.connector.pooling.MySQLConnectionPool(
        pool_name=f"store_{database}", pool_size=5,
        **_db_config(database),
    )


@st.cache_resource(ttl=300)
def _existing_databases() -> set:
    """Which databases are actually reachable — each is checked on ITS OWN server.

    Both databases cannot be checked over one connection: the branch database may
    live on a different port.

    The TTL is mandatory. Without it the list would be cached for the lifetime of the
    process, and a database appearing/disappearing would only be noticed after a
    restart — the app would silently serve a frozen branch snapshot as current.
    SHOW DATABASES is cheap, so we re-check every 5 minutes.
    """
    found = set()
    for dbname, cfg in ((MAIN_DB, _BASE_DB_CONFIG), (BRANCH_DB, _BRANCH_DB_CONFIG)):
        if not dbname:
            continue
        try:
            conn = mysql.connector.connect(**dict(cfg, connection_timeout=5))
            try:
                cur = conn.cursor()
                cur.execute("SHOW DATABASES")
                if dbname in {r[0] for r in cur.fetchall()}:
                    found.add(dbname)
            finally:
                conn.close()
        except Exception:
            # The server did not respond — treat the database as unavailable. For the main
            # database this means the very next query fails with its own clear error; for the
            # branch database the fallback snapshot in _query_snapshot kicks in.
            continue
    # The main database is unreachable even for the check — don't block work, let
    # the error surface at the level of a specific query, it is more informative.
    return found or {MAIN_DB}




@st.cache_data(ttl=1800)
def branch_snapshot_fallback_date() -> str | None:
    """Date on which the snapshot of branch locations in the MAIN database froze.

    Returns None when the branch database is available (no fallback needed).

    Why: after the split, branch stock in the main database froze on the split
    date. While the branch database is reachable there is no point reading it from
    main. But if it disappears, the choice becomes: stale data or none at all. We take
    the stale data — but must show how stale it is.
    """
    if BRANCH_DB in _existing_databases():
        return None
    ids = ",".join(str(i) for i in BRANCH_AGENT_IDS)
    try:
        df = _query(f"SELECT MAX(date_d) AS last_d FROM document "
                    f"WHERE agent_id IN ({ids}) AND stan = '1'")
        if df.empty or pd.isna(df["last_d"].iloc[0]):
            return None
        return str(pd.to_datetime(df["last_d"].iloc[0]).date())
    except Exception:
        return None


def _query_on_pool(pool, sql: str, params: dict | None = None) -> pd.DataFrame:
    """Runs a query on an already obtained pool.

    The pool is passed as an argument rather than obtained via _get_pool inside: this
    function is also called from worker threads, and _get_pool is wrapped in
    st.cache_resource — calling it from a thread without a ScriptRunContext
    floods the log with Streamlit warnings.
    """
    conn = pool.get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SET NAMES utf8mb4")
        cursor.execute(sql, params or {})
        rows = cursor.fetchall()
        cols = [d[0] for d in cursor.description]
        return pd.DataFrame(rows, columns=cols)
    finally:
        cursor.close()
        conn.close()  # returns the connection to the pool


def _query(sql: str, params: dict | None = None,
           database: str = MAIN_DB) -> pd.DataFrame:
    return _query_on_pool(_get_pool(database), sql, params)


def _shift_branch_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Shifts the surrogate keys of the branch database so they don't collide with the main one.

    After a split the branch database usually starts numbering almost from zero, so the
    overlap is TOTAL. Without the shift, a groupby on doc_id/zakaz_id would glue
    different documents and different checks into one — in particular, basket analysis
    would create fake "bought together" links between unrelated customers.

    card_id is deliberately NOT shifted: the card directory is copied at the split,
    so the same ID = the same real customer. Shifting would cut every branch customer's
    history in half.

    agent_id/shop_id are not touched either — they are consistent between databases.
    """
    if df.empty:
        return df
    cols = [c for c in ("tovar_id", "doc_id", "zakaz_id", "oid") if c in df.columns]
    if not cols:
        return df
    df = df.copy()
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce") + BRANCH_ID_OFFSET
    return df


def _run_on_databases(jobs: list) -> list:
    """Runs queries against the main and branch databases IN PARALLEL. jobs = [(database, sql, params), ...].

    The server may be remote: network latency per round trip adds up, and every loader
    hits both databases — running them sequentially would double the waiting time.
    The databases are independent and have separate connection pools, so running them
    in parallel is safe.

    The order of results is preserved — it determines which part gets the
    branch ID shift.
    """
    if not jobs:
        return []
    if len(jobs) == 1:
        dbn, sql, params = jobs[0]
        return [(dbn, _query(sql, params, database=dbn))]

    # Connection pools are resolved HERE, on the main thread: _get_pool is cached
    # via st.cache_resource, and calling it from a worker thread would produce a
    # "missing ScriptRunContext" warning on every query.
    pools = [_get_pool(dbn) for dbn, _, _ in jobs]
    with _ThreadPool(max_workers=len(jobs)) as ex:
        futures = [ex.submit(_query_on_pool, pools[i], sql, params)
                   for i, (_, sql, params) in enumerate(jobs)]
        return [(jobs[i][0], f.result()) for i, f in enumerate(futures)]


def drop_split_overlap(df: pd.DataFrame, date_col: str,
                       agent_cols: tuple = ("agent_id", "agent_to_id", "shop_id")) -> pd.DataFrame:
    """Removes duplicates at the seam between databases around BRANCH_SPLIT_DATE.

    There is one rule: a branch location lives in the main database before the split date
    and in the branch database from that date on. But the databases do not follow this rule
    perfectly — they have "tails" into each other (e.g. transfers and repricing documents
    dated a few days after the split still in main, or receipts dated the day before the
    split already in the branch database).

    For sales and checks there is usually no overlap, so most loaders don't need this
    function. But repricing and stock movements would be counted twice without it.

    Call it AFTER _query_union, while df still has the date and agent columns
    (i.e. before renaming), and always pass `_src_db` — otherwise a legitimate
    branch row cannot be distinguished from a duplicate from main.
    """
    if df.empty or "_src_db" not in df.columns or date_col not in df.columns:
        return df
    d = pd.to_datetime(df[date_col], errors="coerce")
    split = pd.Timestamp(BRANCH_SPLIT_DATE)

    is_branch_loc = pd.Series(False, index=df.index)
    for col in agent_cols:
        if col in df.columns:
            is_branch_loc |= pd.to_numeric(df[col], errors="coerce").isin(BRANCH_AGENT_IDS)

    from_main = df["_src_db"] == MAIN_DB
    # A branch "tail" in the main database after the split — a duplicate.
    drop = from_main & is_branch_loc & (d >= split)
    # Pre-split data in the branch database — also a duplicate (it is in main).
    drop |= (df["_src_db"] == BRANCH_DB) & (d < split)
    return df[~drop]


def _query_union(sql: str, params: dict | None = None,
                 date_to: str | None = None,
                 tag_source: bool = False) -> pd.DataFrame:
    """Runs THE SAME SQL on both databases and stitches the results together.

    The databases may live on DIFFERENT servers, so a cross-database JOIN is
    impossible: each query runs separately in its own database, and the merge
    happens here, in pandas.

    For sales and checks there is no overlap. For repricing and stock movements the
    "tails" overlap (see drop_split_overlap) — such loaders must pass tag_source=True
    and run the result through drop_split_overlap().

    date_to — the upper bound of the query period (if any). When the whole period is
    before the database split, the branch query is skipped as known to be empty.
    """
    databases = [MAIN_DB, BRANCH_DB]
    if date_to is not None and str(date_to) < BRANCH_SPLIT_DATE:
        databases = [MAIN_DB]
    # The branch database may be missing (see _existing_databases).
    _have = _existing_databases()
    databases = [d for d in databases if d in _have]

    results = _run_on_databases([(dbn, sql, params) for dbn in databases])
    parts = []
    for dbn, d in results:
        if d.empty:
            continue
        d = _shift_branch_ids(d) if dbn == BRANCH_DB else d
        if tag_source:
            d = d.assign(_src_db=dbn)
        parts.append(d)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _query_snapshot(sql_template: str, params: dict | None = None,
                    agent_ids: list[int] | None = None) -> pd.DataFrame:
    """For SNAPSHOT data (stock): SQL with an {ids} placeholder.

    Branch locations come only from the branch database, the rest only from main. That way
    the snapshot is made of up-to-date parts: in main, branch stock froze on
    the split date.
    """
    ids = agent_ids if agent_ids is not None else WAREHOUSE_IDS + SHOP_IDS
    split = {
        MAIN_DB: [i for i in ids if i not in BRANCH_AGENT_IDS],
        BRANCH_DB: [i for i in ids if i in BRANCH_AGENT_IDS],
    }
    _have = _existing_databases()
    # If the branch database is not on the server, read branch locations from main. There
    # is a snapshot frozen on the split date (branch_snapshot_fallback_date) —
    # stale but real. Without this, branch shops would simply disappear from all
    # stock analyses.
    if BRANCH_DB not in _have and split[BRANCH_DB]:
        split[MAIN_DB] = split[MAIN_DB] + split[BRANCH_DB]
        split[BRANCH_DB] = []
    jobs = [(dbn, sql_template.format(ids=",".join(str(i) for i in dbids)), params)
            for dbn, dbids in split.items() if dbids and dbn in _have]
    results = _run_on_databases(jobs)
    parts = [_shift_branch_ids(d) if dbn == BRANCH_DB else d
             for dbn, d in results if not d.empty]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)




def category_from_name(names: pd.Series) -> pd.Series:
    """Product category = letters of the first word of the name, normalised.

    A separate function because categorisation happens in two independent places —
    in sales (load_sales) and in the POS-check layer by category
    (load_checks_by_category). If they diverged by even one character, the
    comparison "category markdown → sales of the same category" would silently find
    no match, and the analysis would show "no data" instead of the real effect.

    Digits stuck to the word are cut off ("Belt1919" → "belt") and
    CATEGORY_ALIASES are applied (alternative spellings → canonical ones).
    """
    cat = (names.astype(str).str.strip().str.lower()
           .str.extract(r"^([^\d\s]+)", expand=False).str.strip())
    cat = cat.fillna("(no category)")
    return cat.map(lambda c: CATEGORY_ALIASES.get(c, c))


def _extract_code(name: str) -> str:
    """Extracts the SKU (article code) from a product name.

    Patterns found in the database:
      "Trousers 1378 black"       → "1378"   (a plain number = a separate word)
      "Top 10104MR white"         → "10104"  (number + letter suffix)
      "Belt 1916-1 cappuccino"    → "1916"   (number + hyphen suffix)
      "Socks 10001white"          → "10001"  (number stuck to a word)
      "Belt1919 black"            → "1919"   (number stuck to the category)
    The SKU is always ≥ 3 digits and is the first number in the name.
    Gift certificates ("Gift certificate 1000") get NO_CODE_.
    """
    import re
    words = str(name).split()
    if not words:
        return "NO_CODE_" + hashlib.md5(name.strip().encode()).hexdigest()[:8]

    # Pattern 1: the second word starts with 3+ digits (the most common)
    if len(words) >= 2:
        m = re.match(r"^(\d{3,})", words[1])
        if m:
            return m.group(1)

    # Pattern 2: the first word ends with 3+ digits stuck to the category
    m = re.match(r"^\D+(\d{3,})$", words[0])
    if m:
        return m.group(1)

    # Pattern 3: a separate word of pure digits ≥ 3 characters (fallback)
    for word in words:
        if word.isdigit() and len(word) >= 3:
            return word

    return "NO_CODE_" + hashlib.md5(str(name).strip().encode()).hexdigest()[:8]


def _repair_cost_priced_lines(df: pd.DataFrame, date_to: str) -> pd.DataFrame:
    """Fixes document-layer rows where the price was mistakenly recorded as cost
    instead of retail (a bug in how the ERP generates summary documents). The check
    is applied uniformly to all physical shops, so that no shop name is hard-coded
    and future cases are covered automatically.

    Detection: |price - retail| > 15% of retail, and |price - cost| <
    15% of cost. For such rows the actual average price is taken from the
    POS-check layer (r_zakaz_row) of the same shop/product up to the sale date.
    """
    if df.empty or "retail_price" not in df.columns:
        return df

    mask = (
        (df["retail_price"] > 0) & (df["cost_price"] > 0) &
        ((df["price"] - df["retail_price"]).abs() > df["retail_price"] * 0.15) &
        ((df["price"] - df["cost_price"]).abs() < df["cost_price"] * 0.15) &
        (df["shop_id"].isin(AGENT_TO_DEP))
    )
    if not mask.any():
        return df.drop(columns=["retail_price"])

    pairs = df.loc[mask, ["shop_id", "tovar_id"]].drop_duplicates()

    def _sql(shop_ids: str, tovar_ids: str) -> str:
        return f"""
        SELECT dep.agent_id AS shop_id, rr.tovar_id,
               SUM(rr.suma_discount) / SUM(rr.quantity) AS true_price
        FROM r_zakaz_row rr
        JOIN r_zakaz z ON z.zakaz_id = rr.zakaz_id
        JOIN r_shift sh ON sh.shift_id = z.shift_id
        JOIN department dep ON dep.dep_id = sh.dep_id
        WHERE z.stan = '1' AND z.fiscal_suma > 0
          AND dep.agent_id IN ({shop_ids})
          AND rr.tovar_id IN ({tovar_ids})
          AND z.date_z <= %(date_to)s
        GROUP BY dep.agent_id, rr.tovar_id
    """

    # Branch tovar_ids arrive here already shifted — remove the shift for the query
    # to the branch database and add it back, so that the merge below matches.
    parts = []
    for dbn in (MAIN_DB, BRANCH_DB):
        is_branch = dbn == BRANCH_DB
        sub = pairs[pairs["tovar_id"] >= BRANCH_ID_OFFSET] if is_branch \
            else pairs[pairs["tovar_id"] < BRANCH_ID_OFFSET]
        if sub.empty:
            continue
        native_ids = sub["tovar_id"] - BRANCH_ID_OFFSET if is_branch else sub["tovar_id"]
        got = _query(
            _sql(",".join(str(x) for x in sub["shop_id"].unique()),
                 ",".join(str(x) for x in native_ids.unique())),
            {"date_to": date_to}, database=dbn,
        )
        if got.empty:
            continue
        parts.append(_shift_branch_ids(got) if is_branch else got)

    if not parts:
        return df.drop(columns=["retail_price"])
    true_prices = pd.concat(parts, ignore_index=True)
    true_prices["true_price"] = pd.to_numeric(true_prices["true_price"], errors="coerce")

    df = df.merge(true_prices, on=["shop_id", "tovar_id"], how="left")
    fix = mask.values & df["true_price"].notna()

    df.loc[fix, "price"] = df.loc[fix, "true_price"].round(2)
    df.loc[fix, "discount"] = 0.0
    df.loc[fix, "revenue"] = (df.loc[fix, "quantity"] * df.loc[fix, "true_price"]).round(2)
    df.loc[fix, "gross_profit"] = (
        df.loc[fix, "revenue"] - df.loc[fix, "quantity"] * df.loc[fix, "cost_price"]
    ).round(2)

    return df.drop(columns=["retail_price", "true_price"])


# Synthetic doc_ids for rows collected from the POS-check layer — so they collide
# neither with real doc_ids nor with shifted branch ones.
CHECK_DOC_ID_OFFSET = 5_000_000

# Payment types the ERP counts as "Sales" (r_zakaz_calculation).
# Checked against the ERP's printed financial reports:
#   1 = cash, 2 = card            — physical shops
#   8 = bank transfer             — online channel
#   6, 9 = instalments/bonuses/certificates — the ERP does NOT count these as income
# Checks without any payment row are unclosed orders/reservations: they never
# become a document and are not revenue. Without this filter the POS-check layer
# overstates revenue 1.5-3×.
CHECK_REVENUE_CALC_TYPES = (1, 2, 8)


@st.cache_data(ttl=900)
def _doc_coverage_by_shop() -> dict:
    """Last date up to which the document layer covers each shop.

    Calculated over the WHOLE history, not within the requested period: documents
    can be dated later than the period, and a trimmed window would give a falsely
    early bound, so the same sales would arrive both from documents and from checks.
    """
    sql = f"""
        SELECT d.agent_id AS shop_id, MAX(d.date_d) AS last_doc
        FROM document d
        WHERE d.oper_id IN (10, 5) AND d.stan = '1'
          AND d.agent_id IN ({SHOP_IDS_STR})
        GROUP BY d.agent_id
    """
    df = _query_union(sql)
    if df.empty:
        return {}
    df["last_doc"] = pd.to_datetime(df["last_doc"], errors="coerce")
    return (
        df.groupby("shop_id")["last_doc"].max()
        .dropna().to_dict()
    )


@st.cache_data(ttl=900)
def _load_recent_sales_from_checks(date_from: str, date_to: str) -> pd.DataFrame:
    """PROVISIONAL sales from the POS-check layer for days the document layer does not have yet.

    The ERP generates summary "Sale" documents in batches, so the last 1-3 days are
    missing from `document`, and the shop would simply disappear from a fresh report.

    Only the "tail" after each shop's last document is taken, so duplication with
    document rows is impossible.

    IMPORTANT: only checks actually paid with a payment type the ERP counts as
    "Sales" (CHECK_REVENUE_CALC_TYPES) are counted. Without this filter unclosed
    orders and instalments get in, and revenue is overstated 1.5-3×.

    Rows are marked is_provisional=True: this is an estimate, not a posted
    document. When the ERP generates documents for these days, they are replaced
    automatically (the bound is computed from MAX(date_d) of the shop's documents).
    """
    coverage = _doc_coverage_by_shop()
    calc_types = ",".join(str(t) for t in CHECK_REVENUE_CALC_TYPES)
    sql = f"""
        SELECT z.zakaz_id,
               z.date_z                AS sale_date,
               dep.agent_id            AS shop_id,
               a.name                  AS shop_name,
               rr.tovar_id,
               t.name                  AS product_name,
               rr.quantity,
               rr.price,
               rr.suma_discount        AS revenue,
               (rr.suma - rr.suma_discount) AS discount,
               t.price_in              AS cost_price
        FROM r_zakaz_row rr
        JOIN r_zakaz z    ON z.zakaz_id  = rr.zakaz_id
        JOIN r_shift sh   ON sh.shift_id = z.shift_id
        JOIN department dep ON dep.dep_id = sh.dep_id
        JOIN t_tovar t    ON t.tovar_id  = rr.tovar_id
        JOIN (SELECT DISTINCT zakaz_id FROM r_zakaz_calculation
              WHERE type_calculation_id IN ({calc_types})) pay
             ON pay.zakaz_id = z.zakaz_id
        LEFT JOIN agents a ON a.agent_id = dep.agent_id
        WHERE z.stan = '1'
          AND dep.agent_id IN ({SHOP_IDS_STR})
          AND z.date_z BETWEEN %(date_from)s AND %(date_to)s
    """
    df = _query_union(sql, {"date_from": date_from, "date_to": date_to},
                      date_to=date_to)
    if df.empty:
        return df

    df["sale_date"] = pd.to_datetime(df["sale_date"])
    for col in ("quantity", "price", "revenue", "discount", "cost_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Keep only what is LATER than the shop's last document.
    cutoff = df["shop_id"].map(coverage)
    df = df[cutoff.isna() | (df["sale_date"] > cutoff)]
    if df.empty:
        return df

    df["doc_id"] = df["zakaz_id"] + CHECK_DOC_ID_OFFSET
    df["gross_profit"] = (
        df["revenue"] - df["quantity"] * df["cost_price"]
    ).round(2)
    df["is_provisional"] = True
    return df.drop(columns=["zakaz_id"])


# ─────────────────────────────────────────────────────────────────────────────
#  DISK CACHE OF RAW SALES
# ─────────────────────────────────────────────────────────────────────────────
# The first load_sales call dominates cold-start time: `document` typically has no
# index on date_d, so every sales query is a full table scan.
#
# History does not change: a closed month is never rewritten, so the raw result
# of the UNION query is stored on disk per month. EXACTLY THE RAW SQL result is
# cached — all post-processing (repair of broken prices, filling from checks,
# categories) runs on the assembled DataFrame with the real date_to, otherwise
# _repair_cost_priced_lines would see the month boundary instead of the period
# boundary and silently change the result.
#
# ONLY IMMUTABLE DATA IS CACHED. retail_price (t_tovar.price_out) is the CURRENT
# catalogue price, not a historical one, and it affects the "price recorded as cost"
# detector — so it is fetched by a separate fresh query
# (_load_current_retail_prices) and joined after the cache.
# Folder for disk caches. In a frozen app (PyInstaller) we cannot write next to the
# code — the bundle may be read-only — so the cache goes to the user profile.
if getattr(__import__("sys"), "frozen", False):
    DATA_DIR = _Path.home() / "Library" / "Application Support" / "StoreAnalyzer" / "data"
else:
    DATA_DIR = _Path(__file__).parent / "data"
SALES_CACHE_DIR = DATA_DIR / "sales_cache"

# Cache schema version. Changes together with the set of columns in _sales_raw_sql():
# otherwise parquet files written by a previous version would silently bring an extra
# column and break the merge. Files of old versions are simply ignored.
SALES_CACHE_SCHEMA = "v2" + ("_branch" if BRANCH_ONLY else "")

# Three freshness tiers. One big "safety window" does not work: the typical sidebar
# choice is "this month", and with a 14-day window the whole period would fall into
# it, i.e. the cache would give nothing exactly where it is needed most.
#
# LIVE_DAYS   — the zone where the ERP still back-fills documents (the document
#               layer lags 1-3 days). Never cached.
# RECENT_DAYS — already stable, but could theoretically still get corrections:
#               cached, but the parquet is re-read from the database if older than
#               RECENT_TTL. A late document is picked up within 6 hours at most,
#               and the "Refresh data" button clears the cache instantly.
# older       — history that does not change: cached forever.
SALES_LIVE_DAYS = 3
SALES_RECENT_DAYS = 45
SALES_RECENT_TTL = 6 * 3600


def _sales_raw_sql() -> str:
    return f"""
        -- Sales
        SELECT
            d.doc_id,
            d.date_d                                        AS sale_date,
            d.agent_id                                      AS shop_id,
            a.name                                          AS shop_name,
            r.tovar_id,
            t.name                                          AS product_name,
            r.quantity,
            r.price,
            ROUND(r.suma - r.discount, 2)                   AS revenue,
            r.discount,
            r.price_in                                      AS cost_price,
            ROUND((r.suma - r.discount) - r.quantity * r.price_in, 2) AS gross_profit
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id   = r.doc_id
        JOIN t_tovar  t ON t.tovar_id = r.tovar_id
        JOIN agents   a ON a.agent_id = d.agent_id
        WHERE d.oper_id IN (10, 5)
          AND d.stan    = '1'
          AND d.agent_id IN ({SHOP_IDS_STR})
          AND d.date_d BETWEEN %(date_from)s AND %(date_to)s

        UNION ALL

        -- Customer returns (negative rows — netted automatically in sum())
        -- agent_id=Customer, agent_to_id=the shop the goods were returned to
        SELECT
            d.doc_id,
            d.date_d                                        AS sale_date,
            d.agent_to_id                                   AS shop_id,
            a.name                                          AS shop_name,
            r.tovar_id,
            t.name                                          AS product_name,
            -r.quantity,
            r.price,
            -ROUND(r.suma - r.discount, 2)                  AS revenue,
            -r.discount,
            r.price_in                                      AS cost_price,
            -ROUND((r.suma - r.discount) - r.quantity * r.price_in, 2) AS gross_profit
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id      = r.doc_id
        JOIN t_tovar  t ON t.tovar_id    = r.tovar_id
        JOIN agents   a ON a.agent_id    = d.agent_to_id
        WHERE d.oper_id = 7
          AND d.stan    = '1'
          AND d.agent_to_id IN ({SHOP_IDS_STR})
          AND d.date_d BETWEEN %(date_from)s AND %(date_to)s
    """


def _month_bounds(d_from: _date, d_to: _date):
    """Splits a period into calendar months: [(start, end), ...]."""
    out = []
    cur = d_from.replace(day=1)
    while cur <= d_to:
        nxt = (cur.replace(day=28) + _timedelta(days=4)).replace(day=1)
        out.append((max(cur, d_from), min(nxt - _timedelta(days=1), d_to)))
        cur = nxt
    return out


@st.cache_data(ttl=900)
def _load_current_retail_prices() -> pd.DataFrame:
    """Current retail catalogue price (t_tovar.price_out) by tovar_id.

    Deliberately NOT part of the sales disk cache: it is a snapshot of today's
    catalogue, not a historical fact. Used only by the broken-price detector in
    _repair_cost_priced_lines and dropped before load_sales returns.
    """
    df = _query_union("SELECT tovar_id, price_out AS retail_price FROM t_tovar")
    if df.empty:
        return pd.DataFrame(columns=["tovar_id", "retail_price"])
    df["retail_price"] = pd.to_numeric(df["retail_price"], errors="coerce").fillna(0)
    return df.drop_duplicates("tovar_id")


def _fetch_sales_raw(chunk_from: _date, chunk_to: _date) -> pd.DataFrame:
    return _query_union(_sales_raw_sql(),
                        {"date_from": str(chunk_from), "date_to": str(chunk_to)},
                        date_to=str(chunk_to))


def _sales_raw_chunk(chunk_from: _date, chunk_to: _date) -> pd.DataFrame:
    """One cached chunk (within a calendar month)."""
    today = _date.today()
    path = (SALES_CACHE_DIR /
            f"{SALES_CACHE_SCHEMA}_{chunk_from:%Y-%m-%d}_{chunk_to:%Y-%m-%d}.parquet")
    # A chunk is "recent" if its end falls into the window of possible corrections:
    # such a parquet has a limited shelf life.
    is_recent = chunk_to >= today - _timedelta(days=SALES_RECENT_DAYS)

    if path.exists():
        try:
            fresh_enough = (not is_recent) or \
                (_time.time() - path.stat().st_mtime < SALES_RECENT_TTL)
            if fresh_enough:
                return pd.read_parquet(path)
        except Exception:
            pass  # corrupted/unavailable cache — just re-read from the database

    df = _fetch_sales_raw(chunk_from, chunk_to)
    try:
        SALES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
    except Exception:
        pass  # the cache is an optimisation, not a requirement: don't fail the report because of the disk
    return df


def _load_sales_raw(date_from: str, date_to: str) -> pd.DataFrame:
    """Raw sales rows: the stable part from disk, the most recent days always from the database."""
    d_from = _datetime.strptime(date_from, "%Y-%m-%d").date()
    d_to = _datetime.strptime(date_to, "%Y-%m-%d").date()
    if d_from > d_to:
        return pd.DataFrame()

    # Boundary of the zone where the ERP still back-fills documents.
    live_from = _date.today() - _timedelta(days=SALES_LIVE_DAYS)

    parts = []
    stable_to = min(d_to, live_from - _timedelta(days=1))
    if d_from <= stable_to:
        parts.extend(_sales_raw_chunk(cf, ct)
                     for cf, ct in _month_bounds(d_from, stable_to))

    live_start = max(d_from, live_from)
    if live_start <= d_to:
        parts.append(_fetch_sales_raw(live_start, d_to))

    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def clear_sales_cache():
    """Deletes the sales disk cache (the "Refresh data" button)."""
    if not SALES_CACHE_DIR.exists():
        return
    for f in SALES_CACHE_DIR.glob("*.parquet"):
        try:
            f.unlink()
        except OSError:
            pass


@st.cache_data(ttl=900)
def load_sales(date_from: str, date_to: str) -> pd.DataFrame:
    # Raw rows go through the disk cache (see _load_sales_raw above).
    # The post-processing below is unchanged and runs over the assembled
    # period, so the result is byte-for-byte identical to the uncached version.
    df = _load_sales_raw(date_from, date_to)

    if not df.empty:
        df["sale_date"] = pd.to_datetime(df["sale_date"])
        for col in ("quantity", "price", "revenue", "discount", "cost_price",
                    "gross_profit"):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        # The current retail price is joined AFTER the cache — it changes
        # daily, so it does not belong in the parquet (see the comment at SALES_CACHE_DIR).
        retail = _load_current_retail_prices()
        df = df.merge(retail, on="tovar_id", how="left")
        df["retail_price"] = pd.to_numeric(df["retail_price"], errors="coerce").fillna(0)

        # r.suma = quantity × price — the PRICE BEFORE DISCOUNT (discount must be
        # subtracted, otherwise revenue is overstated). revenue here is always
        # net (suma - discount): > 0 for sales, < 0 for returns.
        df = _repair_cost_priced_lines(df, date_to)

    # The document layer lags the cash desk: the ERP generates summary "Sale"
    # documents in batches. Days not yet covered by documents are filled from checks —
    # otherwise a shop would simply disappear from the report for recent dates.
    fill = _load_recent_sales_from_checks(date_from, date_to)
    if not fill.empty:
        df = pd.concat([df, fill], ignore_index=True) if not df.empty else fill

    if df.empty:
        return df

    # True = the row was collected from checks and is not yet confirmed by an ERP document.
    if "is_provisional" not in df.columns:
        df["is_provisional"] = False
    df["is_provisional"] = df["is_provisional"].fillna(False).astype(bool)

    df["shop_name"]   = df["shop_id"].map(SHOP_NAMES).fillna(df["shop_name"])
    df["category"]    = category_from_name(df["product_name"])

    # Technical column for auditing: the category source
    df["category_source"] = "regex"

    df["product_code"]= df["product_name"].apply(_extract_code)
    df["size"]        = df["product_name"].str.extract(r"\((\w+)\)$")

    return df




@st.cache_data(ttl=900)
def load_writeoffs(date_from: str, date_to: str) -> pd.DataFrame:
    """Stock write-offs (write-off act, oper_id=4), at cost.

    The ERP adds this amount to the location's revenue in its summary P&L
    ("Write-off X"). IMPORTANT: cost is taken from t_tovar.price_in (current) —
    the t_ruh_tovar.price_in field in write-off rows is mostly 0/unusable.
    Covers all locations at once, including warehouses.
    """
    sql = """
        SELECT d.agent_id AS shop_id, a.name AS shop_name,
               SUM(r.quantity * t.price_in) AS writeoff_cost
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id = r.doc_id
        JOIN t_tovar  t ON t.tovar_id = r.tovar_id
        JOIN agents   a ON a.agent_id = d.agent_id
        WHERE d.oper_id = 4
          AND d.stan    = '1'
          AND d.date_d BETWEEN %(date_from)s AND %(date_to)s
        GROUP BY d.agent_id, a.name
    """
    df = _query_union(sql, {"date_from": date_from, "date_to": date_to}, date_to=date_to)
    if df.empty:
        return df
    df["writeoff_cost"] = pd.to_numeric(df["writeoff_cost"], errors="coerce").fillna(0)
    df["shop_name"] = df["shop_id"].map(SHOP_NAMES).fillna(df["shop_name"])
    return df


@st.cache_data(ttl=900)
def load_erp_revenue(date_from: str, date_to: str) -> pd.DataFrame:
    """Revenue by location EXACTLY according to the ERP's "Financial report" methodology.

        revenue = net sales (oper 5,10 minus returns oper 7)
                + write-offs (oper 4, at cost)

    The ERP shows write-offs as a separate line "Write-off <location>" and counts them
    in "Total income" — without them the numbers do not reconcile with the report.

    Deliberately NOT built into load_sales(): a write-off is not a sale, and if these
    rows got into product analytics, written-off goods would look as if sold at cost
    and skew ABC, margin and recommendations.
    """
    sales = load_sales(date_from, date_to)
    wr = load_writeoffs(date_from, date_to)

    rev = (sales.groupby("shop_name")["revenue"].sum()
           if not sales.empty else pd.Series(dtype=float))
    wrs = (wr.groupby("shop_name")["writeoff_cost"].sum()
           if not wr.empty else pd.Series(dtype=float))

    df = pd.DataFrame({"sales": rev}).join(
        pd.DataFrame({"write-offs": wrs}), how="outer"
    ).fillna(0.0)
    if df.empty:
        return df

    # Direct sales from the warehouse are also put by the ERP into the warehouse's revenue as a location.
    direct = load_warehouse_direct_sales(date_from, date_to)
    if direct:
        for wh in WAREHOUSE_NAMES.values():
            if wh in df.index:
                df.loc[wh, "sales"] += direct
                break

    df["erp_revenue"] = df["sales"] + df["write-offs"]
    return (df.reset_index().rename(columns={"index": "shop_name"})
              .sort_values("erp_revenue", ascending=False)
              .reset_index(drop=True))


@st.cache_data(ttl=900)
def load_warehouse_direct_sales(date_from: str, date_to: str) -> pd.DataFrame:
    """Direct sales from warehouses (agent_id IN WAREHOUSE_IDS, oper_id=5) — rare,
    but the ERP counts them in the warehouse's revenue as a location.
    The sum over all warehouses — no breakdown needed, the volumes are tiny."""
    sql = f"""
        SELECT COALESCE(SUM(r.suma - r.discount), 0) AS revenue
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id = r.doc_id
        WHERE d.oper_id = 5 AND d.stan = '1' AND d.agent_id IN ({WAREHOUSE_IDS_STR})
          AND d.date_d BETWEEN %(date_from)s AND %(date_to)s
    """
    df = _query_union(sql, {"date_from": date_from, "date_to": date_to}, date_to=date_to)
    if df.empty:
        return 0.0
    return float(pd.to_numeric(df["revenue"], errors="coerce").fillna(0).sum())


ALL_STOCK_IDS_STR = ",".join(str(i) for i in WAREHOUSE_IDS + SHOP_IDS)


@st.cache_data(ttl=600)
def load_stock() -> pd.DataFrame:
    """Stock across all locations (warehouse + all shops), aggregated at tovar_id level."""
    sql = """
        SELECT z.tovar_id, t.name AS product_name,
               SUM(z.quantity_beg + z.quantity_p - z.quantity_v) AS stock
        FROM t_zal_tovar z
        JOIN t_tovar t ON t.tovar_id = z.tovar_id
        WHERE z.agent_id IN ({ids})
          AND z.zperiod_id = (SELECT MAX(zperiod_id) FROM t_zal_tovar)
        GROUP BY z.tovar_id, t.name
        HAVING stock > 0
    """
    df = _query_snapshot(sql, agent_ids=WAREHOUSE_IDS + SHOP_IDS)
    if not df.empty:
        df["stock"] = pd.to_numeric(df["stock"], errors="coerce").fillna(0)
        df["product_code"] = df["product_name"].apply(_extract_code)
    return df


@st.cache_data(ttl=600)
def load_stock_by_shop() -> pd.DataFrame:
    """Stock by shop WITHOUT warehouses (agent_id from SHOP_IDS), aggregated at tovar_id level.

    cost_price is taken from the catalogue (t_tovar.price_in) — the only complete source
    of cost for goods LYING on the shelf: it cannot be derived from the median of sales,
    because goods not sold in the period would remain without a price (a large and
    shop-dependent share of units), and capital would be understated.
    """
    sql = """
        SELECT z.agent_id,
               a.name AS shop_name,
               z.tovar_id,
               t.name AS product_name,
               t.price_in AS cost_price,
               ROUND(z.quantity_beg + z.quantity_p - z.quantity_v, 0) AS stock
        FROM t_zal_tovar z
        JOIN t_tovar t ON t.tovar_id = z.tovar_id
        JOIN agents a ON a.agent_id = z.agent_id
        WHERE z.agent_id IN ({ids})
          AND z.zperiod_id = (SELECT MAX(zperiod_id) FROM t_zal_tovar)
        HAVING stock > 0
    """
    df = _query_snapshot(sql, agent_ids=SHOP_IDS)
    if not df.empty:
        df["stock"] = pd.to_numeric(df["stock"], errors="coerce").fillna(0)
        df["cost_price"] = pd.to_numeric(df["cost_price"], errors="coerce").fillna(0)
        df["shop_name"] = df["agent_id"].map(SHOP_NAMES).fillna(df["shop_name"])
        df["product_code"] = df["product_name"].apply(_extract_code)
    return df


@st.cache_data(ttl=1800)
def load_stock_movements(date_from: str) -> pd.DataFrame:
    """Stock movements (for reconstructing stock levels).

    Every movement is signed: -qty for an outflow, +qty for a replenishment of a shop.
    oper_id: 1 (receipts), 4 (write-offs), 5 (sales), 6 (transfers), 7 (returns).
    """
    sql = f"""
        -- OPER 5: Sales (outflow from a shop)
        SELECT d.date_d, d.agent_id, r.tovar_id, -r.quantity as qty_signed
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id = r.doc_id
        WHERE d.oper_id = 5 AND d.stan = '1' AND d.agent_id IN ({SHOP_IDS_STR})
          AND d.date_d >= %(date_from)s

        UNION ALL

        -- OPER 1: Receipts to the warehouse (warehouse replenishment)
        SELECT d.date_d, 1 as agent_id, r.tovar_id, r.quantity as qty_signed
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id = r.doc_id
        WHERE d.oper_id = 1 AND d.stan = '1'
          AND d.date_d >= %(date_from)s

        UNION ALL

        -- OPER 6: Transfers out of a shop (outflow)
        SELECT d.date_d, d.agent_id, r.tovar_id, -r.quantity as qty_signed
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id = r.doc_id
        WHERE d.oper_id = 6 AND d.stan = '1'
          AND d.agent_id IN ({SHOP_IDS_STR})
          AND d.date_d >= %(date_from)s

        UNION ALL

        -- OPER 6: Transfers into a shop (replenishment)
        SELECT d.date_d, d.agent_to_id, r.tovar_id, r.quantity as qty_signed
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id = r.doc_id
        WHERE d.oper_id = 6 AND d.stan = '1'
          AND d.agent_to_id IN ({SHOP_IDS_STR})
          AND d.date_d >= %(date_from)s

        UNION ALL

        -- OPER 7: Customer returns (replenishment)
        SELECT d.date_d, d.agent_to_id, r.tovar_id, r.quantity as qty_signed
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id = r.doc_id
        WHERE d.oper_id = 7 AND d.stan = '1' AND d.agent_to_id IN ({SHOP_IDS_STR})
          AND d.date_d >= %(date_from)s

        UNION ALL

        -- OPER 4: Write-offs (outflow from a shop)
        SELECT d.date_d, d.agent_id, r.tovar_id, -r.quantity as qty_signed
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id = r.doc_id
        WHERE d.oper_id = 4 AND d.stan = '1' AND d.agent_id IN ({SHOP_IDS_STR})
          AND d.date_d >= %(date_from)s
    """
    # Movements are the second layer with overlapping database "tails" (branch
    # transfer documents may stay in main for a few days after the split).
    df = _query_union(sql, {"date_from": date_from}, tag_source=True)
    if not df.empty:
        df = drop_split_overlap(df, "date_d").drop(columns=["_src_db"])
    if not df.empty:
        df.rename(columns={"date_d": "move_date"}, inplace=True)
        df["move_date"] = pd.to_datetime(df["move_date"])
        df["qty_signed"] = pd.to_numeric(df["qty_signed"], errors="coerce").fillna(0)
    return df


@st.cache_data(ttl=600)
def load_warehouse_stock() -> pd.DataFrame:
    """Stock in warehouses (WAREHOUSE_IDS), without shops.

    Broken down by agent_id/location_name — callers that only need the total
    over all warehouses simply do .sum() on the stock column.
    """
    sql = """
        SELECT z.agent_id, z.tovar_id, t.name AS product_name,
               SUM(z.quantity_beg + z.quantity_p - z.quantity_v) AS stock
        FROM t_zal_tovar z
        JOIN t_tovar t ON t.tovar_id = z.tovar_id
        WHERE z.agent_id IN ({ids})
          AND z.zperiod_id = (SELECT MAX(zperiod_id) FROM t_zal_tovar)
        GROUP BY z.agent_id, z.tovar_id, t.name
        HAVING stock > 0
    """
    df = _query_snapshot(sql, agent_ids=WAREHOUSE_IDS)
    if not df.empty:
        df["stock"] = pd.to_numeric(df["stock"], errors="coerce").fillna(0)
        df["location_name"] = df["agent_id"].map(WAREHOUSE_NAMES)
        df["product_code"] = df["product_name"].apply(_extract_code)
    return df


@st.cache_data(ttl=1800)
def load_total_inventory_capital() -> pd.DataFrame:
    # Online channels are excluded — no physical stock/capital.
    ALL_IDS = WAREHOUSE_IDS + [i for i in SHOP_IDS if i not in ONLINE_SHOP_IDS]
    sql = """
        SELECT
            z.agent_id,
            a.name              AS location_name,
            COUNT(DISTINCT z.tovar_id) AS items,
            SUM(ROUND(z.quantity_beg + z.quantity_p - z.quantity_v, 0))
                                AS units,
            SUM(
                ROUND(z.quantity_beg + z.quantity_p - z.quantity_v, 0)
                * t.price_in
            )                   AS capital
        FROM t_zal_tovar z
        JOIN t_tovar t  ON t.tovar_id  = z.tovar_id
        JOIN agents  a  ON a.agent_id  = z.agent_id
        WHERE z.agent_id  IN ({ids})
          AND z.zperiod_id = (SELECT MAX(zperiod_id) FROM t_zal_tovar)
          AND t.price_in   > 0
          AND (z.quantity_beg + z.quantity_p - z.quantity_v) > 0
        GROUP BY z.agent_id, a.name
        ORDER BY capital DESC
    """
    df = _query_snapshot(sql, agent_ids=ALL_IDS)
    if df.empty:
        return df
    df["capital"] = pd.to_numeric(df["capital"], errors="coerce").fillna(0)
    df["location_name"] = df["agent_id"].map(SHOP_NAMES).fillna(df["location_name"])
    # ORDER BY in SQL only works within one database — re-sort after stitching
    return df.sort_values("capital", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=600)
def load_warehouse_stock_with_cost() -> pd.DataFrame:
    """Stock in warehouses (WAREHOUSE_IDS) with cost, broken down by agent_id."""
    sql = """
        SELECT
            z.agent_id,
            z.tovar_id,
            t.name        AS product_name,
            t.price_in    AS cost_price,
            ROUND(z.quantity_beg + z.quantity_p - z.quantity_v, 0) AS stock_qty
        FROM t_zal_tovar z
        JOIN t_tovar t ON t.tovar_id = z.tovar_id
        WHERE z.agent_id IN ({ids})
          AND z.zperiod_id = (SELECT MAX(zperiod_id) FROM t_zal_tovar)
          AND (z.quantity_beg + z.quantity_p - z.quantity_v) > 0
          AND t.price_in > 0
    """
    df = _query_snapshot(sql, agent_ids=WAREHOUSE_IDS)
    if df.empty:
        return df
    df["stock_qty"]  = pd.to_numeric(df["stock_qty"],  errors="coerce").fillna(0)
    df["cost_price"] = pd.to_numeric(df["cost_price"], errors="coerce").fillna(0)
    df["location_name"] = df["agent_id"].map(WAREHOUSE_NAMES)
    df["capital"]    = df["stock_qty"] * df["cost_price"]
    df["product_code"] = df["product_name"].apply(_extract_code)
    return df


@st.cache_data(ttl=600)
def load_stock_with_cost() -> pd.DataFrame:
    """Stock across the WHOLE chain (warehouse + all shops) with cost,
    aggregated at tovar_id level (SKU = a specific size+colour).

    Unlike load_warehouse_stock_with_cost() (warehouses only),
    this function covers the whole inventory — most goods physically lie
    in shops, not in the warehouse, so analyses like turnover/GMROI that were
    calculated on the warehouse alone saw only a small part of the real assortment.
    """
    sql = """
        SELECT
            z.tovar_id,
            t.name        AS product_name,
            t.price_in    AS cost_price,
            SUM(ROUND(z.quantity_beg + z.quantity_p - z.quantity_v, 0)) AS stock_qty
        FROM t_zal_tovar z
        JOIN t_tovar t ON t.tovar_id = z.tovar_id
        WHERE z.agent_id IN ({ids})
          AND z.zperiod_id = (SELECT MAX(zperiod_id) FROM t_zal_tovar)
          AND t.price_in > 0
        GROUP BY z.tovar_id, t.name, t.price_in
        HAVING stock_qty > 0
    """
    df = _query_snapshot(sql, agent_ids=WAREHOUSE_IDS + SHOP_IDS)
    if df.empty:
        return df
    df["stock_qty"]  = pd.to_numeric(df["stock_qty"],  errors="coerce").fillna(0)
    df["cost_price"] = pd.to_numeric(df["cost_price"], errors="coerce").fillna(0)
    df["capital"]    = df["stock_qty"] * df["cost_price"]
    df["product_code"] = df["product_name"].apply(_extract_code)
    return df




@st.cache_data(ttl=1800)
def load_card_purchases(days: int = 365) -> pd.DataFrame:
    """Purchases by discount cards over a one-year window — for the customer profile.

    children/hobby/address/married from r_discount_card are not pulled — these fields
    are dead in the database (placeholder values) and carry no real meaning.
    """
    sql = f"""
        SELECT dep.agent_id AS shop_id, a.name AS shop_name,
               c.discount_card_id AS card_id, c.date_of_birth AS dob,
               c.phone_mob AS phone,
               z.zakaz_id, z.date_z, z.suma AS spend
        FROM r_zakaz z
        JOIN r_shift sh ON sh.shift_id = z.shift_id
        JOIN department dep ON dep.dep_id = sh.dep_id
        LEFT JOIN agents a ON a.agent_id = dep.agent_id
        JOIN r_discount_card c ON c.discount_card_id = z.discount_card_id
        WHERE z.discount_card_id <> 0 AND z.stan = '1'
          AND z.date_z >= DATE_SUB(CURDATE(), INTERVAL %(days)s DAY)
          AND dep.agent_id IN ({SHOP_IDS_STR})
        GROUP BY dep.agent_id, a.name, c.discount_card_id, c.date_of_birth,
                 c.phone_mob, z.zakaz_id, z.date_z, z.suma
    """
    df = _query_union(sql, {"days": days})
    if df.empty:
        return df
    df["date_z"] = pd.to_datetime(df["date_z"])
    df["spend"] = pd.to_numeric(df["spend"], errors="coerce").fillna(0)
    df["shop_name"] = df["shop_id"].map(SHOP_NAMES).fillna(df["shop_name"])
    return df


@st.cache_data(ttl=1800)
def load_basket_categories(days: int = 180) -> pd.DataFrame:
    sql = f"""
        SELECT rr.zakaz_id AS oid,
               LOWER(TRIM(SUBSTRING_INDEX(t.name,' ',1))) AS category
        FROM r_zakaz_row rr
        JOIN r_zakaz z ON z.zakaz_id = rr.zakaz_id
        JOIN t_tovar t ON t.tovar_id = rr.tovar_id
        WHERE z.stan='1' AND z.date_z >= DATE_SUB(CURDATE(), INTERVAL %(days)s DAY)
    """
    return _query_union(sql, {"days": days})


@st.cache_data(ttl=1800)
def load_basket_stats(days: int = 90) -> pd.DataFrame:
    sql = f"""
        SELECT dep.agent_id AS shop_id, a.name AS shop_name,
               z.zakaz_id, z.date_z, COUNT(rr.zakaz_row_id) AS items
        FROM r_zakaz z
        JOIN r_shift sh ON sh.shift_id = z.shift_id
        JOIN department dep ON dep.dep_id = sh.dep_id
        LEFT JOIN agents a ON a.agent_id = dep.agent_id
        JOIN r_zakaz_row rr ON rr.zakaz_id = z.zakaz_id
        WHERE z.stan='1' AND z.date_z >= DATE_SUB(CURDATE(), INTERVAL %(days)s DAY)
          AND dep.agent_id IN ({SHOP_IDS_STR})
        GROUP BY dep.agent_id, a.name, z.zakaz_id, z.date_z
    """
    df = _query_union(sql, {"days": days})
    if df.empty:
        return df
    df["date_z"] = pd.to_datetime(df["date_z"])
    df["items"] = pd.to_numeric(df["items"], errors="coerce").fillna(0)
    df["shop_name"] = df["shop_id"].map(SHOP_NAMES).fillna(df["shop_name"])
    return df


@st.cache_data(ttl=1800)
def load_sales_daily_by_tovar(date_from: str) -> pd.DataFrame:
    """Daily sales per item (tovar_id) for sell-through and elasticity.

    Aggregate: by day, summing sales (oper 10, 5) minus returns (oper 7).
    """
    sql = f"""
        SELECT d.date_d, r.tovar_id, SUM(r.quantity) AS qty,
               SUM(r.suma - r.discount) AS revenue
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id = r.doc_id
        WHERE d.oper_id IN (10, 5) AND d.stan='1' AND d.agent_id IN ({SHOP_IDS_STR})
          AND d.date_d >= %(date_from)s
        GROUP BY d.date_d, r.tovar_id

        UNION ALL

        SELECT d.date_d, r.tovar_id, -SUM(r.quantity) AS qty,
               -SUM(r.suma - r.discount) AS revenue
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id = r.doc_id
        WHERE d.oper_id = 7 AND d.stan='1' AND d.agent_to_id IN ({SHOP_IDS_STR})
          AND d.date_d >= %(date_from)s
        GROUP BY d.date_d, r.tovar_id
    """
    df = _query_union(sql, {"date_from": date_from})
    if df.empty:
        return df
    df["date_d"] = pd.to_datetime(df["date_d"])
    df.rename(columns={"date_d": "sale_date"}, inplace=True)
    for col in ("qty", "revenue"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df.groupby(["sale_date", "tovar_id"], as_index=False).agg({"qty": "sum", "revenue": "sum"})


@st.cache_data(ttl=1800)
def load_first_receipt_dates() -> pd.DataFrame:
    """First receipt date of each item (tovar_id) over all history."""
    sql = """
        SELECT r.tovar_id, t.name AS product_name, MIN(d.date_d) AS first_receipt
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id = r.doc_id
        JOIN t_tovar t ON t.tovar_id = r.tovar_id
        WHERE d.oper_id = 1 AND d.stan = '1'
        GROUP BY r.tovar_id, t.name
    """
    df = _query_union(sql)
    if df.empty:
        return df
    df["first_receipt"] = pd.to_datetime(df["first_receipt"])
    df["product_code"] = df["product_name"].apply(_extract_code)
    return df


@st.cache_data(ttl=1800)
def load_reprices(date_from: str) -> pd.DataFrame:
    """Raw repricing rows (oper_id=13) from all locations."""
    sql = f"""
        SELECT d.doc_id, d.date_d, d.agent_id, r.tovar_id, t.name AS product_name,
               r.quantity, r.price AS old_price, r.price_add AS new_price,
               r.price_in AS cost_price
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id = r.doc_id
        JOIN t_tovar t ON t.tovar_id = r.tovar_id
        WHERE d.oper_id = 13 AND d.stan = '1' AND d.date_d >= %(date_from)s
    """
    # tag_source + drop_split_overlap: repricing is one of the two layers where
    # database "tails" overlap. Without this those days would be counted twice.
    df = _query_union(sql, {"date_from": date_from}, tag_source=True)
    if df.empty:
        return df
    df = drop_split_overlap(df, "date_d").drop(columns=["_src_db"])
    if df.empty:
        return df
    df["reprice_date"] = pd.to_datetime(df["date_d"]).dt.date
    df.drop("date_d", axis=1, inplace=True)
    for col in ("quantity", "old_price", "new_price", "cost_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["shop_id"] = df["agent_id"]
    df["shop_name"] = df["shop_id"].map(SHOP_NAMES).fillna("")
    df["product_code"] = df["product_name"].apply(_extract_code)
    return df


@st.cache_data(ttl=1800)
def load_document(doc_id: int) -> dict:
    """Full content of ONE document — header + rows, for printing a delivery note.

    The ERP does not store printed forms in the database (the program renders them itself),
    but all the data needed to reproduce the delivery note is here.

    Two important details about amounts:
      • in the ROWS (t_ruh_tovar) price/suma is the RETAIL price, and price_in
        is always 0: there is no historical cost per row;
      • in the HEADER (document.suma) is the amount AT COST at the time the
        document was created — i.e. historical. It can differ noticeably from
        today's catalogue.

    doc_ids of branch documents arrive already shifted by BRANCH_ID_OFFSET
    (see _shift_branch_ids) — the shift is removed here before the query.
    """
    doc_id = int(doc_id)
    is_branch = doc_id >= BRANCH_ID_OFFSET
    native_id = doc_id - BRANCH_ID_OFFSET if is_branch else doc_id
    database = BRANCH_DB if is_branch else MAIN_DB
    if database not in _existing_databases():
        return {}

    head = _query("""
        SELECT d.doc_id, d.number_d, d.date_d, d.time_d, d.oper_id,
               d.number_doc, d.date_doc, d.pryzn,
               d.suma AS suma_cost, d.pdv,
               d.user, d.author,
               af.name AS from_name, at2.name AS to_name
        FROM document d
        LEFT JOIN agents af  ON af.agent_id  = d.agent_id
        LEFT JOIN agents at2 ON at2.agent_id = d.agent_to_id
        WHERE d.doc_id = %(id)s
    """, {"id": native_id}, database=database)
    if head.empty:
        return {}

    rows = _query("""
        SELECT t.name AS product_name, r.quantity, r.price, r.suma,
               t.price_in AS cost_now
        FROM t_ruh_tovar r
        JOIN t_tovar t ON t.tovar_id = r.tovar_id
        WHERE r.doc_id = %(id)s
        ORDER BY t.name
    """, {"id": native_id}, database=database)
    for col in ("quantity", "price", "suma", "cost_now"):
        if col in rows.columns:
            rows[col] = pd.to_numeric(rows[col], errors="coerce").fillna(0)

    h = head.iloc[0].to_dict()
    h["suma_cost"] = pd.to_numeric(h.get("suma_cost"), errors="coerce")
    h["oper_name"] = OPER_NAMES.get(int(h["oper_id"]), f"operation {h['oper_id']}")
    h["database"] = database
    return {"head": h, "rows": rows}


@st.cache_data(ttl=900)
def load_receipts(date_from: str, date_to: str) -> pd.DataFrame:
    """Receipt history of goods from suppliers (oper_id=1: 'Receipt to warehouse').

    Cost is returned TWICE:
      cost_price_at_receipt / cost_amount — HISTORICAL, at the time of receipt
        (r.price_obl / r.suma_obl). This is what reports about amounts need.
      cost_price_current — today's catalogue cost (t.price_in), kept for a
        "what it cost then vs now" comparison.

    Source: the document table with oper_id=1, via t_ruh_tovar + t_tovar.
    IMPORTANT: agent_to_id is the destination location, and it is NOT always a
    warehouse: many documents are direct deliveries to shops, so there is no
    location filter here.
    """
    sql = """
        SELECT d.doc_id,
               d.date_d                                        AS receipt_date,
               d.agent_to_id                                   AS shop_id,
               a.name                                          AS shop_name,
               r.tovar_id,
               t.name                                          AS product_name,
               r.quantity                                      AS qty_received,
               r.price                                         AS retail_price_at_receipt,
               t.price_in                                      AS cost_price_current,
               -- Historical cost: the purchase price AT THE TIME of receipt.
               -- It is the right one for reports; cost_price_current is today's
               -- catalogue cost, kept for a "then vs now" comparison.
               r.price_obl                                     AS cost_price_at_receipt,
               r.suma_obl                                      AS cost_amount,
               r.suma                                          AS receipt_amount
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id = r.doc_id
        JOIN t_tovar t ON t.tovar_id = r.tovar_id
        LEFT JOIN agents a ON a.agent_id = d.agent_to_id
        WHERE d.oper_id = 1
          AND d.stan = '1'
          AND d.date_d BETWEEN %(date_from)s AND %(date_to)s
        ORDER BY d.date_d DESC, d.doc_id DESC
    """
    # tag_source + drop_split_overlap: when a branch database is created, an OPENING
    # BALANCE is often recorded in it as a one-day "receipt" into all branch locations.
    # That is not a supplier delivery but a transfer of what was already on the shelves
    # (the real history of these units is in main). Without the filter "Receipt history"
    # would show a phantom delivery note and the "received for how much" total would be
    # overstated. load_stock_movements uses the same logic, so the two loaders agree.
    df = _query_union(sql, {"date_from": date_from, "date_to": date_to},
                      date_to=date_to, tag_source=True)
    if df.empty:
        return df
    df = drop_split_overlap(df, "receipt_date",
                            agent_cols=("shop_id", "agent_to_id", "agent_id"))
    if df.empty:
        return df
    df = df.drop(columns=["_src_db"])

    df["receipt_date"] = pd.to_datetime(df["receipt_date"])
    for col in ("qty_received", "retail_price_at_receipt", "cost_price_current",
                "cost_price_at_receipt", "cost_amount", "receipt_amount"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["shop_name"] = df["shop_id"].map(SHOP_NAMES).fillna(df["shop_name"])
    df["product_code"] = df["product_name"].apply(_extract_code)

    # ORDER BY in SQL only works within one database — re-sort after stitching
    return df.sort_values(["receipt_date", "doc_id"], ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
#  HOURLY CHECKS (for traffic→buyers conversion, the "Conversions" tab)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=900)
def load_checks_hourly(date_from: str, date_to: str) -> pd.DataFrame:
    """Checks/items/revenue by day and hour, for traffic conversion.

    The shop is determined ONLY via r_zakaz.shift_id → r_shift.dep_id →
    the physical shop.

    Only checks with an actual payment (CHECK_REVENUE_CALC_TYPES) are counted — the
    same filter as in _load_recent_sales_from_checks(): without it a share of
    checks are unclosed orders/reservations that never become a sale and would
    distort both conversion (a check without a purchase) and revenue (1.5-3×).

    The hour comes from r_zakaz.time_open (local time, same as the visitor
    counters — counters.py). SUM(rr.suma_discount) is used deliberately, because
    the check header total overstates the actual amount.
    """
    calc_types = ",".join(str(t) for t in CHECK_REVENUE_CALC_TYPES)
    sql = f"""
        SELECT dep.agent_id            AS shop_id,
               a.name                  AS shop_name,
               z.date_z                AS date,
               HOUR(z.time_open)       AS hour,
               COUNT(DISTINCT z.zakaz_id) AS checks,
               COUNT(rr.zakaz_row_id)  AS items,
               SUM(CASE WHEN LOWER(TRIM(SUBSTRING_INDEX(t.name,' ',1)))
                             IN ({_SOCKS_SQL_IN}) THEN 1 ELSE 0 END) AS items_socks,
               SUM(rr.suma_discount)   AS revenue
        FROM r_zakaz z
        JOIN r_shift sh      ON sh.shift_id = z.shift_id
        JOIN department dep  ON dep.dep_id  = sh.dep_id
        LEFT JOIN agents a   ON a.agent_id  = dep.agent_id
        JOIN r_zakaz_row rr  ON rr.zakaz_id = z.zakaz_id
        -- LEFT, not INNER: t_tovar is needed here ONLY to tell socks apart.
        -- With INNER a check row for a product deleted from the catalogue would silently vanish —
        -- and the item count (hence UPT) would drop without any signal.
        LEFT JOIN t_tovar t  ON t.tovar_id  = rr.tovar_id
        JOIN (SELECT DISTINCT zakaz_id FROM r_zakaz_calculation
              WHERE type_calculation_id IN ({calc_types})) pay
             ON pay.zakaz_id = z.zakaz_id
        WHERE z.stan = '1'
          AND dep.agent_id IN ({SHOP_IDS_STR})
          AND z.date_z BETWEEN %(date_from)s AND %(date_to)s
        GROUP BY dep.agent_id, a.name, z.date_z, HOUR(z.time_open)
    """
    df = _query_union(sql, {"date_from": date_from, "date_to": date_to}, date_to=date_to)
    if df.empty:
        return df

    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce").fillna(0).astype(int)
    for col in ("checks", "items", "items_socks", "revenue"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["shop_name"] = df["shop_id"].map(SHOP_NAMES).fillna(df["shop_name"])

    # A single check is an atomic transaction of one database, so duplicates of
    # (shop_id, date, hour) can only come from different parts of the UNION —
    # aggregate them again.
    return df.groupby(["shop_id", "shop_name", "date", "hour"], as_index=False).agg(
        {"checks": "sum", "items": "sum", "items_socks": "sum", "revenue": "sum"}
    )


@st.cache_data(ttl=900)
def load_checks_daily(date_from: str, date_to: str) -> pd.DataFrame:
    """The same as load_checks_hourly(), but aggregated by day (no hour).

    A lighter query without HOUR() — for cases where hourly detail is not needed
    (daily/weekly/monthly conversion breakdowns).
    """
    calc_types = ",".join(str(t) for t in CHECK_REVENUE_CALC_TYPES)
    sql = f"""
        SELECT dep.agent_id            AS shop_id,
               a.name                  AS shop_name,
               z.date_z                AS date,
               COUNT(DISTINCT z.zakaz_id) AS checks,
               COUNT(rr.zakaz_row_id)  AS items,
               SUM(CASE WHEN LOWER(TRIM(SUBSTRING_INDEX(t.name,' ',1)))
                             IN ({_SOCKS_SQL_IN}) THEN 1 ELSE 0 END) AS items_socks,
               SUM(rr.suma_discount)   AS revenue
        FROM r_zakaz z
        JOIN r_shift sh      ON sh.shift_id = z.shift_id
        JOIN department dep  ON dep.dep_id  = sh.dep_id
        LEFT JOIN agents a   ON a.agent_id  = dep.agent_id
        JOIN r_zakaz_row rr  ON rr.zakaz_id = z.zakaz_id
        -- LEFT, not INNER: t_tovar is needed here ONLY to tell socks apart.
        -- With INNER a check row for a product deleted from the catalogue would silently vanish —
        -- and the item count (hence UPT) would drop without any signal.
        LEFT JOIN t_tovar t  ON t.tovar_id  = rr.tovar_id
        JOIN (SELECT DISTINCT zakaz_id FROM r_zakaz_calculation
              WHERE type_calculation_id IN ({calc_types})) pay
             ON pay.zakaz_id = z.zakaz_id
        WHERE z.stan = '1'
          AND dep.agent_id IN ({SHOP_IDS_STR})
          AND z.date_z BETWEEN %(date_from)s AND %(date_to)s
        GROUP BY dep.agent_id, a.name, z.date_z
    """
    df = _query_union(sql, {"date_from": date_from, "date_to": date_to}, date_to=date_to)
    if df.empty:
        return df

    df["date"] = pd.to_datetime(df["date"]).dt.date
    for col in ("checks", "items", "items_socks", "revenue"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["shop_name"] = df["shop_id"].map(SHOP_NAMES).fillna(df["shop_name"])

    return df.groupby(["shop_id", "shop_name", "date"], as_index=False).agg(
        {"checks": "sum", "items": "sum", "items_socks": "sum", "revenue": "sum"}
    )


@st.cache_data(ttl=900)
def load_checks_cards(date_from: str, date_to: str) -> pd.DataFrame:
    """Checks with their loyalty card — for the repeat-customer metric.

    One row = one paid check: shop, date, discount_card_id (0 if the
    customer has no card). The same payment filter as in load_checks_daily/
    hourly, so that "identification" is computed from the same base of checks.
    """
    calc_types = ",".join(str(t) for t in CHECK_REVENUE_CALC_TYPES)
    sql = f"""
        SELECT dep.agent_id AS shop_id, a.name AS shop_name,
               z.date_z AS date, z.zakaz_id, z.discount_card_id AS card_id
        FROM r_zakaz z
        JOIN r_shift sh      ON sh.shift_id = z.shift_id
        JOIN department dep  ON dep.dep_id  = sh.dep_id
        LEFT JOIN agents a   ON a.agent_id  = dep.agent_id
        JOIN (SELECT DISTINCT zakaz_id FROM r_zakaz_calculation
              WHERE type_calculation_id IN ({calc_types})) pay
             ON pay.zakaz_id = z.zakaz_id
        WHERE z.stan = '1'
          AND dep.agent_id IN ({SHOP_IDS_STR})
          AND z.date_z BETWEEN %(date_from)s AND %(date_to)s
        GROUP BY dep.agent_id, a.name, z.date_z, z.zakaz_id, z.discount_card_id
    """
    df = _query_union(sql, {"date_from": date_from, "date_to": date_to}, date_to=date_to)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["card_id"] = pd.to_numeric(df["card_id"], errors="coerce").fillna(0).astype(int)
    df["shop_name"] = df["shop_id"].map(SHOP_NAMES).fillna(df["shop_name"])
    return df.drop_duplicates(subset=["shop_id", "zakaz_id"])


@st.cache_data(ttl=900)
def load_checks_by_category(date_from: str, date_to: str) -> pd.DataFrame:
    """Items/checks/revenue by day, shop and CATEGORY (POS-check layer).

    Needed to compute "items per visitor" by category: conversion only shows how many
    people bought, not how much each took, and a discount may move exactly the
    second factor.

    IMPORTANT about `checks`: it is COUNT(DISTINCT zakaz_id) WITHIN A CATEGORY. A check
    with a T-shirt and trousers goes into both categories, so the sum of checks across
    categories is LARGER than the shop's total number of checks. For conversion
    (checks/visitors) these values must NOT be summed across categories — they are
    valid only within their own category.

    `items` = COUNT of check rows, as in load_checks_hourly (not SUM(quantity)) —
    so that "items per check" means the same everywhere.

    The category is taken from the RAW first word of the name and canonicalised in
    Python via category_from_name() — the same code as in load_sales.
    """
    calc_types = ",".join(str(t) for t in CHECK_REVENUE_CALC_TYPES)
    sql = f"""
        SELECT dep.agent_id               AS shop_id,
               z.date_z                   AS date,
               SUBSTRING_INDEX(t.name, ' ', 1) AS raw_first_word,
               COUNT(DISTINCT z.zakaz_id) AS checks,
               COUNT(rr.zakaz_row_id)     AS items,
               SUM(rr.quantity)           AS units,
               SUM(rr.suma_discount)      AS revenue
        FROM r_zakaz z
        JOIN r_shift sh      ON sh.shift_id = z.shift_id
        JOIN department dep  ON dep.dep_id  = sh.dep_id
        JOIN r_zakaz_row rr  ON rr.zakaz_id = z.zakaz_id
        JOIN t_tovar t       ON t.tovar_id  = rr.tovar_id
        JOIN (SELECT DISTINCT zakaz_id FROM r_zakaz_calculation
              WHERE type_calculation_id IN ({calc_types})) pay
             ON pay.zakaz_id = z.zakaz_id
        WHERE z.stan = '1'
          AND dep.agent_id IN ({SHOP_IDS_STR})
          AND z.date_z BETWEEN %(date_from)s AND %(date_to)s
        GROUP BY dep.agent_id, z.date_z, SUBSTRING_INDEX(t.name, ' ', 1)
    """
    df = _query_union(sql, {"date_from": date_from, "date_to": date_to}, date_to=date_to)
    if df.empty:
        return pd.DataFrame(columns=["shop_id", "shop_name", "date", "category",
                                     "checks", "items", "units", "revenue"])

    df["date"] = pd.to_datetime(df["date"]).dt.date
    for col in ("checks", "items", "units", "revenue"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["category"] = category_from_name(df["raw_first_word"])
    df["shop_name"] = df["shop_id"].map(SHOP_NAMES).fillna("")

    return df.groupby(["shop_id", "shop_name", "date", "category"], as_index=False).agg(
        {"checks": "sum", "items": "sum", "units": "sum", "revenue": "sum"}
    )


@st.cache_data(ttl=1800)
def load_daily_sales_by_tovar_shop(date_from: str, date_to: str) -> pd.DataFrame:
    """Daily sales by date × tovar_id × shop_id (sales minus returns).

    Needed for price elasticity: it requires the reaction of a specific product's sales
    in a specific group of shops to a price change, while the existing
    load_sales_daily_by_tovar() aggregates over the whole chain and cannot be split
    into slices (with branch / without / branch only).
    """
    sql = f"""
        SELECT d.date_d AS date, d.agent_id AS shop_id, r.tovar_id,
               SUM(r.quantity) AS qty
        FROM t_ruh_tovar r JOIN document d ON d.doc_id = r.doc_id
        WHERE d.oper_id IN (10, 5) AND d.stan='1' AND d.agent_id IN ({SHOP_IDS_STR})
          AND d.date_d BETWEEN %(a)s AND %(b)s
        GROUP BY d.date_d, d.agent_id, r.tovar_id

        UNION ALL

        SELECT d.date_d AS date, d.agent_to_id AS shop_id, r.tovar_id,
               -SUM(r.quantity) AS qty
        FROM t_ruh_tovar r JOIN document d ON d.doc_id = r.doc_id
        WHERE d.oper_id = 7 AND d.stan='1' AND d.agent_to_id IN ({SHOP_IDS_STR})
          AND d.date_d BETWEEN %(a)s AND %(b)s
        GROUP BY d.date_d, d.agent_to_id, r.tovar_id
    """
    df = _query_union(sql, {"a": date_from, "b": date_to}, date_to=date_to)
    if df.empty:
        return pd.DataFrame(columns=["date", "shop_id", "tovar_id", "qty"])
    df["date"] = pd.to_datetime(df["date"])
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0)
    df["shop_id"] = pd.to_numeric(df["shop_id"], errors="coerce")
    return df.groupby(["date", "shop_id", "tovar_id"], as_index=False)["qty"].sum()


@st.cache_data(ttl=1800)
def load_tovar_catalog() -> pd.DataFrame:
    """Product catalogue: tovar_id → name (to determine the category)."""
    df = _query_union("SELECT tovar_id, name FROM t_tovar")
    if df.empty:
        return pd.DataFrame(columns=["tovar_id", "name"])
    return df.drop_duplicates("tovar_id")


def extract_code(name: str) -> str:
    """Public wrapper around _extract_code — the SKU from a product name.

    Needed by pages that match the product catalogue with sales:
    the SKU is never stored as a separate field, it is always derived from the name.
    """
    return _extract_code(name)


@st.cache_data(ttl=1800)
def load_product_catalog() -> pd.DataFrame:
    """Product catalogue with SKU and prices — the source of truth about a product's existence.

    Why separate from load_tovar_catalog(): search on the "Product search" page
    used to look ONLY within the sales of the selected period, so any SKU without
    sales in those dates (seasonal, new, or just sitting on a shelf) showed
    "Nothing found" — although it exists in the database and has stock. Now the
    search has somewhere to fall back to when there are no matches in the period's sales.

    Deduplication by NAME, not by tovar_id: the catalogue is copied when a branch
    database is split off, and after the branch key shift (_shift_branch_ids) the same
    product arrives as two rows with different ids.
    """
    df = _query_union(
        "SELECT tovar_id, name AS product_name, "
        "       price_out AS retail_price, price_in AS cost_price "
        "FROM t_tovar"
    )
    if df.empty:
        return pd.DataFrame(columns=["tovar_id", "product_name", "product_code",
                                     "retail_price", "cost_price"])
    df = df.drop_duplicates(subset=["product_name"], keep="first").copy()
    for col in ("retail_price", "cost_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["product_code"] = df["product_name"].apply(_extract_code)
    return df.reset_index(drop=True)


@st.cache_data(ttl=900)
def load_product_sales_history(product_code: str) -> pd.DataFrame:
    """The ENTIRE sales history of one SKU from the document layer, without a period limit.

    Used when there are no sales in the selected period: showing when the
    product last sold is the only answer that explains an empty result.

    A name filter (LIKE %code%) pre-selects in SQL, and the exact SKU match is
    checked in pandas with the same _extract_code as everywhere else:
    LIKE would match, e.g., 14301 inside 114301.
    """
    code = str(product_code).strip()
    if not code:
        return pd.DataFrame()
    sql = """
        SELECT d.date_d      AS sale_date,
               d.agent_id    AS shop_id,
               t.name        AS product_name,
               r.quantity,
               (r.suma - r.discount) AS revenue
        FROM t_ruh_tovar r
        JOIN document d ON d.doc_id   = r.doc_id
        JOIN t_tovar  t ON t.tovar_id = r.tovar_id
        WHERE d.oper_id IN (5, 10)
          AND d.stan = '1'
          AND t.name LIKE %(pat)s
    """
    df = _query_union(sql, {"pat": f"%{code}%"})
    if df.empty:
        return pd.DataFrame()
    df = df[df["product_name"].apply(_extract_code) == code].copy()
    if df.empty:
        return df
    df["sale_date"] = pd.to_datetime(df["sale_date"], errors="coerce")
    for col in ("quantity", "revenue"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["shop_name"] = df["shop_id"].map(SHOP_NAMES).fillna(df["shop_id"].astype(str))
    return df.dropna(subset=["sale_date"]).reset_index(drop=True)


# ── DEMO MODE ────────────────────────────────────────────────────────────────
# Without a configured database every public loader is replaced by its synthetic
# twin from demo_data.py (same columns and dtypes), so the whole UI works out of
# the box. Functions built on top of the loaders (e.g. load_erp_revenue) keep
# their real implementation and simply call the demo loaders.
if DEMO_MODE:
    for _fn_name in _demo.OVERRIDES:
        globals()[_fn_name] = getattr(_demo, _fn_name)
    _existing_databases = lambda: {MAIN_DB}  # noqa: E731
