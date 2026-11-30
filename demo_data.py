# -*- coding: utf-8 -*-
"""Synthetic demo data — a fictional apparel chain, generated on the fly.

When no database is configured (see db.DEMO_MODE), db.py replaces every public
`load_*` function with the function of the same name from this module, and
counters.py takes visitor traffic from `counter_traffic()`. The result has
exactly the same columns and dtypes as the real loaders, so every page of the
app works without a database.

The world is deterministic (fixed random seed) and is generated once per
process (~a few seconds). Nothing here is real: shops, products, customers,
phone numbers and figures are all made up.

Ingredients of the simulation:
  • ~20 product categories with seasonal profiles and price elasticities;
  • ~300 models (size × colour variants) with launch dates, life cycles,
    end-of-season markdowns and occasional price increases;
  • 8 physical shops + an online channel, 2 warehouses, a new shop opening
    mid-history;
  • POS checks with 1-4 items, loyalty cards with repeat customers;
  • visitor counters in 6 shops (with a late install and a few dead days);
  • receipts, replenishment transfers, returns, write-offs and a stock snapshot.
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd

# ── LOCATIONS ────────────────────────────────────────────────────────────────

SHOPS = {
    11: "Store Central",
    12: "Store Riverside",
    13: "Store Old Town",
    14: "Store Mall North",
    15: "Store Mall South",
    16: "Store Station",
    17: "Store Park",
    18: "Store Harbour",
    19: "Online Store",
}
WAREHOUSES = {1: "Main Warehouse", 2: "Outlet Warehouse"}
ONLINE_SHOP_IDS = [19]
PHYSICAL_IDS = [i for i in SHOPS if i not in ONLINE_SHOP_IDS]
# shop agent_id → cash-desk department id (POS-check layer)
AGENT_TO_DEP = {sid: 100 + i for i, sid in enumerate(PHYSICAL_IDS, start=1)}
# visitor counter group_id → shop agent_id (shops 17 and 18 have no counter)
COUNTER_GROUP_TO_SHOP = {501: 11, 502: 12, 503: 13, 504: 14, 505: 15, 506: 16}

_SHOP_WEIGHT = {11: 1.45, 12: 1.10, 13: 0.95, 14: 1.30, 15: 1.00,
                16: 0.70, 17: 0.60, 18: 0.85, 19: 0.80}
_SHOP_CONVERSION = {11: 0.105, 12: 0.090, 13: 0.120, 14: 0.075, 15: 0.085, 16: 0.110}
# shop 18 opens later — gives the "new location" effect in year-over-year views
_SHOP_OPEN = {18: date(2025, 9, 1)}

START = date(2024, 1, 1)

# ── CATALOGUE ────────────────────────────────────────────────────────────────
# name, base retail price, season profile, number of models, elasticity, sized?
_CATEGORIES = [
    ("Dress", 1899, "summer", 22, 1.8, True),
    ("Trousers", 1599, "flat", 20, 1.4, True),
    ("Jeans", 1799, "flat", 14, 1.3, True),
    ("T-shirt", 699, "summer", 20, 2.2, True),
    ("Shirt", 1299, "flat", 12, 1.6, True),
    ("Blouse", 1199, "flat", 14, 1.7, True),
    ("Sweater", 1699, "winter", 16, 1.5, True),
    ("Coat", 4299, "winter", 10, 1.1, True),
    ("Jacket", 2999, "midseason", 12, 1.2, True),
    ("Skirt", 1199, "summer", 12, 1.9, True),
    ("Shorts", 899, "summer", 10, 2.1, True),
    ("Top", 599, "summer", 14, 2.4, True),
    ("Cardigan", 1499, "midseason", 10, 1.6, True),
    ("Hoodie", 1499, "winter", 12, 1.5, True),
    ("Leggings", 699, "flat", 8, 1.2, True),
    ("Belt", 690, "flat", 8, 0.9, False),
    ("Bag", 1490, "flat", 10, 1.0, False),
    ("Scarf", 590, "winter", 8, 1.3, False),
    ("Gloves", 490, "winter", 6, 1.4, False),
    ("Socks", 99, "flat", 10, 0.8, False),
]
_COLOURS = ["black", "white", "beige", "blue", "grey", "milk", "olive", "pink",
            "red", "navy", "brown", "khaki", "dark-blue", "mint"]
_SIZES = [("40", "XS"), ("42", "S"), ("44", "M"), ("46", "L"), ("48", "XL")]
_SIZE_WEIGHTS = np.array([0.12, 0.26, 0.30, 0.21, 0.11])

_SEASON = {
    "summer":    [0.30, 0.30, 0.55, 0.90, 1.30, 1.60, 1.65, 1.40, 0.85, 0.50, 0.30, 0.30],
    "winter":    [1.50, 1.30, 0.80, 0.45, 0.25, 0.15, 0.15, 0.25, 0.70, 1.20, 1.60, 1.80],
    "midseason": [0.50, 0.70, 1.30, 1.50, 1.00, 0.50, 0.40, 0.60, 1.40, 1.60, 1.10, 0.60],
    "flat":      [0.85, 0.85, 0.95, 1.00, 1.00, 0.95, 0.95, 1.00, 1.05, 1.05, 1.10, 1.30],
}
# months in which a model of each profile is usually launched
_LAUNCH_MONTHS = {"summer": [3, 4, 5], "winter": [9, 10, 11],
                  "midseason": [2, 3, 8, 9], "flat": list(range(1, 13))}
_WEEKDAY = np.array([0.85, 0.90, 0.95, 1.00, 1.10, 1.35, 1.15])
_HOUR_PROFILE = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0,          # 00-09
                          0.05, 0.07, 0.09, 0.10, 0.10, 0.10,    # 10-15
                          0.11, 0.12, 0.11, 0.09, 0.06, 0, 0, 0])  # 16-23
_HOUR_PROFILE = _HOUR_PROFILE / _HOUR_PROFILE.sum()
_TARGET_UNITS_PER_DAY = 85.0


def _end() -> date:
    return date.today()


def _ts(x) -> pd.Timestamp:
    return pd.Timestamp(str(x)[:10])


# ── WORLD GENERATION ─────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _world() -> dict:
    import db  # late import: db imports this module at load time

    rng = np.random.default_rng(20240101)
    end = _end()
    days = pd.date_range(START, end, freq="D")
    n_days = len(days)
    months = days.month.values
    weekdays = days.weekday.values

    # ── models and variants ──
    models, variants = [], []
    used_codes = set()
    tid = 1
    for cat, base_price, season, n_models, elast, sized in _CATEGORIES:
        for _ in range(n_models):
            code = int(rng.integers(1000, 9999))
            while code in used_codes:
                code = int(rng.integers(1000, 9999))
            used_codes.add(code)
            price = round(base_price * rng.uniform(0.8, 1.35) / 10) * 10 - 1
            markup = rng.uniform(1.7, 2.3)                       # price = cost × (1 + markup)
            cost = round(price / (1 + markup), 2)
            # launch date aligned with the season
            year = int(rng.choice([2023, 2024, 2025, 2026], p=[0.15, 0.32, 0.33, 0.20]))
            month = int(rng.choice(_LAUNCH_MONTHS[season]))
            launch = date(year, month, int(rng.integers(1, 28)))
            if launch > end - timedelta(days=10):
                launch = end - timedelta(days=int(rng.integers(10, 60)))
            evergreen = rng.random() < 0.18
            life = int(rng.integers(120, 260)) if not evergreen else 2000
            popularity = float(rng.lognormal(0, 0.9))
            colours = list(rng.choice(_COLOURS, size=int(rng.integers(1, 4)), replace=False))
            m = dict(mid=len(models), category=cat, code=code, price=float(price), cost=float(cost),
                     season=season, elast=elast, launch=launch, life=life,
                     popularity=popularity, evergreen=evergreen, first_tid=tid)
            for col in colours:
                if sized:
                    for (num, sz), w in zip(_SIZES, _SIZE_WEIGHTS):
                        variants.append(dict(tovar_id=tid, mid=m["mid"], colour=col, size=sz,
                                             weight=w / len(colours),
                                             name=f"{cat} {code} {col} - {num}({sz})"))
                        tid += 1
                else:
                    variants.append(dict(tovar_id=tid, mid=m["mid"], colour=col, size=None,
                                         weight=1 / len(colours),
                                         name=f"{cat} {code} {col} one size"))
                    tid += 1
            models.append(m)
    # gift certificates (no SKU code in the name)
    gift_mid = len(models)
    models.append(dict(mid=gift_mid, category="Gift", code=0, price=1000.0, cost=1000.0,
                       season="flat", elast=0.0, launch=START, life=2000, popularity=0.15,
                       evergreen=True, first_tid=tid))
    variants.append(dict(tovar_id=tid, mid=gift_mid, colour="", size=None, weight=1.0,
                         name="Gift certificate 1000UAH"))
    tid += 1

    mdf = pd.DataFrame(models)
    vdf = pd.DataFrame(variants)
    n_models = len(mdf)

    # ── price paths: markdown waves and price increases ──
    price_path = np.repeat(mdf["price"].values[None, :], n_days, axis=0)
    waves = []  # (date, mid, old_price, new_price)
    day_index = {d.date(): i for i, d in enumerate(days)}
    for m in models:
        if m["mid"] == gift_mid:
            continue
        events = []
        if m["evergreen"]:
            # evergreen products: one small price increase, maybe a sale later
            if rng.random() < 0.45:
                events.append((m["launch"] + timedelta(days=int(rng.integers(60, 400))), 1.10))
            if rng.random() < 0.35:
                events.append((m["launch"] + timedelta(days=int(rng.integers(300, 700))), 0.75))
        else:
            if rng.random() < 0.12:
                events.append((m["launch"] + timedelta(days=int(rng.integers(20, 50))), 1.08))
            events.append((m["launch"] + timedelta(days=int(m["life"] * rng.uniform(0.55, 0.8))),
                           rng.choice([0.8, 0.7, 0.6])))
            if rng.random() < 0.6:
                events.append((m["launch"] + timedelta(days=int(m["life"] * rng.uniform(0.95, 1.3))),
                               rng.choice([0.75, 0.65])))
        cur = m["price"]
        for when, factor in sorted(events):
            if when <= START or when > end:
                if when <= START:
                    cur = round(cur * factor / 10) * 10 - 1
                    price_path[:, m["mid"]] = cur
                continue
            new = max(round(cur * factor / 10) * 10 - 1, m["cost"] * 1.05)
            new = float(round(new))
            i = day_index[when]
            price_path[i:, m["mid"]] = new
            waves.append((when, m["mid"], cur, new))
            cur = new

    # ── demand intensity per (day, model) ──
    season_mx = np.array([_SEASON[s] for s in mdf["season"]]).T        # 12 × M
    season_f = season_mx[months - 1, :]                                  # D × M
    launch_ord = np.array([pd.Timestamp(d).toordinal() for d in mdf["launch"]])
    day_ord = np.array([d.toordinal() for d in days])
    age = day_ord[:, None] - launch_ord[None, :]                         # D × M
    life = mdf["life"].values[None, :]
    lifecycle = np.where(age < 0, 0.0,
                         np.where(age < life * 0.5, 1.0,
                                  np.exp(-(age - life * 0.5) / (life * 0.35))))
    base_price = mdf["price"].values[None, :]
    elast = mdf["elast"].values[None, :]
    price_eff = (price_path / base_price) ** (-elast)
    growth = 1 + 0.08 * ((day_ord - day_ord[0]) / 365.0)
    lam_dm = (mdf["popularity"].values[None, :] * season_f * lifecycle * price_eff
              * _WEEKDAY[weekdays][:, None] * growth[:, None])
    # holiday peak in December, quiet early January
    lam_dm *= np.where(months == 12, 1.25, 1.0)[:, None]

    shop_ids = list(SHOPS)
    shop_w = np.array([_SHOP_WEIGHT[s] for s in shop_ids])
    open_mask = np.ones((n_days, len(shop_ids)))
    for j, sid in enumerate(shop_ids):
        if sid in _SHOP_OPEN:
            open_mask[days.date < _SHOP_OPEN[sid], j] = 0
    scale = _TARGET_UNITS_PER_DAY / max(lam_dm.sum(axis=1).mean() * shop_w.sum(), 1e-9)
    lam = lam_dm[:, None, :] * (shop_w[None, :, None] * open_mask[:, :, None]) * scale
    units = rng.poisson(lam)                                             # D × S × M

    d_idx, s_idx, m_idx = np.nonzero(units)
    q = units[d_idx, s_idx, m_idx]
    d_idx, s_idx, m_idx = np.repeat(d_idx, q), np.repeat(s_idx, q), np.repeat(m_idx, q)

    # each unit → a variant of the model (size weights)
    v_by_model = vdf.groupby("mid").apply(
        lambda g: (g["tovar_id"].values, (g["weight"] / g["weight"].sum()).values),
        include_groups=False).to_dict()
    tovar = np.empty(len(m_idx), dtype=np.int64)
    order = np.argsort(m_idx, kind="stable")
    sorted_m = m_idx[order]
    bounds = np.flatnonzero(np.diff(sorted_m)) + 1
    for chunk in np.split(order, bounds):
        if len(chunk) == 0:
            continue
        ids, w = v_by_model[int(m_idx[chunk[0]])]
        tovar[chunk] = rng.choice(ids, size=len(chunk), p=w)

    price = price_path[d_idx, m_idx]
    # discounts: loyalty card 3-10% on ~45% of lines, manual 15-30% on ~4%
    r = rng.random(len(price))
    disc_pct = np.where(r < 0.45, rng.uniform(0.03, 0.10, len(price)),
                        np.where(r < 0.49, rng.uniform(0.15, 0.30, len(price)), 0.0))
    disc_pct[m_idx == gift_mid] = 0.0
    discount = np.round(price * disc_pct, 2)
    cost = mdf["cost"].values[m_idx]

    vname = vdf.set_index("tovar_id")["name"]
    shop_arr = np.array(shop_ids)
    sales = pd.DataFrame({
        "sale_date": days.values[d_idx],
        "shop_id": shop_arr[s_idx],
        "tovar_id": tovar,
        "quantity": 1.0,
        "price": price,
        "revenue": np.round(price - discount, 2),
        "discount": discount,
        "cost_price": cost,
    })
    sales["product_name"] = vname.reindex(sales["tovar_id"]).values

    # returns: ~2.5% of physical-shop units, 1-14 days later, same shop
    phys = sales["shop_id"].isin(PHYSICAL_IDS).values & (sales["tovar_id"].values != vdf["tovar_id"].iloc[-1])
    ret_mask = phys & (rng.random(len(sales)) < 0.025)
    ret = sales[ret_mask].copy()
    ret["sale_date"] = ret["sale_date"] + pd.to_timedelta(rng.integers(1, 15, len(ret)), unit="D")
    ret = ret[ret["sale_date"] <= pd.Timestamp(end)]
    for c in ("quantity", "revenue", "discount"):
        ret[c] = -ret[c]

    # document ids: one summary "Sale" document per shop and day; returns separately
    sales = sales.sort_values(["sale_date", "shop_id"]).reset_index(drop=True)
    sales["doc_id"] = sales.groupby(["sale_date", "shop_id"]).ngroup() + 100_000
    ret = ret.sort_values(["sale_date", "shop_id"]).reset_index(drop=True)
    ret["doc_id"] = ret.groupby(["sale_date", "shop_id"]).ngroup() + 400_000

    # ── POS checks (physical shops only — the online channel has no cash desk) ──
    pos = sales[sales["shop_id"].isin(PHYSICAL_IDS)].copy()
    pos = pos.sample(frac=1.0, random_state=7).sort_values(["shop_id", "sale_date"], kind="stable")
    sizes = rng.choice([1, 2, 3, 4], size=len(pos), p=[0.58, 0.28, 0.10, 0.04])
    grp_key = (pos["shop_id"].astype(str) + "|" + pos["sale_date"].astype(str)).values
    zakaz = np.empty(len(pos), dtype=np.int64)
    next_id = 200_000
    i = 0
    starts = np.r_[0, np.flatnonzero(grp_key[1:] != grp_key[:-1]) + 1, len(pos)]
    k = 0
    for a, b in zip(starts[:-1], starts[1:]):
        i = a
        while i < b:
            n = int(sizes[k % len(sizes)]); k += 1
            zakaz[i:min(i + n, b)] = next_id
            next_id += 1
            i += n
    pos["zakaz_id"] = zakaz
    chk = pos.groupby("zakaz_id").agg(shop_id=("shop_id", "first"), sale_date=("sale_date", "first"),
                                      revenue=("revenue", "sum"), items=("tovar_id", "size")).reset_index()
    chk["hour"] = rng.choice(24, size=len(chk), p=_HOUR_PROFILE)

    # loyalty cards: a pool of customers per shop, Pareto-weighted repeat buying
    n_cards = 6000
    card_ids = np.arange(1, n_cards + 1)
    card_home = rng.choice(PHYSICAL_IDS, size=n_cards,
                           p=np.array([_SHOP_WEIGHT[s] for s in PHYSICAL_IDS]) /
                           sum(_SHOP_WEIGHT[s] for s in PHYSICAL_IDS))
    ages = np.clip(rng.normal(33, 9, n_cards), 18, 70).astype(int)
    dob = [date(int(end.year - a), 1, 1) for a in ages]
    phones = [f"000-{(i * 7919) % 1_000_000:06d}" for i in card_ids]
    cards = pd.DataFrame({"card_id": card_ids, "home": card_home, "dob": dob, "phone": phones})
    has_card = rng.random(len(chk)) < 0.55
    card_col = np.zeros(len(chk), dtype=np.int64)
    for sid in PHYSICAL_IDS:
        pool = cards.loc[cards["home"] == sid, "card_id"].values
        idx = np.flatnonzero(has_card & (chk["shop_id"].values == sid))
        if len(pool) and len(idx):
            w = rng.pareto(1.3, len(pool)) + 0.05
            card_col[idx] = rng.choice(pool, size=len(idx), p=w / w.sum())
    chk["card_id"] = card_col
    pos = pos.merge(chk[["zakaz_id", "hour"]], on="zakaz_id", how="left")

    # ── visitor counters ──
    hourly = chk.groupby(["shop_id", "sale_date", "hour"]).size()
    rows = []
    for gid, sid in COUNTER_GROUP_TO_SHOP.items():
        conv = _SHOP_CONVERSION[sid]
        h = hourly.xs(sid, level="shop_id") if sid in hourly.index.get_level_values(0) else pd.Series(dtype=float)
        mat = np.zeros((n_days, 24))
        if len(h):
            di = days.get_indexer(h.index.get_level_values(0))
            mat[di, h.index.get_level_values(1)] = h.values
        base = (_HOUR_PROFILE[None, :] * mat.sum(axis=1, keepdims=True) * 0.25)
        lam_v = mat / conv + base / conv
        visitors = rng.poisson(lam_v)
        visitors[:, 9] += rng.poisson(3, n_days)    # staff coming in before opening
        visitors[:, 21] += rng.poisson(2, n_days)   # cleaning after closing
        visitors = np.maximum(visitors, mat.astype(int))
        exits = np.maximum(0, visitors + rng.integers(-2, 3, visitors.shape))
        valid = np.ones(n_days, dtype=bool)
        if sid == 15:   # counter installed later
            valid &= days.date >= date(2025, 3, 1)
        if sid == 16:   # counter offline for two weeks (no data)
            valid &= ~((days.date >= date(2025, 5, 10)) & (days.date <= date(2025, 5, 24)))
        if sid == 13:   # dead counter for five days (zeros while checks exist)
            dead = (days.date >= date(2026, 3, 2)) & (days.date <= date(2026, 3, 6))
            visitors[dead, :] = 0
            exits[dead, :] = 0
        for di in np.flatnonzero(valid):
            dd = days[di].date()
            for zone_id, zone_name, arr in ((900 + gid, "1", visitors), (950 + gid, "101", exits)):
                for hr in range(24):
                    rows.append((gid, f"Counter {gid}", gid, str(gid), zone_id, zone_name, dd, hr,
                                 int(arr[di, hr])))
    traffic = pd.DataFrame(rows, columns=["group_id", "group_name", "store_id", "store_name",
                                          "zone_id", "zone_name", "date", "hour", "count"])

    # ── receipts and replenishment transfers ──
    rec_rows, mov_rows = [], []
    doc = 700_000
    for m in models:
        if m["mid"] == gift_mid:
            continue
        vids = vdf.loc[vdf["mid"] == m["mid"], ["tovar_id", "weight"]]
        for k_, when in enumerate([m["launch"]] + ([m["launch"] + timedelta(days=int(m["life"] * 0.35))]
                                                    if m["popularity"] > 1.2 and not m["evergreen"] else [])):
            if when < START - timedelta(days=200) or when > end:
                continue
            direct = rng.random() < 0.3
            dests = [int(rng.choice(PHYSICAL_IDS))] if direct else [1]
            for dest in dests:
                doc += 1
                for t, w in zip(vids["tovar_id"], vids["weight"]):
                    qty = int(max(1, rng.poisson(6 + 40 * w * m["popularity"])))
                    hist_cost = round(m["cost"] * rng.uniform(0.92, 1.0), 2)
                    rec_rows.append((doc, pd.Timestamp(when), dest, int(t), qty, m["price"],
                                     m["cost"], hist_cost))
                    if when >= START:
                        mov_rows.append((pd.Timestamp(when), dest if dest != 1 else 1, int(t), float(qty)))
    receipts = pd.DataFrame(rec_rows, columns=["doc_id", "receipt_date", "shop_id", "tovar_id",
                                               "qty_received", "retail_price_at_receipt",
                                               "cost_price_current", "cost_price_at_receipt"])

    # weekly replenishment: each Monday a shop gets what it sold of active models last week
    sl = sales[sales["shop_id"].isin(SHOPS)].copy()
    sl["week"] = (sl["sale_date"] - pd.to_timedelta(sl["sale_date"].dt.weekday, unit="D")) + pd.Timedelta(days=7)
    rep = sl.groupby(["week", "shop_id", "tovar_id"])["quantity"].sum().reset_index()
    rep = rep[rep["week"] <= pd.Timestamp(end)]
    rep = rep[rng.random(len(rep)) < 0.8]   # not everything gets replenished → stockouts
    transfers = rep.rename(columns={"week": "move_date", "shop_id": "agent_id", "quantity": "qty_signed"})

    # ── current stock snapshot ──
    vm = vdf.merge(mdf[["mid", "launch", "life", "evergreen", "popularity", "cost", "category"]], on="mid")
    age_now = (pd.Timestamp(end) - pd.to_datetime(vm["launch"])).dt.days
    active = (age_now < vm["life"] * 1.2) | vm["evergreen"]
    stock_rows = []
    for loc in [1, 2] + list(SHOPS):
        if loc == 1:
            lam_s = np.where(active, 3 + 10 * vm["weight"] * vm["popularity"], 0.3)
        elif loc == 2:
            lam_s = np.where(active, 0.6, 0.8)          # the outlet keeps old stock
        elif loc in ONLINE_SHOP_IDS:
            lam_s = np.where(active, 0.05, 0.0)
        else:
            lam_s = np.where(active, 0.6 + 3 * vm["weight"] * vm["popularity"] * _SHOP_WEIGHT[loc], 0.15)
            if loc in _SHOP_OPEN and end < _SHOP_OPEN[loc]:
                lam_s = lam_s * 0
        qty = rng.poisson(lam_s)
        qty[(vm["category"] == "Gift").values] = 0
        for t, qv in zip(vm["tovar_id"].values[qty > 0], qty[qty > 0]):
            stock_rows.append((loc, int(t), float(qv)))
    stock = pd.DataFrame(stock_rows, columns=["agent_id", "tovar_id", "stock"])

    # ── repricing documents (one per location and wave date) ──
    rp_rows = []
    doc = 800_000
    locs = [1] + PHYSICAL_IDS
    waves_df = pd.DataFrame(waves, columns=["date", "mid", "old", "new"])
    for (when, mid), g in waves_df.groupby(["date", "mid"]):
        vids = vdf.loc[vdf["mid"] == mid, "tovar_id"].values
        old, new = float(g["old"].iloc[0]), float(g["new"].iloc[0])
        for loc in locs:
            doc += 1
            for t in vids:
                rp_rows.append((doc, loc, int(t), float(rng.poisson(1.5)), old, new,
                                float(mdf.loc[mid, "cost"]), when))
    reprices = pd.DataFrame(rp_rows, columns=["doc_id", "agent_id", "tovar_id", "quantity",
                                              "old_price", "new_price", "cost_price", "reprice_date"])

    # ── write-offs (a few per month, at cost) ──
    wo_rows = []
    for mstart in pd.date_range(START, end, freq="MS"):
        for loc in rng.choice([1, 2] + PHYSICAL_IDS, size=3, replace=False):
            wo_rows.append((mstart + pd.Timedelta(days=int(rng.integers(0, 27))), int(loc),
                            float(round(rng.uniform(300, 4000), 2))))
    writeoffs = pd.DataFrame(wo_rows, columns=["date", "shop_id", "writeoff_cost"])

    # ── derived columns shared by many loaders ──
    current_price = pd.Series(price_path[-1, :], index=mdf["mid"])
    catalog = vdf[["tovar_id", "name", "mid"]].copy()
    catalog["retail_price"] = current_price.reindex(catalog["mid"]).values
    catalog["cost_price"] = mdf["cost"].reindex(catalog["mid"]).values
    catalog["product_code"] = catalog["name"].apply(db._extract_code)
    catalog["category"] = db.category_from_name(catalog["name"])

    all_sales = pd.concat([sales, ret], ignore_index=True)
    all_sales["is_provisional"] = all_sales["sale_date"] >= pd.Timestamp(end - timedelta(days=1))
    all_sales["gross_profit"] = (all_sales["revenue"] - all_sales["quantity"] * all_sales["cost_price"]).round(2)
    all_sales["shop_name"] = all_sales["shop_id"].map(SHOPS)
    all_sales = all_sales.merge(catalog[["tovar_id", "category", "product_code"]], on="tovar_id", how="left")
    all_sales["category_source"] = "regex"
    all_sales["size"] = all_sales["product_name"].str.extract(r"\((\w+)\)$")[0]
    all_sales = all_sales.sort_values(["sale_date", "doc_id"]).reset_index(drop=True)

    pos = pos.merge(catalog[["tovar_id", "category"]], on="tovar_id", how="left")
    pos["is_socks"] = pos["product_name"].str.split().str[0].str.lower().isin(db.SOCKS_FIRST_WORDS)

    movements = pd.concat([
        all_sales.assign(move_date=all_sales["sale_date"], agent_id=all_sales["shop_id"],
                         qty_signed=-all_sales["quantity"])[["move_date", "agent_id", "tovar_id", "qty_signed"]],
        pd.DataFrame(mov_rows, columns=["move_date", "agent_id", "tovar_id", "qty_signed"]),
        transfers[["move_date", "agent_id", "tovar_id", "qty_signed"]],
    ], ignore_index=True)

    return dict(days=days, models=mdf, variants=vdf, catalog=catalog, sales=all_sales,
                pos=pos, checks=chk, cards=cards, traffic=traffic, receipts=receipts,
                movements=movements, stock=stock, reprices=reprices, writeoffs=writeoffs)


# ── HELPERS ──────────────────────────────────────────────────────────────────

def _name_map() -> dict:
    import db
    return db.SHOP_NAMES


def _between(df: pd.DataFrame, col: str, date_from, date_to) -> pd.DataFrame:
    d = pd.to_datetime(df[col])
    return df[(d >= _ts(date_from)) & (d <= _ts(date_to))]


def _in_scope(df: pd.DataFrame, col: str = "shop_id") -> pd.DataFrame:
    import db
    return df[df[col].isin(db.SHOP_IDS + db.WAREHOUSE_IDS)]


def _with_names(df: pd.DataFrame, name_col: str = "product_name") -> pd.DataFrame:
    cat = _world()["catalog"].set_index("tovar_id")
    df = df.copy()
    df[name_col] = cat["name"].reindex(df["tovar_id"]).values
    df["product_code"] = cat["product_code"].reindex(df["tovar_id"]).values
    return df


# ── LOADERS (same names, columns and dtypes as in db.py) ─────────────────────

def load_sales(date_from: str, date_to: str) -> pd.DataFrame:
    import db
    df = _between(_world()["sales"], "sale_date", date_from, date_to)
    df = df[df["shop_id"].isin(db.SHOP_IDS)]
    cols = ["doc_id", "sale_date", "shop_id", "shop_name", "tovar_id", "product_name", "quantity",
            "price", "revenue", "discount", "cost_price", "gross_profit", "is_provisional",
            "category", "category_source", "product_code", "size"]
    return df[cols].reset_index(drop=True).copy()


def _load_recent_sales_from_checks(date_from: str, date_to: str) -> pd.DataFrame:
    return pd.DataFrame(columns=["zakaz_id", "sale_date", "shop_id", "shop_name", "tovar_id",
                                 "product_name", "quantity", "price", "revenue", "discount",
                                 "cost_price"])


def load_writeoffs(date_from: str, date_to: str) -> pd.DataFrame:
    df = _in_scope(_between(_world()["writeoffs"], "date", date_from, date_to))
    df = df.groupby("shop_id", as_index=False)["writeoff_cost"].sum()
    df["shop_name"] = df["shop_id"].map(_name_map())
    return df[["shop_id", "shop_name", "writeoff_cost"]]


def load_warehouse_direct_sales(date_from: str, date_to: str) -> float:
    return 0.0


def _stock() -> pd.DataFrame:
    return _in_scope(_world()["stock"], "agent_id")


def load_stock() -> pd.DataFrame:
    df = _stock().groupby("tovar_id", as_index=False)["stock"].sum()
    df = _with_names(df)
    return df[["tovar_id", "product_name", "stock", "product_code"]]


def load_stock_by_shop() -> pd.DataFrame:
    import db
    df = _stock()
    df = df[df["agent_id"].isin(db.SHOP_IDS)].copy()
    df = _with_names(df)
    df["shop_name"] = df["agent_id"].map(_name_map())
    df["cost_price"] = _world()["catalog"].set_index("tovar_id")["cost_price"].reindex(df["tovar_id"]).values
    return df[["agent_id", "shop_name", "tovar_id", "product_name", "cost_price", "stock", "product_code"]] \
        .reset_index(drop=True)


def load_stock_movements(date_from: str) -> pd.DataFrame:
    import db
    mv = _world()["movements"]
    mv = mv[(mv["move_date"] >= _ts(date_from)) & mv["agent_id"].isin(db.SHOP_IDS + [1])]
    return mv.sort_values("move_date").reset_index(drop=True).copy()


def load_warehouse_stock() -> pd.DataFrame:
    import db
    df = _stock()
    df = df[df["agent_id"].isin(db.WAREHOUSE_IDS)].copy()
    df = _with_names(df)
    df["location_name"] = df["agent_id"].map(_name_map())
    return df[["agent_id", "tovar_id", "product_name", "stock", "location_name", "product_code"]] \
        .reset_index(drop=True)


def load_total_inventory_capital() -> pd.DataFrame:
    import db
    df = _stock()
    df = df[~df["agent_id"].isin(db.ONLINE_SHOP_IDS)].copy()
    cost = _world()["catalog"].set_index("tovar_id")["cost_price"]
    df["capital"] = df["stock"] * cost.reindex(df["tovar_id"]).values
    out = df.groupby("agent_id").agg(items=("tovar_id", "nunique"), units=("stock", "sum"),
                                     capital=("capital", "sum")).reset_index()
    out["location_name"] = out["agent_id"].map(_name_map())
    out["units"] = out["units"].astype(object)
    return out[["agent_id", "location_name", "items", "units", "capital"]] \
        .sort_values("capital", ascending=False).reset_index(drop=True)


def _with_cost(df: pd.DataFrame) -> pd.DataFrame:
    df = _with_names(df)
    df["cost_price"] = _world()["catalog"].set_index("tovar_id")["cost_price"].reindex(df["tovar_id"]).values
    df["stock_qty"] = df["stock"]
    df["capital"] = (df["stock_qty"] * df["cost_price"]).round(2)
    return df


def load_warehouse_stock_with_cost() -> pd.DataFrame:
    import db
    df = _stock()
    df = _with_cost(df[df["agent_id"].isin(db.WAREHOUSE_IDS)].copy())
    df["location_name"] = df["agent_id"].map(_name_map())
    return df[["agent_id", "tovar_id", "product_name", "cost_price", "stock_qty", "location_name",
               "capital", "product_code"]].reset_index(drop=True)


def load_stock_with_cost() -> pd.DataFrame:
    df = _stock().groupby("tovar_id", as_index=False)["stock"].sum()
    df = _with_cost(df)
    return df[["tovar_id", "product_name", "cost_price", "stock_qty", "capital", "product_code"]]


def _checks_since(days: int) -> pd.DataFrame:
    import db
    chk = _world()["checks"]
    since = pd.Timestamp(_end() - timedelta(days=int(days)))
    return chk[(chk["sale_date"] >= since) & chk["shop_id"].isin(db.SHOP_IDS)]


def load_card_purchases(days: int = 365) -> pd.DataFrame:
    chk = _checks_since(days)
    chk = chk[chk["card_id"] > 0].merge(_world()["cards"][["card_id", "dob", "phone"]], on="card_id")
    out = pd.DataFrame({
        "shop_id": chk["shop_id"], "shop_name": chk["shop_id"].map(_name_map()),
        "card_id": chk["card_id"], "dob": chk["dob"], "phone": chk["phone"],
        "zakaz_id": chk["zakaz_id"], "date_z": chk["sale_date"], "spend": chk["revenue"].round(2),
    })
    return out.reset_index(drop=True)


def load_basket_categories(days: int = 180) -> pd.DataFrame:
    pos = _world()["pos"]
    since = pd.Timestamp(_end() - timedelta(days=int(days)))
    pos = pos[pos["sale_date"] >= since]
    return pos[["zakaz_id", "category"]].rename(columns={"zakaz_id": "oid"}).reset_index(drop=True)


def load_basket_stats(days: int = 90) -> pd.DataFrame:
    chk = _checks_since(days)
    return pd.DataFrame({
        "shop_id": chk["shop_id"], "shop_name": chk["shop_id"].map(_name_map()),
        "zakaz_id": chk["zakaz_id"], "date_z": chk["sale_date"], "items": chk["items"].astype(int),
    }).reset_index(drop=True)


def load_sales_daily_by_tovar(date_from: str) -> pd.DataFrame:
    s = _world()["sales"]
    s = s[s["sale_date"] >= _ts(date_from)]
    out = s.groupby(["sale_date", "tovar_id"], as_index=False).agg(qty=("quantity", "sum"),
                                                                    revenue=("revenue", "sum"))
    return out


def load_first_receipt_dates() -> pd.DataFrame:
    r = _world()["receipts"].groupby("tovar_id", as_index=False)["receipt_date"].min()
    r = _with_names(r.rename(columns={"receipt_date": "first_receipt"}))
    return r[["tovar_id", "product_name", "first_receipt", "product_code"]]


def load_reprices(date_from: str) -> pd.DataFrame:
    import db
    rp = _world()["reprices"]
    rp = rp[(pd.to_datetime(rp["reprice_date"]) >= _ts(date_from))
            & rp["agent_id"].isin(db.SHOP_IDS + db.WAREHOUSE_IDS)].copy()
    rp = _with_names(rp)
    rp["shop_id"] = rp["agent_id"]
    rp["shop_name"] = rp["agent_id"].map(_name_map())
    return rp[["doc_id", "agent_id", "tovar_id", "product_name", "quantity", "old_price", "new_price",
               "cost_price", "reprice_date", "shop_id", "shop_name", "product_code"]].reset_index(drop=True)


def load_document(doc_id: int) -> dict:
    rec = _world()["receipts"]
    rows = rec[rec["doc_id"] == doc_id]
    if rows.empty:
        return {"head": {}, "rows": pd.DataFrame()}
    rows = _with_names(rows)
    head = {"doc_id": doc_id, "number_d": doc_id % 1000, "date_d": rows["receipt_date"].iloc[0].date(),
            "oper_id": 1, "oper_name": "Receipt from supplier", "from_name": "Supplier",
            "to_name": _name_map().get(int(rows["shop_id"].iloc[0]), ""),
            "suma_cost": float((rows["qty_received"] * rows["cost_price_at_receipt"]).sum()),
            "user": "demo", "author": "demo", "database": "demo"}
    body = pd.DataFrame({"product_name": rows["product_name"], "quantity": rows["qty_received"],
                         "price": rows["retail_price_at_receipt"],
                         "suma": rows["qty_received"] * rows["retail_price_at_receipt"],
                         "cost_now": rows["cost_price_current"]})
    return {"head": head, "rows": body.reset_index(drop=True)}


def load_receipts(date_from: str, date_to: str) -> pd.DataFrame:
    import db
    r = _between(_world()["receipts"], "receipt_date", date_from, date_to)
    r = r[r["shop_id"].isin(db.SHOP_IDS + db.WAREHOUSE_IDS)].copy()
    r = _with_names(r)
    r["shop_name"] = r["shop_id"].map(_name_map())
    r["qty_received"] = r["qty_received"].astype(float)
    r["cost_amount"] = (r["qty_received"] * r["cost_price_at_receipt"]).round(2)
    r["receipt_amount"] = r["qty_received"] * r["retail_price_at_receipt"]
    return r[["doc_id", "receipt_date", "shop_id", "shop_name", "tovar_id", "product_name",
              "qty_received", "retail_price_at_receipt", "cost_price_current",
              "cost_price_at_receipt", "cost_amount", "receipt_amount", "product_code"]] \
        .sort_values(["receipt_date", "doc_id"], ascending=False).reset_index(drop=True)


def _pos_between(date_from, date_to) -> pd.DataFrame:
    import db
    pos = _between(_world()["pos"], "sale_date", date_from, date_to)
    return pos[pos["shop_id"].isin(db.SHOP_IDS)]


def load_checks_hourly(date_from: str, date_to: str) -> pd.DataFrame:
    pos = _pos_between(date_from, date_to)
    out = pos.groupby(["shop_id", "sale_date", "hour"]).agg(
        checks=("zakaz_id", "nunique"), items=("tovar_id", "size"),
        items_socks=("is_socks", "sum"), revenue=("revenue", "sum")).reset_index()
    out["shop_name"] = out["shop_id"].map(_name_map())
    out["date"] = out["sale_date"].dt.date
    out["items_socks"] = out["items_socks"].astype(float)
    return out[["shop_id", "shop_name", "date", "hour", "checks", "items", "items_socks", "revenue"]]


def load_checks_daily(date_from: str, date_to: str) -> pd.DataFrame:
    pos = _pos_between(date_from, date_to)
    out = pos.groupby(["shop_id", "sale_date"]).agg(
        checks=("zakaz_id", "nunique"), items=("tovar_id", "size"),
        items_socks=("is_socks", "sum"), revenue=("revenue", "sum")).reset_index()
    out["shop_name"] = out["shop_id"].map(_name_map())
    out["date"] = out["sale_date"].dt.date
    out["items_socks"] = out["items_socks"].astype(float)
    return out[["shop_id", "shop_name", "date", "checks", "items", "items_socks", "revenue"]]


def load_checks_cards(date_from: str, date_to: str) -> pd.DataFrame:
    import db
    chk = _between(_world()["checks"], "sale_date", date_from, date_to)
    chk = chk[chk["shop_id"].isin(db.SHOP_IDS)]
    return pd.DataFrame({"shop_id": chk["shop_id"], "shop_name": chk["shop_id"].map(_name_map()),
                         "date": chk["sale_date"].dt.date, "zakaz_id": chk["zakaz_id"],
                         "card_id": chk["card_id"]}).reset_index(drop=True)


def load_checks_by_category(date_from: str, date_to: str) -> pd.DataFrame:
    pos = _pos_between(date_from, date_to)
    out = pos.groupby(["shop_id", "sale_date", "category"]).agg(
        checks=("zakaz_id", "nunique"), items=("tovar_id", "size"),
        units=("quantity", "sum"), revenue=("revenue", "sum")).reset_index()
    out["shop_name"] = out["shop_id"].map(_name_map())
    out["date"] = out["sale_date"].dt.date
    return out[["shop_id", "shop_name", "date", "category", "checks", "items", "units", "revenue"]]


def load_daily_sales_by_tovar_shop(date_from: str, date_to: str) -> pd.DataFrame:
    s = load_sales(str(date_from)[:10], str(date_to)[:10])
    out = s.groupby(["sale_date", "shop_id", "tovar_id"], as_index=False)["quantity"].sum()
    return out.rename(columns={"sale_date": "date", "quantity": "qty"})


def load_tovar_catalog() -> pd.DataFrame:
    return _world()["catalog"][["tovar_id", "name"]].copy()


def load_product_catalog() -> pd.DataFrame:
    c = _world()["catalog"]
    return c.rename(columns={"name": "product_name"})[
        ["tovar_id", "product_name", "retail_price", "cost_price", "product_code"]].copy()


def load_product_sales_history(product_code: str) -> pd.DataFrame:
    import db
    s = _world()["sales"]
    s = s[(s["product_code"] == str(product_code)) & s["shop_id"].isin(db.SHOP_IDS)]
    return s[["sale_date", "shop_id", "product_name", "quantity", "revenue", "shop_name"]] \
        .sort_values("sale_date").reset_index(drop=True)


def branch_snapshot_fallback_date():
    return None


def counter_traffic(d_from: date, d_to: date) -> pd.DataFrame:
    """Raw hourly counter rows in the same tidy format as counters.load_traffic()."""
    t = _world()["traffic"]
    return t[(t["date"] >= d_from) & (t["date"] <= d_to)].reset_index(drop=True).copy()


# Functions that replace their namesakes in db.py when DEMO_MODE is on.
OVERRIDES = [
    "load_sales", "_load_recent_sales_from_checks", "load_writeoffs", "load_warehouse_direct_sales",
    "load_stock", "load_stock_by_shop", "load_stock_movements", "load_warehouse_stock",
    "load_total_inventory_capital", "load_warehouse_stock_with_cost", "load_stock_with_cost",
    "load_card_purchases", "load_basket_categories", "load_basket_stats",
    "load_sales_daily_by_tovar", "load_first_receipt_dates", "load_reprices", "load_document",
    "load_receipts", "load_checks_hourly", "load_checks_daily", "load_checks_cards",
    "load_checks_by_category", "load_daily_sales_by_tovar_shop", "load_tovar_catalog",
    "load_product_catalog", "load_product_sales_history", "branch_snapshot_fallback_date",
]
