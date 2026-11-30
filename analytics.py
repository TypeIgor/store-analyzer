# -*- coding: utf-8 -*-
import math
import re
import pandas as pd
import numpy as np
from collections import Counter
from itertools import combinations
from datetime import datetime, timedelta
from db import CATEGORY_ALIASES, SHOP_NAMES, SHOP_IDS, ONLINE_SHOP_NAMES, BRANCH_AGENT_IDS
# Repricing categorisation must match check categorisation character for character,
# otherwise "T-shirt markdown" would not find T-shirt sales.
from db import category_from_name as _db_category_from_name

SIZE_ORDER = ["XXS", "XS", "S", "M", "L", "XL", "XXL", "one size"]
NON_PRODUCT_NAME_WORDS = ["gift", "certificate"]

# Online channels that do not take part in the physical stock-availability
# analysis — their stock is accounted differently (many sales, almost no
# shelf stock). Configured via [locations] online_shop_ids in secrets.toml.
NON_PHYSICAL_SHOPS = list(ONLINE_SHOP_NAMES)


# Size suffix at the end of the name. In the database it is written in at least
# four ways, so a single rsplit(" - ") is not enough:
#   "Dress 1234 black - 44(M)"       — classic, via " - "
#   "T-shirt 1260 milk 34 (XS)"      — numeric size + letter size in brackets
#   "Trousers 4868 milk -38(M)"      — no space after the hyphen
#   "Top 110284 milk ( M/L)"         — brackets only, with a space inside
#   "Socks 10003 white r.36-40"      — a range via "r."
# Letter sizes are an explicit list so as not to cut off part of the name
# ("- MR"): "Tank top 1005 milk - L/XL" must become "Tank top 1005 milk".
_SIZE_TOKEN = r"(?:XXS|XS|S|M|L|XL|XXL|XXXL|[2-5]XL|ONE\s?SIZE)"
_SIZE_SUFFIX_RE = re.compile(
    r"(?:\s*[-–]\s*)?\s*(?:\d{2,3}\s*)?\(\s*[\w/]{1,8}\s*\)\s*$"      # …(M) / …34 (XS) / …( M/L)
    r"|\s*[-–]\s*\d{2,3}\s*$"                                          # … - 44
    r"|\s*[rR]\.\s*\d{2}(?:\s*-\s*\d{2})?\s*$"                           # … r.36-40
    rf"|\s*[-–]\s*{_SIZE_TOKEN}(?:\s*/\s*{_SIZE_TOKEN})*\s*$",            # … - L/XL
    re.IGNORECASE,
)


def _model_name(name: str) -> str:
    """Product name without the size suffix — for rows aggregated by model
    (product_code), so that the name does not hint at one specific size/variant."""
    s = str(name).strip()
    prev = None
    # Several passes: double tails occur ("… 34 (XS)" after " - ").
    while prev != s:
        prev = s
        s = _SIZE_SUFFIX_RE.sub("", s).strip()
    return s or str(name).strip()


def receipt_history(receipts_df: pd.DataFrame, product_code: str | None = None,
                    category: str | None = None) -> pd.DataFrame:
    """Receipt history of a product, aggregated by document (delivery note).

    Result: by arrival date with quantity, destination location (warehouse or
    shop — direct deliveries to shops are common) and HISTORICAL cost at the
    time of receipt (r.suma_obl, see the docstring of db.load_receipts).
    The helper column "_cost_sum_today" shows how far today's catalogue price
    has drifted from the one at the time.
    Filtered by code OR by category (category = first word of the name).
    """
    if receipts_df.empty:
        return pd.DataFrame()

    sub = receipts_df.copy()

    # Filter by code
    if product_code:
        sub = sub[sub["product_code"] == product_code]

    # Filter by category (as in load_sales: first word, lower case + aliases)
    if category:
        sub["category"] = (
            sub["product_name"].str.strip().str.lower()
            .str.extract(r"^([^\d\s]+)", expand=False)
            .str.strip()
        )
        sub["category"] = sub["category"].map(lambda c: CATEGORY_ALIASES.get(c, c))
        sub = sub[sub["category"] == category.lower()]

    if sub.empty:
        return pd.DataFrame()

    # Sums per row — so that average prices are quantity-weighted rather than a
    # simple mean over sizes (in a delivery note sizes are separate rows,
    # and a simple mean would give the same weight to 1 pc and 25 pcs).
    sub = sub.copy()
    # Cost is HISTORICAL (at the time of receipt). Using today's catalogue cost
    # would show not what was actually paid for old deliveries.
    if "cost_amount" in sub.columns:
        sub["_cost_amount"] = pd.to_numeric(sub["cost_amount"], errors="coerce").fillna(0)
    else:   # old cache without the new columns — don't crash the page
        sub["_cost_amount"] = sub["qty_received"] * sub["cost_price_current"]
    sub["_cost_today"] = sub["qty_received"] * sub["cost_price_current"]

    result = (
        sub.groupby(["receipt_date", "doc_id"])
        .agg(
            shop=("shop_name", "first"),
            qty=("qty_received", "sum"),
            cost_amount=("_cost_amount", "sum"),
            cost_today=("_cost_today", "sum"),
            amount=("receipt_amount", "sum"),
        )
        .reset_index()
        .sort_values("receipt_date", ascending=False)
    )
    # Unit prices come from sums, i.e. automatically quantity-weighted.
    result["cost_price"] = result["cost_amount"] / result["qty"].replace(0, np.nan)
    result["in_price"] = result["amount"] / result["qty"].replace(0, np.nan)
    # Markup built into this delivery note (relative to historical cost).
    result["markup"] = (result["amount"] / result["cost_amount"].replace(0, np.nan) - 1) * 100

    result = result[["receipt_date", "doc_id", "shop", "qty",
                     "in_price", "cost_price", "cost_amount", "amount", "markup",
                     "cost_today"]]
    result.columns = ["Date", "Document #", "Destination", "Units (pcs)",
                      "Purchase price/pc", "Cost/pc", "Total (cost)",
                      "Total (retail)", "Markup %", "_cost_sum_today"]
    return result


def extract_color(name: str) -> str:
    """Extracts the colour from a product name like 'Category 21466 milk - 46(L)'.

    A hyphen before a numeric size ("-38(M)") is cut regardless of spaces,
    while a hyphen not followed by a digit ("- M/L") only when there are spaces on both
    sides, otherwise compound colours like 'dark-blue' would break."""
    s = re.sub(r'^[^\d]*\d+', '', str(name))            # strip category + code
    s = re.sub(r'\s*[-–]\s*\d.*$', '', s)               # strip "- 46(L)" / "-38(M)"
    s = re.sub(r'\s+[-–]\s+.*$', '', s)                 # strip " - M/L"
    s = re.sub(r'\s*\(\s*[\w/]+\s*\)\s*$', '', s)       # strip "(S)" / "( M/L)" at the end
    s = re.sub(r'\s+\d{2,3}\s*$', '', s)                # leftover numeric size "36"
    s = re.sub(rf'\s+{_SIZE_TOKEN}(?:/{_SIZE_TOKEN})*$', '', s)            # leftover "M/L" without brackets
    s = re.sub(r'\s+one\s+size.*$', '', s, flags=re.IGNORECASE)
    s = re.sub(r'\s+[rR]\.\s*\d.*$', '', s)
    s = re.sub(r'^[\W\d_]+', '', s.strip())   # strip a leading non-letter prefix
    s = re.sub(r'\s{2,}', ' ', s)                       # collapse double spaces
    return s.strip() or "—"


def summary_metrics(df: pd.DataFrame) -> dict:
    if df.empty:
        return dict(revenue=0, sales_count=0, avg_item_price=0,
                    items_per_doc=0, avg_daily=0, gross_profit=0, margin=0)
    revenue = df["revenue"].sum()
    gross_profit = df["gross_profit"].sum()
    sales_count = float(df["quantity"].sum())
    n_docs = df["doc_id"].nunique()
    avg_item_price = revenue / sales_count if sales_count else 0
    items_per_doc = sales_count / n_docs if n_docs else 0
    n_days = df["sale_date"].nunique()
    avg_daily = revenue / n_days if n_days else 0
    margin = gross_profit / revenue * 100 if revenue else 0
    return dict(
        revenue=revenue,
        sales_count=sales_count,
        avg_item_price=avg_item_price,
        items_per_doc=items_per_doc,
        avg_daily=avg_daily,
        gross_profit=gross_profit,
        margin=margin,
    )


def revenue_by_day(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["sale_date", "revenue", "quantity"])
    return (
        df.groupby("sale_date")
        .agg(revenue=("revenue", "sum"), quantity=("quantity", "sum"))
        .reset_index()
    )


def revenue_by_shop(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    return (
        df.groupby(["shop_id", "shop_name"])
        .agg(
            revenue=("revenue", "sum"),
            quantity=("quantity", "sum"),
            gross_profit=("gross_profit", "sum"),
        )
        .reset_index()
        .assign(
            margin=lambda x: x["gross_profit"] / x["revenue"].replace(0, np.nan) * 100,
        )
        .sort_values("revenue", ascending=False)
    )


def revenue_by_category(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    total = df["revenue"].sum()
    grp = (
        df.groupby("category")
        .agg(revenue=("revenue", "sum"), quantity=("quantity", "sum"))
        .reset_index()
        .sort_values("revenue", ascending=False)
    )
    grp["share_pct"] = grp["revenue"] / total * 100
    return grp


def top_products(df: pd.DataFrame, n: int = 20, metric: str = "revenue",
                 group_by: str = "product_code") -> pd.DataFrame:
    """Top products aggregated PURELY by model (group_by) — no breakdown by
    size or colour. product_name is taken as a reference name (any one),
    NOT as part of the grouping key, otherwise each size would fragment the row."""
    if df.empty:
        return pd.DataFrame()
    grp = (
        df.groupby([group_by, "category"])
        .agg(
            revenue=("revenue", "sum"),
            quantity=("quantity", "sum"),
            gross_profit=("gross_profit", "sum"),
            shops=("shop_id", "nunique"),
            product_name=("product_name", lambda s: _model_name(s.iloc[0])),
        )
        .reset_index()
        .assign(margin=lambda x: x["gross_profit"] / x["revenue"].replace(0, np.nan) * 100)
    )
    grp["label"] = (
        grp["product_code"].where(grp["product_code"] != "", grp["product_name"])
        if group_by == "product_code"
        else grp["product_name"]
    )
    return grp.sort_values(metric, ascending=False).head(n)










def shop_matrix(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    n_days = df.groupby("shop_id")["sale_date"].nunique().rename("n_days")
    result = (
        df.groupby(["shop_id", "shop_name"])
        .agg(
            revenue=("revenue", "sum"),
            quantity=("quantity", "sum"),
            gross_profit=("gross_profit", "sum"),
        )
        .reset_index()
        .join(n_days, on="shop_id")
        .assign(
            margin=lambda x: x["gross_profit"] / x["revenue"].replace(0, np.nan) * 100,
            avg_item_price=lambda x: x["revenue"] / x["quantity"].replace(0, np.nan),
            avg_daily=lambda x: x["revenue"] / x["n_days"].replace(0, np.nan),
        )
    )
    return result


def size_distribution(df: pd.DataFrame, category: str | None = None) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    df2 = df.copy()
    if category:
        df2 = df2[df2["category"] == category]
    df2 = df2.dropna(subset=["size"]).copy()
    # normalisation: strip spaces, uppercase — so that "M" and "m" are not duplicated
    df2["size"] = df2["size"].str.strip().str.upper()
    df2["size"] = df2["size"].str.replace("M", "M").str.replace("X", "X").str.replace("Since", "S")
    result = (
        df2.groupby("size")
        .agg(quantity=("quantity", "sum"))
        .reset_index()
    )

    def size_sort_key(s):
        s_norm = s.upper()
        if s_norm in SIZE_ORDER:
            return (0, SIZE_ORDER.index(s_norm))
        try:
            return (1, int(s))
        except (ValueError, TypeError):
            return (2, s)

    result["_sort"] = result["size"].apply(size_sort_key)
    return result.sort_values("_sort").drop(columns="_sort")


def size_shop_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    df2 = df.dropna(subset=["size"]).copy()
    df2["size"] = df2["size"].str.strip().str.upper()
    return (
        df2.groupby(["shop_name", "size"])["quantity"]
        .sum()
        .reset_index()
        .pivot(index="shop_name", columns="size", values="quantity")
        .fillna(0)
    )


def abc_analysis(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    # 1. Group STRICTLY by product_code to guarantee 1 row = 1 code
    grp = (
        df.groupby(["product_code", "category"])
        .agg(
            revenue=("revenue", "sum"),
            quantity=("quantity", "sum"),
            gross_profit=("gross_profit", "sum"),
            product_name=("product_name", lambda s: _model_name(s.iloc[0])),  # model name without size
        )
        .reset_index()
        # 2. STABLE SORT: mergesort + a secondary key (product_code) for tie-breaks
        .sort_values(["revenue", "product_code"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )

    grp["rank"] = range(1, len(grp) + 1)
    total_rev = grp["revenue"].sum()
    grp["cum_revenue"] = grp["revenue"].cumsum()
    grp["cum_pct"] = grp["cum_revenue"] / total_rev * 100 if total_rev > 0 else 0
    grp["margin"] = grp["gross_profit"] / grp["revenue"].replace(0, np.nan) * 100

    def assign_abc(pct):
        if pct <= 80:
            return "A"
        elif pct <= 95:
            return "B"
        return "C"

    grp["abc"] = grp["cum_pct"].apply(assign_abc)
    # C3: if the first product alone gives > 80%, it would fall into B — fix that.
    if not grp.empty:
        grp.loc[grp.index[0], "abc"] = "A"
    return grp


def forecast_stock(stock_df: pd.DataFrame, sales_df: pd.DataFrame,
                   products_df: pd.DataFrame, threshold: int = 14,
                   basis_days: int | None = None) -> pd.DataFrame:
    if stock_df.empty or sales_df.empty:
        return pd.DataFrame()

    # Only real sales (no returns)
    pure_sales = sales_df[sales_df["quantity"] > 0].copy()
    if pure_sales.empty:
        return pd.DataFrame()

    date_min = pure_sales["sale_date"].min()
    date_max = pure_sales["sale_date"].max()
    full_range_days = max((date_max - date_min).days + 1, 1)

    # If basis_days is set, sales are filtered to that window.
    # n_days is fixed IN ADVANCE from the full range — if date_min were recalculated
    # from the filtered set (by the first actual sale in the window), n_days would
    # depend on when the first sale happened rather than on the window length,
    # and would overstate daily_sales.
    if basis_days is not None:
        n_days = min(basis_days, full_range_days)
        cutoff_date = date_max - pd.Timedelta(days=n_days - 1)
        pure_sales = pure_sales[pure_sales["sale_date"] >= cutoff_date]
        if pure_sales.empty:
            return pd.DataFrame()
    else:
        n_days = full_range_days

    # Counted per SKU (product_code), not per tovar_id (size+colour):
    # orders and transfers are made per model, not per individual size, and a
    # per-size breakdown multiplied the rows and hid the picture.
    # The per-size view remains where it is needed: the "Sizes" page
    # (size gaps) and the product card in "Search".
    stock_agg = (
        stock_df.groupby("product_code", as_index=False)
        .agg(stock=("stock", "sum"),
             product_name=("product_name", lambda s: _model_name(
                 s.mode().iloc[0] if len(s.mode()) else s.iloc[0])))
    )
    for _extra in ("category",):
        if _extra in stock_df.columns:
            stock_agg = stock_agg.merge(
                stock_df.groupby("product_code", as_index=False)[_extra].first(),
                on="product_code", how="left")

    daily = pure_sales.groupby("product_code")["quantity"].sum().reset_index()
    daily["daily_sales"] = daily["quantity"] / n_days

    merged = stock_agg.merge(daily, on="product_code", how="left")
    merged["daily_sales"] = merged["daily_sales"].fillna(0)

    def days_left(row):
        if row["daily_sales"] <= 0:
            return None
        return row["stock"] / row["daily_sales"]

    merged["days_left"] = merged.apply(days_left, axis=1)

    def status(row):
        if row["daily_sales"] <= 0:
            return "⚪ NOT SELLING"
        d = row["days_left"]
        if d < 7:
            return "🔴 ORDER NOW"
        elif d < threshold:
            return "🟡 ORDER SOON"
        return "🟢 ENOUGH"

    merged["status"] = merged.apply(status, axis=1)

    if not products_df.empty and "product_code" in products_df.columns and "abc" in products_df.columns:
        abc_map = products_df.drop_duplicates(subset=["product_code"])[["product_code", "abc"]]
        merged = merged.merge(abc_map, on="product_code", how="left")
        merged["abc"] = merged["abc"].fillna("—")

    return merged.sort_values("days_left", ascending=True, na_position="last")




def product_card_data(df: pd.DataFrame, code: str) -> dict:
    sub = df[df["product_code"] == code]
    if sub.empty:
        return {}

    by_name = (
        sub.groupby("product_name")
        .agg(revenue=("revenue", "sum"), quantity=("quantity", "sum"),
             profit=("gross_profit", "sum"), shops=("shop_name", "nunique"))
        .reset_index()
        .assign(margin=lambda x: x["profit"] / x["revenue"].replace(0, np.nan) * 100)
        .sort_values("revenue", ascending=False)
    )

    by_shop = (
        sub.groupby("shop_name")
        .agg(revenue=("revenue", "sum"), quantity=("quantity", "sum"),
             profit=("gross_profit", "sum"))
        .reset_index()
        .assign(margin=lambda x: x["profit"] / x["revenue"].replace(0, np.nan) * 100)
        .sort_values("revenue", ascending=False)
    )

    sub2 = sub.copy()
    sub2["period"] = sub2["sale_date"].dt.to_period("M").dt.to_timestamp()
    trend = (
        sub2.groupby("period")["revenue"].sum()
        .reset_index()
        .rename(columns={"revenue": "revenue"})
    )

    total_rev = float(sub["revenue"].sum())
    total_qty = float(sub["quantity"].sum())
    return {
        "total_revenue": total_rev,
        "total_qty": total_qty,
        "margin": sub["gross_profit"].sum() / total_rev * 100 if total_rev else 0,
        "avg_price": total_rev / total_qty if total_qty else 0,
        "n_shops": int(sub["shop_name"].nunique()),
        "category": sub["category"].iloc[0],
        "by_name": by_name,
        "by_shop": by_shop,
        "trend": trend,
    }


def category_card_data(df: pd.DataFrame, category: str) -> dict:
    sub = df[df["category"] == category]
    if sub.empty:
        return {}

    by_product = (
        sub.groupby("product_code")
        .agg(
            name=("product_name", lambda x: x.iloc[0]),
            revenue=("revenue", "sum"),
            quantity=("quantity", "sum"),
            profit=("gross_profit", "sum"),
            shops=("shop_name", "nunique"),
        )
        .reset_index()
        .assign(margin=lambda x: x["profit"] / x["revenue"].replace(0, np.nan) * 100)
        .sort_values("revenue", ascending=False)
    )

    by_shop = (
        sub.groupby("shop_name")
        .agg(revenue=("revenue", "sum"), quantity=("quantity", "sum"),
             profit=("gross_profit", "sum"))
        .reset_index()
        .assign(margin=lambda x: x["profit"] / x["revenue"].replace(0, np.nan) * 100)
        .sort_values("revenue", ascending=False)
    )

    sub2 = sub.copy()
    sub2["period"] = sub2["sale_date"].dt.to_period("M").dt.to_timestamp()
    trend = (
        sub2.groupby("period")["revenue"].sum()
        .reset_index()
        .rename(columns={"revenue": "revenue"})
    )

    abc_full = abc_analysis(df)
    abc_cat = abc_full[abc_full["category"] == category]
    abc_breakdown = (
        abc_cat.groupby("abc")
        .agg(items=("product_code", "nunique"), revenue=("revenue", "sum"))
        .reset_index()
    )
    if not abc_breakdown.empty:
        abc_breakdown["revenue_share_pct"] = (
            abc_breakdown["revenue"] / abc_breakdown["revenue"].sum() * 100
        )
    else:
        abc_breakdown["revenue_share_pct"] = 0

    color_breakdown = color_analysis(sub, use_base_color=True)

    total_rev = float(sub["revenue"].sum())
    total_qty = float(sub["quantity"].sum())
    return {
        "total_revenue": total_rev,
        "total_qty": total_qty,
        "margin": sub["gross_profit"].sum() / total_rev * 100 if total_rev else 0,
        "avg_price": total_rev / total_qty if total_qty else 0,
        "n_shops": int(sub["shop_name"].nunique()),
        "n_products": int(sub["product_code"].nunique()),
        "by_product": by_product,
        "by_shop": by_shop,
        "trend": trend,
        "abc_breakdown": abc_breakdown,
        "color_breakdown": color_breakdown,
    }


def shop_top_bottom(df: pd.DataFrame, shop: str, n: int,
                    metric: str, categories: list) -> tuple:
    sub = df.copy()
    if shop != "All":
        sub = sub[sub["shop_name"] == shop]
    if categories:
        sub = sub[sub["category"].isin(categories)]

    if sub.empty:
        empty = pd.DataFrame()
        return empty, empty

    grp = (
        sub.groupby(["product_code", "category"])
        .agg(
            # _model_name rather than rsplit(" - "): the size suffix in the database
            # comes in four forms, and the naive version left "… 36(S)", "… 40 (L)",
            # "… r.38-41" — a row aggregated by SKU looked like a size.
            name=("product_name", lambda x: _model_name(
                x.mode().iloc[0] if len(x.mode()) else x.iloc[0])),
            revenue=("revenue", "sum"),
            quantity=("quantity", "sum"),
            profit=("gross_profit", "sum"),
            shops=("shop_name", "nunique"),
        )
        .reset_index()
        .assign(margin=lambda x: x["profit"] / x["revenue"].replace(0, np.nan) * 100)
    )
    col_map = {"Revenue (UAH)": "revenue", "Quantity (pcs)": "quantity",
               "Profit (UAH)": "profit"}
    sort_col = col_map.get(metric, "revenue")
    top    = grp.sort_values(sort_col, ascending=False).head(n)
    bottom = grp[grp["revenue"] > 0].sort_values(sort_col, ascending=True).head(n)
    return top, bottom


def transfer_recommendations(df: pd.DataFrame, abc_df: pd.DataFrame,
                              min_ratio: float = 2.0,
                              only_group_a: bool = True) -> pd.DataFrame:
    sub = df[~df["shop_name"].isin(NON_PHYSICAL_SHOPS)].copy()

    if only_group_a and not abc_df.empty:
        a_codes = set(abc_df[abc_df["abc"] == "A"]["product_code"])
        sub = sub[sub["product_code"].isin(a_codes)]

    if sub.empty:
        return pd.DataFrame()

    # Calendar days (the whole period) — consistent with forecast_stock and catalog_table
    n_calendar_days = max((sub["sale_date"].max() - sub["sale_date"].min()).days + 1, 1)

    by_code_shop = (
        sub.groupby(["product_code", "shop_name"])
        .agg(
            total_pcs=("quantity", "sum"),
            revenue=("revenue", "sum"),
            days_of_sales=("sale_date", "nunique"),
        )
        .reset_index()
    )
    by_code_shop["pcs_per_day"] = (
        by_code_shop["total_pcs"] / n_calendar_days
    ).round(2)

    results = []
    for code, grp in by_code_shop.groupby("product_code"):
        if len(grp) < 2:
            continue
        grp = grp.sort_values("pcs_per_day", ascending=False).reset_index(drop=True)
        best  = grp.iloc[0]
        worst = grp.iloc[-1]
        if worst["pcs_per_day"] <= 0:
            continue
        ratio = best["pcs_per_day"] / worst["pcs_per_day"]
        if ratio < min_ratio:
            continue

        rows = sub[sub["product_code"] == code]
        # The row is aggregated by SKU, so the name must be the model name too:
        # an arbitrary product_name contains a size suffix and created the
        # false impression that this particular size had to be transferred.
        name = _model_name(rows["product_name"].mode().iloc[0]
                           if len(rows["product_name"].mode()) else rows["product_name"].iloc[0])
        cat  = rows["category"].iloc[0]
        # Lookup of the ABC group (safer and faster than filtering abc_df per row):
        abc_g = abc_df.loc[abc_df["product_code"].astype(str) == str(code), "abc"]
        abc_g = abc_g.iloc[0] if not abc_g.empty else "—"

        results.append({
            "ABC":              abc_g,
            "Name":            name,
            "Category":        cat,
            "From shop":       worst["shop_name"],
            "To shop":        best["shop_name"],
            "Pcs (from)":      int(worst["total_pcs"]),
            "Pcs (to)":        int(best["total_pcs"]),
            "Pcs/day (from)": worst["pcs_per_day"],
            "Pcs/day (to)":   best["pcs_per_day"],
            "Days (from)":    int(worst["days_of_sales"]),
            "Days (to)":      int(best["days_of_sales"]),
            "Difference (x)":      round(ratio, 1),
            "Revenue (from)": round(worst["revenue"], 0),
            "Revenue (to)":   round(best["revenue"], 0),
        })

    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).sort_values("Difference (x)", ascending=False).reset_index(drop=True)




def abc_by_category(df: pd.DataFrame, abc_df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or abc_df.empty:
        return pd.DataFrame()

    abc_map = abc_df.set_index("product_code")["abc"].to_dict()
    df2 = df.copy()
    df2["abc"] = df2["product_code"].map(abc_map).fillna("C")

    result = (
        df2.groupby(["category", "abc"])
        .agg(revenue=("revenue", "sum"))
        .reset_index()
    )
    pivot = result.pivot_table(
        index="category", columns="abc", values="revenue",
        aggfunc="sum", fill_value=0,
    ).reset_index()
    pivot.columns.name = None

    for col in ["A", "B", "C"]:
        if col not in pivot.columns:
            pivot[col] = 0

    pivot["Total"] = pivot["A"] + pivot["B"] + pivot["C"]
    pivot["Share %"] = pivot["Total"] / pivot["Total"].sum() * 100
    return pivot[["category", "A", "B", "C", "Total", "Share %"]].sort_values("Total", ascending=False)




def aggregate_stock_by_model(stock_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates warehouse stock PURELY by model (product_code).

    load_warehouse_stock_with_cost() works at tovar_id level, and one tovar_id =
    one specific size, so without this aggregation each size of a model
    becomes a separate row and fragments warehouse statistics (colour is
    ignored too — a model here is purely product_code).
    """
    if stock_df.empty:
        return pd.DataFrame()
    d = stock_df.copy()
    d["_weighted_cost"] = d["stock_qty"] * d["cost_price"]
    result = (
        d.groupby("product_code")
        .agg(
            stock_qty=("stock_qty", "sum"),
            capital=("capital", "sum"),
            _weighted_cost=("_weighted_cost", "sum"),
            product_name=("product_name", lambda s: _model_name(s.iloc[0])),
        )
        .reset_index()
    )
    result["cost_price"] = (
        result["_weighted_cost"] / result["stock_qty"].replace(0, np.nan)
    ).fillna(0)
    return result.drop(columns="_weighted_cost")


def liquidation_recommendations(stock_df: pd.DataFrame,
                                abc_df: pd.DataFrame) -> pd.DataFrame:
    if stock_df.empty or abc_df.empty:
        return pd.DataFrame()

    # Filter the warehouse before the merge — so as not to pull rows in via a shared empty product_code
    stock_clean = stock_df[
        ~stock_df["product_name"].str.lower().str.contains(
            "|".join(NON_PRODUCT_NAME_WORDS), na=False
        )
    ].copy()

    bc = abc_df[abc_df["abc"].isin(["B", "C"])].copy()
    if bc.empty or stock_clean.empty:
        return pd.DataFrame()

    # load_warehouse_stock_with_cost() works at tovar_id level, and one tovar_id =
    # one specific size. Aggregate PURELY by model (product_code),
    # ignoring both size and colour.
    stock_by_model = aggregate_stock_by_model(stock_clean)

    merged = stock_by_model.merge(
        bc[["product_code", "abc", "margin", "revenue", "category"]],
        on="product_code",
        how="inner",
    )
    if merged.empty:
        return pd.DataFrame()

    # Vectorised discount calculation instead of apply(axis=1)
    for grp, base, top in [("C", 15.0, 25.0), ("B", 5.0, 10.0)]:
        mask = merged["abc"] == grp
        mn = merged.loc[mask, "margin"].min()
        mx = merged.loc[mask, "margin"].max()
        if mx == mn:
            merged.loc[mask, "Rec. discount %"] = base
        else:
            norm = (merged.loc[mask, "margin"] - mn) / (mx - mn)
            merged.loc[mask, "Rec. discount %"] = (base + norm * (top - base)).round(0)

    return (
        merged.rename(columns={
            "product_name": "Name",
            "product_code": "Code",
            "category":     "Category",
            "abc":          "Group",
            "stock_qty":    "In warehouse (pcs)",
            "cost_price":   "Cost",
            "capital":      "Frozen (UAH)",
            "margin":       "Margin %",
        })[[
            "Name", "Code", "Category", "Group",
            "In warehouse (pcs)", "Cost",
            "Frozen (UAH)", "Margin %", "Rec. discount %",
        ]]
        .sort_values("Frozen (UAH)", ascending=False)
        .reset_index(drop=True)
    )


def warehouse_capital_by_abc(stock_df: pd.DataFrame,
                              abc_df: pd.DataFrame,
                              by_location: bool = False) -> pd.DataFrame:
    """Frozen capital by ABC group. With by_location=True adds a breakdown
    by location_name (one per warehouse) — requires a location_name column
    in stock_df (present in load_warehouse_stock_with_cost())."""
    if stock_df.empty:
        return pd.DataFrame()
    abc_map = abc_df.set_index("product_code")["abc"].to_dict()
    df = stock_df.copy()
    df["abc"] = df["product_code"].map(abc_map).fillna("Not sold")
    group_cols = ["location_name", "abc"] if by_location else ["abc"]
    result = (
        df.groupby(group_cols)
        .agg(
            items=("product_name", "nunique"),
            units=("stock_qty", "sum"),
            capital=("capital", "sum"),
        )
        .reset_index()
    )
    result["share_%"] = result["capital"] / result["capital"].sum() * 100
    return result.sort_values("capital", ascending=False)


def discount_split(df: pd.DataFrame) -> dict:
    """Splits discounts into 'card' (0-10% of the amount) and 'markdowns' (>10%, manual clearance).

    These are two different business events: a card discount is applied automatically by
    the loyalty programme, while a markdown is a manual decision to clear slow movers.
    """
    if df.empty:
        return {}
    disc = df[df["discount"] > 0].copy()
    if disc.empty:
        return {}
    # discount_pct = discount / PRICE BEFORE DISCOUNT (revenue here is already net, so
    # discount is added back to get the gross base for %).
    disc["discount_pct"] = disc["discount"] / (disc["revenue"] + disc["discount"]).replace(0, np.nan) * 100

    card     = disc[disc["discount_pct"] <= 10]
    markdown = disc[disc["discount_pct"] > 10]

    total_txn = len(disc)
    total_sum = disc["discount"].sum()

    return {
        "card_count":         len(card),
        "card_sum":           float(card["discount"].sum()),
        "card_pct_of_txn":    len(card) / total_txn * 100 if total_txn else 0,
        "card_pct_of_sum":    card["discount"].sum() / total_sum * 100 if total_sum else 0,
        "markdown_count":      len(markdown),
        "markdown_sum":        float(markdown["discount"].sum()),
        "markdown_pct_of_txn": len(markdown) / total_txn * 100 if total_txn else 0,
        "markdown_pct_of_sum": markdown["discount"].sum() / total_sum * 100 if total_sum else 0,
        "total_txn":          total_txn,
        "total_sum":          float(total_sum),
    }




# ─────────────────────────────────────────────────────────────────────────────
#  XYZ ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

# Coefficient-of-variation thresholds for classes X/Y/Z. Raised from the classic
# 25/50 to 50/80: the classic thresholds come from manufacturing/FMCG, where a
# product sells every day. In apparel, demand for a specific SKU is lumpy by
# nature (size run, weather, deliveries), and with 25/50 practically no product
# would ever land in class X — the metric would not distinguish anything.
XYZ_CV_X_MAX = 50.0
XYZ_CV_Y_MAX = 80.0

# Minimum number of weeks on sale before talking about demand stability at all.
# Without this threshold a short window gives nonsense: products with only 2-3
# active weeks get class X because "steadiness" measured on two points comes out
# low by chance, and the number of X products grows as the period shrinks.
XYZ_MIN_ACTIVE_WEEKS = 6


def xyz_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Classifies products by demand STABILITY (X — steady, Z — lumpy).

    Calculated per product_code (like ABC — otherwise they cannot be matched),
    by WEEK and only within the product's ACTIVE WINDOW (from the first to the
    last week with sales).

    Pitfalls this avoids:

    1. Active window. A product that arrived in June has zeros for February-May.
       Counting over the whole period would call "unstable" something that simply
       did not exist yet. A new SKU structurally could not get into X.
    2. Undefined CV. With zero sales, division by zero gives NaN, and
       `.fillna(0)` would turn it into "CV = 0%", i.e. a PERFECTLY stable
       product. Such items now get class "—" (not classified).
    3. A negative mean (more returns than sales) gives a negative CV, which
       would also land in X. Now cut off together with item 2.
    4. Too few observations. Class X requires at least XYZ_MIN_ACTIVE_WEEKS
       weeks on sale — otherwise over a short period products with two weeks of
       sales become "stable", and the number of X grows as the period shrinks.

    Returns: product_code, product_name, category, active_weeks,
             mean_weekly_sales, std_weekly_sales, mean_daily_sales, cv_pct, xyz
    """
    if df.empty:
        return pd.DataFrame()

    d = df.copy()
    d["_week"] = d["sale_date"].dt.to_period("W").dt.to_timestamp()

    pivot = d.pivot_table(index="product_code", columns="_week",
                          values="quantity", aggfunc="sum", fill_value=0)
    if pivot.empty:
        return pd.DataFrame()
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)

    names = (d.groupby("product_code")
               .agg(product_name=("product_name", lambda s: _model_name(
                        s.mode().iloc[0] if len(s.mode()) else s.iloc[0])),
                    category=("category", lambda s: s.mode().iloc[0] if len(s.mode()) else "—")))

    rows = []
    for code, series in pivot.iterrows():
        sold = series[series > 0]
        if len(sold) < 2:
            # One week of sales (or none) — nothing to say about stability.
            rows.append((code, len(sold), np.nan, np.nan, np.nan))
            continue
        window = series.loc[sold.index.min():sold.index.max()]
        mean_w = float(window.mean())
        std_w = float(window.std(ddof=0))
        cv = std_w / mean_w * 100 if mean_w > 0 else np.nan
        rows.append((code, int(len(window)), mean_w, std_w, cv))

    stats = pd.DataFrame(rows, columns=["product_code", "active_weeks",
                                        "mean_weekly_sales", "std_weekly_sales", "cv_pct"])
    stats = stats.merge(names, on="product_code", how="left")
    # For compatibility with abc_xyz_matrix() and the rest of the code that expects a daily rate.
    stats["mean_daily_sales"] = stats["mean_weekly_sales"] / 7
    stats["std_daily_sales"] = stats["std_weekly_sales"] / 7

    stats["xyz"] = pd.cut(
        stats["cv_pct"],
        bins=[-np.inf, XYZ_CV_X_MAX, XYZ_CV_Y_MAX, np.inf],
        labels=["X", "Y", "Z"],
    ).astype(str)
    # An undefined CV means "not classified", NOT "perfectly stable".
    stats.loc[stats["cv_pct"].isna(), "xyz"] = "—"
    # Too few weeks on sale — stability is not proven, even if CV is low.
    stats.loc[stats["active_weeks"] < XYZ_MIN_ACTIVE_WEEKS, "xyz"] = "—"

    return stats[["product_code", "product_name", "category", "active_weeks",
                  "mean_weekly_sales", "std_weekly_sales", "mean_daily_sales",
                  "std_daily_sales", "cv_pct", "xyz"]].sort_values(
        "cv_pct", na_position="last")




# ─────────────────────────────────────────────────────────────────────────────
#  PRODUCT RECENCY
# ─────────────────────────────────────────────────────────────────────────────

def product_recency(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    max_date = df["sale_date"].max()
    result = (
        df.groupby(["product_code", "category"])
        .agg(
            last_sale_date=("sale_date", "max"),
            first_sale_date=("sale_date", "min"),
            total_revenue=("revenue", "sum"),
            total_qty=("quantity", "sum"),
            product_name=("product_name", lambda s: _model_name(s.iloc[0])),
        )
        .reset_index()
    )
    result["days_since_last_sale"] = (max_date - result["last_sale_date"]).dt.days
    result["status"] = pd.cut(
        result["days_since_last_sale"],
        bins=[-1, 30, 90, np.inf],
        labels=["ACTIVE", "SLOW", "DEAD"],
    ).astype(str)
    return result.sort_values("days_since_last_sale", ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
#  COLOR ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def _extract_color(name: str) -> str:
    import re
    name_clean = re.sub(r'\s*-\s*[\w\s/]*\([\w]+\)\s*$', '', str(name))
    name_clean = re.sub(r'\s*-\s*(one size|[smlx]+/[smlx]+)\s*$', '',
                        name_clean, flags=re.IGNORECASE)
    parts = name_clean.strip().split()
    color_parts = []
    found_code = False
    for p in parts:
        if p.replace('-', '').isdigit() or (not found_code and p.isupper() and len(p) > 3):
            found_code = True
            continue
        if found_code:
            color_parts.append(p.lower())
    return " ".join(color_parts).strip()


def _base_color(color_str: str) -> str:
    parts = color_str.strip().split()
    return parts[0] if parts else "other"


def color_analysis(df: pd.DataFrame,
                   min_revenue: float = 0,
                   use_base_color: bool = True) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    df2 = df.copy()
    df2["full_color"] = df2["product_name"].apply(_extract_color)
    df2["base_color"] = df2["full_color"].apply(_base_color)

    color_col = "base_color" if use_base_color else "full_color"
    df2 = df2[df2[color_col] != ""]

    result = (
        df2.groupby(color_col)
        .agg(
            revenue=("revenue", "sum"),
            quantity=("quantity", "sum"),
            profit=("gross_profit", "sum"),
            items=("product_name", "nunique"),
        )
        .reset_index()
        .assign(
            margin=lambda x: x["profit"] / x["revenue"].replace(0, np.nan) * 100,
            share_pct=lambda x: x["revenue"] / x["revenue"].sum() * 100,
        )
        .rename(columns={color_col: "colour"})
        .sort_values("revenue", ascending=False)
    )
    if min_revenue > 0:
        result = result[result["revenue"] >= min_revenue]
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  SIZE x CATEGORY MATRIX
# ─────────────────────────────────────────────────────────────────────────────



# ─────────────────────────────────────────────────────────────────────────────
#  LOST REVENUE ESTIMATION
# ─────────────────────────────────────────────────────────────────────────────



# ─────────────────────────────────────────────────────────────────────────────
#  PARETO SHOPS
# ─────────────────────────────────────────────────────────────────────────────

def expected_size_run(receipts_df: pd.DataFrame, product_code: str) -> list[str]:
    """Expected size run of a product based on its LATEST receipt.

    The WHOLE latest receipt is taken (all rows with the maximum receipt date
    for the code), not one row — otherwise an "expected size run" from one
    random row of a delivery note consists of one size, and the other sizes of
    the same delivery are wrongly marked as extra/missing.
    Size normalisation as in size_distribution().
    Result: list of unique sizes in SIZE_ORDER.
    No sizes in the names → ["one size"].
    """
    if receipts_df.empty:
        return ["one size"]

    sub = receipts_df[receipts_df["product_code"] == product_code]
    if sub.empty:
        return ["one size"]

    # All rows of the latest receipt (same date = same delivery)
    latest_date = sub["receipt_date"].max()
    latest_rows = sub[sub["receipt_date"] == latest_date]

    sizes_unique: list[str] = []
    for name in latest_rows["product_name"]:
        size_match = re.search(r"\((\w+)\)$", str(name))
        if not size_match:
            continue
        size_norm = size_match.group(1).strip().upper()
        size_norm = size_norm.replace("M", "M").replace("X", "X").replace("Since", "S")
        # A size run like "M/L" in one row
        parts = size_norm.split("/") if "/" in size_norm else [size_norm]
        for s in parts:
            s = s.strip()
            if s and s not in sizes_unique:
                sizes_unique.append(s)

    if not sizes_unique:
        return ["one size"]

    def size_sort_key(s):
        if s in SIZE_ORDER:
            return (0, SIZE_ORDER.index(s))
        try:
            return (1, int(s))
        except (ValueError, TypeError):
            return (2, s)

    sizes_unique.sort(key=size_sort_key)
    return sizes_unique


def _size_gap_for_code(code: str, stock_df: pd.DataFrame, stock_sub: pd.DataFrame,
                       receipts_df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Expected/in-stock/missing sizes for ONE product code.

    Shared logic of size_gap_analysis() and missing_sizes_for_product() (single
    lookup on the "Search" tab) — so that the "one size without brackets" rule is
    not duplicated in two places and does not diverge with future edits.

    stock_df — full (to check "one size" by total stock),
    stock_sub — already filtered by size brackets (for regular sizes).
    """
    expected = expected_size_run(receipts_df, code)

    if expected == ["one size"]:
        # A product without a size run in its name (no "(XX)" at the end) —
        # stock_sub filtered such rows out, so availability is checked
        # against the FULL stock_df, otherwise a product without brackets in its name
        # would always look "missing", even with stock>0.
        total_stock = stock_df[stock_df["product_code"] == code]["stock"].sum()
        available = ["one size"] if total_stock > 0 else []
    else:
        available = stock_sub[stock_sub["product_code"] == code]["size_norm"].unique().tolist()

    missing = [s for s in expected if s not in available]
    return expected, available, missing


def missing_sizes_for_product(stock_df: pd.DataFrame, receipts_df: pd.DataFrame,
                              product_code: str) -> list[str]:
    """Missing sizes for ONE product — a light path without building the full
    report for the whole group A/B (used for the badge in the product card)."""
    if stock_df.empty or receipts_df.empty:
        return []

    stock_sub = stock_df[stock_df["product_code"] == product_code].copy()
    stock_sub["size_extracted"] = stock_sub["product_name"].str.extract(r"\((\w+)\)$")
    stock_sub = stock_sub.dropna(subset=["size_extracted"])
    if not stock_sub.empty:
        stock_sub["size_norm"] = (
            stock_sub["size_extracted"].str.strip().str.upper()
            .str.replace("M", "M").str.replace("X", "X").str.replace("Since", "S")
        )

    _, _, missing = _size_gap_for_code(product_code, stock_df, stock_sub, receipts_df)
    return missing


def size_gap_analysis(stock_df: pd.DataFrame, receipts_df: pd.DataFrame,
                      abc_df: pd.DataFrame) -> pd.DataFrame:
    """Determines sizes missing from stock, based on the latest receipt.

    Group by product_code of groups A/B, determine the expected size run from the latest receipt,
    compare with the sizes in stock_df. Result: which sizes are missing.

    Sorting: MIDDLE sizes (S/M/L) first, then edge ones (XXS/XXL).
    """
    if stock_df.empty or receipts_df.empty or abc_df.empty:
        return pd.DataFrame()

    ab_codes = set(abc_df[abc_df["abc"].isin(["A", "B"])]["product_code"])
    stock_sub = stock_df[stock_df["product_code"].isin(ab_codes)].copy()

    if stock_sub.empty:
        return pd.DataFrame()

    stock_sub["size_extracted"] = stock_sub["product_name"].str.extract(r"\((\w+)\)$")
    stock_sub = stock_sub.dropna(subset=["size_extracted"])
    if stock_sub.empty:
        return pd.DataFrame()

    stock_sub["size_norm"] = (
        stock_sub["size_extracted"].str.strip().str.upper()
        .str.replace("M", "M").str.replace("X", "X").str.replace("Since", "S")
    )

    results = []
    for code in ab_codes:
        expected, available, missing = _size_gap_for_code(
            code, stock_df, stock_sub, receipts_df
        )
        if not missing:
            continue  # All sizes in stock

        # Product name: first from sizes in stock; if the product is completely
        # sold out (stock=0 everywhere) — take the name from the latest receipt,
        # otherwise the most acute cases (0 in stock = all sizes missing)
        # would silently drop out of the report.
        rows = stock_sub[stock_sub["product_code"] == code]
        if not rows.empty:
            name = rows["product_name"].iloc[0]
        else:
            receipt_rows = receipts_df[receipts_df["product_code"] == code]
            if receipt_rows.empty:
                continue
            name = receipt_rows.loc[receipt_rows["receipt_date"].idxmax(), "product_name"]

        abc_g = abc_df.loc[abc_df["product_code"] == code, "abc"]
        abc_g = abc_g.iloc[0] if not abc_g.empty else "—"

        results.append({
            "product_code": code,
            "product_name": _model_name(name),
            "abc": abc_g,
            "expected_sizes": ", ".join(expected),
            "available_sizes": ", ".join(available) if available else "—",
            "missing_sizes": ", ".join(missing),
            "n_missing": len(missing),
        })

    if not results:
        return pd.DataFrame()

    df_result = pd.DataFrame(results)

    # Sorting: first by the number of missing sizes (more = worse),
    # then by whether MIDDLE sizes (S/M/L) are among the missing ones
    def priority(row):
        missing = row["missing_sizes"].split(", ")
        has_medium = any(s in ["S", "M", "L"] for s in missing)
        return (-row["n_missing"], not has_medium)

    df_result["_priority"] = df_result.apply(priority, axis=1)
    df_result = df_result.sort_values("_priority").drop(columns="_priority")

    return df_result


def shop_stock_gap_analysis(stock_by_shop_df: pd.DataFrame, movements_df: pd.DataFrame,
                            sales_df: pd.DataFrame, abc_df: pd.DataFrame,
                            date_from, date_to,
                            understock_days: int = 7, overstock_days: int = 45,
                            rate_window_days: int = 30,
                            min_days_for_own_rate: int = 3) -> pd.DataFrame:
    """Current stock imbalance between shops for groups A/B.

    Result: for every (shop, product_code) pair — the product model, not an
    individual size/colour (stock_by_shop_df gives tovar_id, here we aggregate by code):
      - current stock (an explicit 0 if the shop has no such product at all —
        via a Cartesian product of all (shop × code), not just existing rows)
      - pcs_per_day: if the product IS in this shop (stock>0) — the rate OF THIS
        shop from its own sales; if the product is MISSING (stock=0) — an own
        rate is impossible (nothing to sell), so the average CHAIN rate for this
        code is used as a proxy. Without this distinction a shop that sells half
        as fast as average would get overstated "🔴/🟡" statuses, and a faster
        one understated ones.
      - days_of_supply
      - status: 🔴 Shortage / 🟡 Low / 🟢 Normal / ⚪ Surplus / ⚪ Not selling

    Chain imbalance: one product_code is 🔴/🟡 in one shop and ⚪ Surplus in another at the same time.

    PCS/DAY IS CALCULATED ONLY OVER DAYS WHEN THE PRODUCT WAS ACTUALLY IN STOCK —
    the same "rate window" principle as in stockout_history(): daily stock is
    reconstructed from movements_df and up to rate_window_days MOST RECENT
    days with stock>0 are taken (may look earlier than date_from). Dividing total
    sales by all CALENDAR days of the period would systematically understate the
    rate (and overstate "days of supply") for products with supply interruptions.

    If for a (shop, code) pair the in-stock window is shorter than
    min_days_for_own_rate days (just delivered, no statistics yet) — the own rate
    is unreliable and the chain rate is used as a proxy (as in the stock=0 case).
    If the product has been in stock long enough and simply did NOT sell — the
    rate stays 0; that is honest information, not an artefact of a short window.

    The chain rate is calculated the same way, but at code level: days when the
    product was in stock in AT LEAST ONE physical shop of the chain (the same
    principle as avail_elsewhere_by_code in stockout_history), within the same window.

    Online channels (NON_PHYSICAL_SHOPS) are excluded — they are not physical
    points of sale with their own shelf stock, so they practically always show
    stock=0 and would otherwise wrongly dominate "🔴 Shortage" and "chain
    imbalance".
    """
    if stock_by_shop_df.empty or movements_df.empty or sales_df.empty or abc_df.empty:
        return pd.DataFrame()

    ab_codes = sorted(set(abc_df[abc_df["abc"].isin(["A", "B"])]["product_code"]))
    if not ab_codes:
        return pd.DataFrame()

    sales_sub = sales_df[sales_df["product_code"].isin(ab_codes)].copy()
    if sales_sub.empty:
        return pd.DataFrame()

    date_from = pd.Timestamp(date_from).normalize()
    date_to = pd.Timestamp(date_to).normalize()

    # --- Daily stock reconstruction — the same approach as stockout_history() ---
    tovar_to_code = pd.concat([
        stock_by_shop_df[["tovar_id", "product_code"]],
        sales_df[["tovar_id", "product_code"]],
    ]).drop_duplicates("tovar_id").set_index("tovar_id")["product_code"]
    agent_to_shop = pd.Series(SHOP_NAMES)

    moves = movements_df.copy()
    moves["product_code"] = moves["tovar_id"].map(tovar_to_code)
    moves["shop_name"] = moves["agent_id"].map(agent_to_shop)
    moves = moves.dropna(subset=["product_code", "shop_name"])
    moves = moves[moves["product_code"].isin(ab_codes)]
    if moves.empty:
        return pd.DataFrame()

    today = pd.Timestamp.now().normalize()
    load_start = date_from - pd.Timedelta(days=rate_window_days)
    date_range = pd.date_range(load_start, today, freq="D")

    moves = moves[(moves["move_date"] >= load_start) & (moves["move_date"] <= today)]
    if moves.empty:
        return pd.DataFrame()

    daily_moves = (
        moves.groupby(["shop_name", "product_code", "move_date"])["qty_signed"]
        .sum().reset_index()
    )
    pivot = daily_moves.pivot_table(
        index=["shop_name", "product_code"], columns="move_date",
        values="qty_signed", fill_value=0,
    )
    pivot = pivot.reindex(columns=date_range, fill_value=0).sort_index(axis=1)

    current_stock = (
        stock_by_shop_df[stock_by_shop_df["product_code"].isin(ab_codes)]
        .groupby(["shop_name", "product_code"])["stock"].sum()
    )
    reconstructed_pairs = pivot.index
    cur_stock_aligned = current_stock.reindex(reconstructed_pairs, fill_value=0)

    cumsum_inclusive = pivot.cumsum(axis=1)
    total_sum = cumsum_inclusive.iloc[:, -1]
    stock_series = cumsum_inclusive.sub(total_sum, axis=0).add(cur_stock_aligned, axis=0)

    # --- Rate window: up to rate_window_days most recent days with stock>0, as in stockout_history ---
    rate_cols = [c for c in date_range if c <= date_to]
    in_stock_bool = stock_series[rate_cols] > 0
    in_stock_rev = in_stock_bool.iloc[:, ::-1]
    cum_true = in_stock_rev.cumsum(axis=1)
    rate_mask_rev = in_stock_rev & (cum_true <= rate_window_days)
    rate_mask = rate_mask_rev.iloc[:, ::-1]
    days_in_stock = rate_mask.sum(axis=1)

    pure_sales = sales_sub[sales_sub["quantity"] > 0]
    sales_daily = (
        pure_sales.groupby(["shop_name", "product_code", "sale_date"])["quantity"]
        .sum().reset_index()
    )
    qty_pivot = (
        sales_daily.pivot_table(
            index=["shop_name", "product_code"], columns="sale_date",
            values="quantity", fill_value=0,
        )
        .reindex(index=reconstructed_pairs, fill_value=0)
        .reindex(columns=rate_cols, fill_value=0)
        .sort_index(axis=1)
    )
    qty_in_window = (qty_pivot * rate_mask).sum(axis=1)

    # The shop's own rate: qty / days_in_stock, only if the window is
    # long enough (otherwise NaN — falls back to the chain rate below).
    # If days_in_stock is sufficient and qty=0 — that is 0.0 (not NaN): honest
    # information "the product was there but did not sell", not a lack of statistics.
    shop_daily_rate = (qty_in_window / days_in_stock.replace(0, np.nan)).where(
        days_in_stock >= min_days_for_own_rate
    )

    # --- Chain rate: the same principle at code level across all physical shops ---
    in_stock_bool_phys = stock_series.loc[
        ~stock_series.index.get_level_values("shop_name").isin(NON_PHYSICAL_SHOPS),
        rate_cols,
    ] > 0
    code_avail_bool = in_stock_bool_phys.groupby(level="product_code").any()
    code_avail_rev = code_avail_bool.iloc[:, ::-1]
    code_cum_true = code_avail_rev.cumsum(axis=1)
    code_rate_mask_rev = code_avail_rev & (code_cum_true <= rate_window_days)
    code_rate_mask = code_rate_mask_rev.iloc[:, ::-1]
    network_days_available = code_rate_mask.sum(axis=1)

    qty_network_pivot = (
        pure_sales.groupby(["product_code", "sale_date"])["quantity"].sum()
        .reset_index()
        .pivot_table(index="product_code", columns="sale_date", values="quantity", fill_value=0)
        .reindex(index=code_rate_mask.index, fill_value=0)
        .reindex(columns=rate_cols, fill_value=0)
        .sort_index(axis=1)
    )
    qty_network_in_window = (qty_network_pivot * code_rate_mask).sum(axis=1)
    network_daily_rate = qty_network_in_window / network_days_available.replace(0, np.nan)

    # Aggregate stock by (shop, product_code) — the sum of ALL sizes/colours of the model
    stock_agg = (
        stock_by_shop_df[stock_by_shop_df["product_code"].isin(ab_codes)]
        .groupby(["shop_name", "product_code"])["stock"].sum()
        .reset_index()
    )

    # Online channels are excluded from the Cartesian product — same reason as above.
    all_shops = sorted(
        set(stock_by_shop_df["shop_name"].dropna().unique()) - set(NON_PHYSICAL_SHOPS)
    )
    if not all_shops:
        return pd.DataFrame()

    # Cartesian product of all (shop × group A/B code) — guarantees an explicit stock=0
    # for combinations missing from stock_agg (otherwise 🔴 Shortage would never appear,
    # because the data source is already filtered by stock>0 at SQL level).
    full_grid = pd.MultiIndex.from_product(
        [all_shops, ab_codes], names=["shop_name", "product_code"]
    ).to_frame(index=False)

    merged = full_grid.merge(stock_agg, on=["shop_name", "product_code"], how="left")
    merged["stock"] = merged["stock"].fillna(0)

    merged["shop_rate"] = merged.set_index(["shop_name", "product_code"]).index.map(shop_daily_rate)
    merged["network_rate"] = merged["product_code"].map(network_daily_rate).fillna(0)
    # Product in stock — the shop's own rate (the chain rate if the in-stock
    # window is too short for a reliable own estimate); product missing — the
    # chain rate as a proxy.
    merged["daily_rate"] = np.where(
        merged["stock"] > 0,
        merged["shop_rate"].fillna(merged["network_rate"]),
        merged["network_rate"],
    )
    merged = merged.drop(columns=["shop_rate", "network_rate"])

    merged["days_supply"] = np.where(
        merged["daily_rate"] > 0, merged["stock"] / merged["daily_rate"], np.nan
    )

    def status(row):
        if row["stock"] == 0:
            return "🔴 Shortage" if row["daily_rate"] > 0 else "⚪ Not selling"
        if row["daily_rate"] <= 0:
            return "⚪ Not selling"
        if row["days_supply"] < understock_days:
            return "🟡 Low"
        if row["days_supply"] > overstock_days:
            return "⚪ Surplus"
        return "🟢 Normal"

    merged["status"] = merged.apply(status, axis=1)
    merged["stock"] = merged["stock"].astype(int)
    merged["daily_rate"] = merged["daily_rate"].round(2)
    merged["days_supply"] = merged["days_supply"].round(0)

    # Chain imbalance marker: 🔴/🟡 in one shop and ⚪ Surplus in another
    merged["network_imbalance"] = False
    for code, grp in merged.groupby("product_code"):
        has_shortage = grp["status"].str.startswith(("🔴", "🟡")).any()
        has_surplus = grp["status"].eq("⚪ Surplus").any()
        if has_shortage and has_surplus:
            merged.loc[merged["product_code"] == code, "network_imbalance"] = True

    return merged.sort_values(["network_imbalance", "status"], ascending=[False, True])


def category_seasonality_index(sales_df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Seasonal sales index of a category by calendar month (1–12).

    index = (average daily quantity in the month) / (average daily quantity
    over all months of the category), cyclically over the year (not year-month).

    Data sufficiency guard: if fewer than 6 distinct calendar months are present
    for a category — the index is not calculated, 1.0 is returned for all
    12 months (neutral, no adjustment), and the category goes into the
    `insufficient_data` list (similar to diag in discount_elasticity_simulation).

    Returns (result_df[category, month, seasonality_index], insufficient_data).
    """
    if sales_df.empty:
        return pd.DataFrame(columns=["category", "month", "seasonality_index"]), []

    df = sales_df[sales_df["quantity"] > 0].copy()
    if df.empty:
        return pd.DataFrame(columns=["category", "month", "seasonality_index"]), []

    df["month"] = df["sale_date"].dt.month

    rows = []
    insufficient_data = []
    for cat, cat_data in df.groupby("category"):
        n_months = cat_data["month"].nunique()
        if n_months < 6:
            insufficient_data.append(cat)
            for m in range(1, 13):
                rows.append({"category": cat, "month": m, "seasonality_index": 1.0})
            continue

        # Average daily quantity in each calendar month (over all
        # years in the data, divided by the number of days of that month present
        # in the data — not by the calendar length of the month).
        by_month = (
            cat_data.groupby("month")
            .agg(qty=("quantity", "sum"), n_days=("sale_date", "nunique"))
        )
        by_month["avg_daily"] = by_month["qty"] / by_month["n_days"]
        overall_avg_daily = by_month["qty"].sum() / by_month["n_days"].sum()

        for m in range(1, 13):
            if m in by_month.index and overall_avg_daily > 0:
                idx = by_month.loc[m, "avg_daily"] / overall_avg_daily
            else:
                idx = 1.0
            rows.append({"category": cat, "month": m, "seasonality_index": idx})

    return pd.DataFrame(rows), insufficient_data


def stockout_history(stock_by_shop_df: pd.DataFrame, movements_df: pd.DataFrame,
                     sales_df: pd.DataFrame, abc_df: pd.DataFrame,
                     date_from, date_to,
                     min_days_in_stock: int = 14,
                     max_extrapolation_ratio: float = 3.0,
                     rate_window_days: int = 30,
                     receipts_df: pd.DataFrame = None,
                     seasonality_df: pd.DataFrame = None,
                     category_map: dict = None,
                     end_of_season_margin_factor: float = 0.6,
                     ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stockout history by shop — reconstruction of stock levels.

    Stock is reconstructed as stock(T) = stock(today) - Σ(movements after T).

    STOCKOUT ANALYSIS PERIOD = [date_from, date_to] — the same range the user
    selected in the sidebar. days_out_of_stock is counted ONLY within this range,
    and only for codes that sold at least once somewhere in the chain within the
    same range (otherwise the shortage is the end of the model's life, not a loss).

    PCS/DAY IS CALCULATED SEPARATELY from the stockout period — over a "rate
    window" of up to `rate_window_days` (default 30) MOST RECENT days when the
    product WAS in stock, searching no later than `date_to` but allowed to look
    EARLIER than `date_from` if within the period itself the product was in stock
    too briefly. Example: the selected period is 10 days, the product was in stock
    only 3 of them (then a shortage), but BEFORE the period it was on sale for
    30 days — those 30 days are loaded to calculate the rate, instead of
    discarding the product because of a tiny sample within the period.

    The rate window NEVER exceeds rate_window_days, even if the database has more
    history — demand trends change over time, so the "average sales rate" should
    not be averaged over old, no longer relevant data.

    IMPORTANT: sales_df here must cover ["date_from - rate_window_days",
    date_to] (wider than the usual sidebar-filtered df), otherwise "looking
    earlier" has nowhere to get data from. movements_df must cover the same
    extended range.

    min_days_in_stock — protection against a small denominator: if even with
    the extended window the product was in stock for fewer days than this,
    pcs/day is unreliable — the row is skipped (a small share of rows with a
    tiny denominator can otherwise dominate total "lost revenue").

    max_extrapolation_ratio — an independent second guard: how many times
    longer than the rate window (days_used_for_rate) the rate may be
    extrapolated onto stockout days. Effective stockout days for the loss
    calculation = min(days_out_of_stock, max_extrapolation_ratio × days_used_for_rate,
    rate_window_days) — days_out_of_stock itself is NOT changed in the result
    (it is a real fact); only how far ahead we trust the extrapolation is limited.
    The third term (rate_window_days) is a hard absolute cap on top of the factor:
    a forecast cannot be trusted over a longer horizon than the stretch of time
    the rate itself was measured on.

    KNOWN LIMITATION that remains despite all guards: the days when the product
    WAS in stock often coincide with the "hot" period right after delivery
    (highest sales rate), so the estimate tends to be somewhat overstated.
    Read the number as an upper bound / directional signal for comparing
    shops with each other, not as an exact amount.

    receipts_df — optional: if passed, it is used to distinguish a "true EOL"
    from a "possibly under-ordered hit" in the list of excluded items. Without
    it all such cases remain silently skipped.

    seasonality_df, category_map — optional: the result of
    category_seasonality_index() and a product_code -> category map. If passed,
    the pcs/day rate is adjusted by a seasonal factor and the margin is reduced
    in the last 2 months of the category's season (controlled by
    end_of_season_margin_factor).

    Returns (result_df, excluded_eol_df, excluded_insufficient_history_df).
    """
    empty = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    if stock_by_shop_df.empty or movements_df.empty or sales_df.empty or abc_df.empty:
        return empty

    ab_codes = set(abc_df[abc_df["abc"].isin(["A", "B"])]["product_code"])
    if not ab_codes:
        return empty

    date_from = pd.Timestamp(date_from).normalize()
    date_to = pd.Timestamp(date_to).normalize()

    # tovar_id -> product_code map: take BOTH sources, not just
    # stock_by_shop_df (it has `HAVING stock>0` in SQL — a product sold out to
    # zero across the WHOLE chain, the most acute stockout case, is not there
    # and would drop out of the calculation entirely). sales_df contains
    # tovar_ids of sold-out products too.
    tovar_to_code = pd.concat([
        stock_by_shop_df[["tovar_id", "product_code"]],
        sales_df[["tovar_id", "product_code"]],
    ]).drop_duplicates("tovar_id").set_index("tovar_id")["product_code"]

    # agent_id -> shop_name: a static map from db.py, not from stock_by_shop_df —
    # same reason (a map built from stock is incomplete for shops without stock>0).
    agent_to_shop = pd.Series(SHOP_NAMES)

    moves = movements_df.copy()
    moves["product_code"] = moves["tovar_id"].map(tovar_to_code)
    moves["shop_name"] = moves["agent_id"].map(agent_to_shop)
    moves = moves.dropna(subset=["product_code", "shop_name"])
    moves = moves[moves["product_code"].isin(ab_codes)]
    if moves.empty:
        return empty

    today = pd.Timestamp.now().normalize()
    # Reconstruct with a margin of rate_window_days BEFORE the period start —
    # so that for products with a short history WITHIN the period we can
    # "look" earlier and find days of real sales there.
    load_start = date_from - pd.Timedelta(days=rate_window_days)
    date_range = pd.date_range(load_start, today, freq="D")

    moves = moves[(moves["move_date"] >= load_start) & (moves["move_date"] <= today)]
    if moves.empty:
        return empty

    daily_moves = (
        moves.groupby(["shop_name", "product_code", "move_date"])["qty_signed"]
        .sum().reset_index()
    )

    # pivot: rows=(shop, code), columns=dates in ascending order, fillna 0
    pivot = daily_moves.pivot_table(
        index=["shop_name", "product_code"], columns="move_date",
        values="qty_signed", fill_value=0,
    )
    pivot = pivot.reindex(columns=date_range, fill_value=0).sort_index(axis=1)

    # Current stock (today), aggregated by (shop, code)
    current_stock = (
        stock_by_shop_df[stock_by_shop_df["product_code"].isin(ab_codes)]
        .groupby(["shop_name", "product_code"])["stock"].sum()
    )
    all_pairs = pivot.index
    cur_stock_aligned = current_stock.reindex(all_pairs, fill_value=0)

    # Reconstruction: stock(T) = current_stock - Σ(movements T+1..today)
    #                 = current_stock - total_sum + cumsum_inclusive(T)
    cumsum_inclusive = pivot.cumsum(axis=1)
    total_sum = cumsum_inclusive.iloc[:, -1]
    stock_series = cumsum_inclusive.sub(total_sum, axis=0).add(cur_stock_aligned, axis=0)

    # --- Stockouts are counted ONLY within the selected period [date_from, date_to] ---
    nestacha_cols = [c for c in date_range if date_from <= c <= date_to]
    if not nestacha_cols:
        return empty
    out_mask = stock_series[nestacha_cols] <= 0
    days_out = out_mask.sum(axis=1)

    # --- Section 1: "transfer vs purchase" breakdown ---
    # Days when the product was in stock in at least one OTHER physical shop
    # of the chain (online channels are not physical and are excluded).
    in_stock_bool_phys = (stock_series.loc[
        ~stock_series.index.get_level_values("shop_name").isin(NON_PHYSICAL_SHOPS),
        nestacha_cols,
    ] > 0)
    avail_elsewhere_by_code = in_stock_bool_phys.groupby(level="product_code").any()

    # Did the product sell at least once somewhere in the chain during the SELECTED PERIOD?
    sales_sub_period = sales_df[
        (sales_df["product_code"].isin(ab_codes)) &
        (sales_df["sale_date"] >= date_from) & (sales_df["sale_date"] <= date_to) &
        (sales_df["quantity"] > 0)
    ]
    codes_sold_anywhere = set(sales_sub_period["product_code"].unique())

    # --- Rate window: up to rate_window_days MOST RECENT days with stock>0,
    # searching in [load_start, date_to] — may look EARLIER than date_from ---
    rate_cols = [c for c in date_range if c <= date_to]
    in_stock_bool = stock_series[rate_cols] > 0

    # For each row take the last (most recent) up to rate_window_days
    # True values: reverse the columns, compute the cumulative count of
    # True from the end (= from the newest date), keep only the first rate_window_days.
    in_stock_rev = in_stock_bool.iloc[:, ::-1]
    cum_true = in_stock_rev.cumsum(axis=1)
    rate_mask_rev = in_stock_rev & (cum_true <= rate_window_days)
    rate_mask = rate_mask_rev.iloc[:, ::-1]

    days_used_for_rate = rate_mask.sum(axis=1)

    # Daily sales (quantity/revenue/profit) — for precise overlay
    # onto rate_mask (sum only over the "selected" days, not the whole window)
    pure_sales_all = sales_df[
        (sales_df["product_code"].isin(ab_codes)) & (sales_df["quantity"] > 0)
    ]
    sales_daily = (
        pure_sales_all.groupby(["shop_name", "product_code", "sale_date"])
        .agg(qty=("quantity", "sum"), revenue=("revenue", "sum"),
             gross_profit=("gross_profit", "sum"))
        .reset_index()
    )

    def _pivot_metric(col):
        p = sales_daily.pivot_table(
            index=["shop_name", "product_code"], columns="sale_date",
            values=col, fill_value=0,
        )
        return (
            p.reindex(index=all_pairs, fill_value=0)
            .reindex(columns=rate_cols, fill_value=0)
            .sort_index(axis=1)
        )

    qty_matrix = _pivot_metric("qty")
    qty_for_rate = (qty_matrix * rate_mask).sum(axis=1)
    revenue_for_rate = (_pivot_metric("revenue") * rate_mask).sum(axis=1)
    profit_for_rate = (_pivot_metric("gross_profit") * rate_mask).sum(axis=1)

    # Coefficient of variation of daily sales in the rate window (section 2) —
    # calculated once for the whole matrix, not in a loop.
    qty_window = qty_matrix.where(rate_mask)
    cv_std = qty_window.std(axis=1)
    cv_mean = qty_window.mean(axis=1)

    # --- Section 3: product_code -> category, for sections 4/5 ---
    # groupby(...).first() instead of drop_duplicates(): guarantees exactly one
    # record per product_code, even if the data has inconsistent categories
    # for one code — otherwise .get(code) would return a Series
    # instead of a scalar and fail later when hashing in seasonality_lookup.
    if category_map is None:
        category_map = sales_df.groupby("product_code")["category"].first()
    elif not isinstance(category_map, pd.Series):
        category_map = pd.Series(category_map)
    elif category_map.index.has_duplicates:
        category_map = category_map.groupby(level=0).first()

    seasonality_lookup = {}
    eos_months_by_cat = {}
    if seasonality_df is not None and not seasonality_df.empty:
        seasonality_lookup = seasonality_df.set_index(
            ["category", "month"]
        )["seasonality_index"].to_dict()
        for cat, cat_rows in seasonality_df.groupby("category"):
            # Categories without real seasonal variation (not enough data —
            # all 12 months = 1.0, or genuinely flat demand) must not get an
            # artificial "end of season" from arbitrary first two months
            # due to unstable ties in nsmallest().
            if cat_rows["seasonality_index"].nunique() <= 1:
                continue
            lowest_two = cat_rows.nsmallest(2, "seasonality_index")["month"].tolist()
            eos_months_by_cat[cat] = set(lowest_two)

    # --- Section 3.2: latest receipt per code, for "under-ordered hit" ---
    last_receipt_by_code = {}
    if receipts_df is not None and not receipts_df.empty:
        last_receipt_by_code = (
            receipts_df.groupby("product_code")["receipt_date"].max().to_dict()
        )

    results = []
    excluded_eol = []
    excluded_insufficient = []
    for pair in all_pairs:
        shop, code = pair

        d_out = int(days_out.loc[pair]) if pair in days_out.index else 0

        if code not in codes_sold_anywhere:
            # The product did not sell anywhere in the chain during the period — typically a true
            # EOL, silently skipped. Exception: if the pair had stockout days and
            # there was a recent receipt for the code — possibly an under-ordered hit.
            if d_out > 0 and code in last_receipt_by_code:
                last_receipt = last_receipt_by_code[code]
                if pd.notna(last_receipt) and (date_from - last_receipt).days <= 60:
                    excluded_eol.append({
                        "shop_name": shop, "product_code": code,
                        "days_out_of_stock": d_out,
                        "reason": "possibly an under-ordered hit",
                    })
            continue  # the product is dead across the chain — a stockout is not a loss

        if d_out == 0:
            continue

        d_rate = int(days_used_for_rate.loc[pair])
        if d_rate < min_days_in_stock:
            excluded_insufficient.append({
                "shop_name": shop, "product_code": code,
                "days_used_for_rate": d_rate,
                "days_out_of_stock": d_out,
                "reason": "too few days of history for a reliable rate",
            })
            continue  # denominator too small even with the extended window — the rate is unreliable

        qty = qty_for_rate.loc[pair]
        revenue = revenue_for_rate.loc[pair]
        gross_profit = profit_for_rate.loc[pair]

        daily_rate = qty / d_rate
        if daily_rate <= 0:
            continue

        avg_price = revenue / qty if qty > 0 else 0
        margin = gross_profit / revenue if revenue > 0 else np.nan

        # --- Section 4: seasonal rate adjustment ---
        seasonal_adjustment = 1.0
        category = category_map.get(code) if hasattr(category_map, "get") else None
        if seasonality_lookup and category is not None:
            rate_row = rate_mask.loc[pair]
            rate_dates = [c for c, v in zip(rate_cols, rate_row) if v]
            window_month = (
                int(round(np.mean([d.month for d in rate_dates])))
                if rate_dates else date_to.month
            )
            window_month = min(max(window_month, 1), 12)

            out_row = out_mask.loc[pair]
            out_dates = [c for c, v in zip(nestacha_cols, out_row) if v]
            out_month = (
                int(round(np.mean([d.month for d in out_dates])))
                if out_dates else date_to.month
            )
            out_month = min(max(out_month, 1), 12)

            idx_window = seasonality_lookup.get((category, window_month), 1.0)
            idx_out = seasonality_lookup.get((category, out_month), 1.0)
            seasonal_adjustment = idx_out / idx_window if idx_window else 1.0
            seasonal_adjustment = min(max(seasonal_adjustment, 0.5), 2.0)
        else:
            out_month = date_to.month

        daily_rate_adjusted = daily_rate * seasonal_adjustment

        # Limit how many days ahead we trust a rate measured over only
        # d_rate days — otherwise a short clearance "tail" is extrapolated
        # over the whole long stockout period (see docstring: max_extrapolation_ratio).
        # Plus an absolute cap rate_window_days: even if the factor and
        # d_rate give more (e.g. 10 × 30 = 300), extrapolation never goes
        # beyond the rate window itself.
        effective_d_out = min(d_out, max_extrapolation_ratio * d_rate, rate_window_days)

        lost_qty = np.floor(daily_rate_adjusted * effective_d_out)
        lost_revenue = lost_qty * avg_price

        # --- Section 5: end-of-season margin discount ---
        margin_adjusted = margin
        if (not np.isnan(margin) and category in eos_months_by_cat
                and out_month in eos_months_by_cat[category]):
            margin_adjusted = margin * end_of_season_margin_factor

        lost_profit = lost_revenue * margin_adjusted if not np.isnan(margin_adjusted) else np.nan

        # --- Section 1: proportional transfer/purchase split ---
        d_out_transferable = 0
        if code in avail_elsewhere_by_code.index:
            out_row = out_mask.loc[pair]
            avail_row = avail_elsewhere_by_code.loc[code]
            d_out_transferable = int((out_row & avail_row).sum())
        d_out_needs_supply = d_out - d_out_transferable

        share_transferable = d_out_transferable / d_out if d_out else 0
        lost_qty_transferable = int(np.floor(lost_qty * share_transferable))
        lost_qty_needs_supply = int(lost_qty - lost_qty_transferable)

        lost_revenue_transferable = lost_qty_transferable * avg_price
        lost_revenue_needs_supply = lost_revenue - lost_revenue_transferable

        if np.isnan(lost_profit):
            lost_profit_transferable = np.nan
            lost_profit_needs_supply = np.nan
        else:
            lost_profit_transferable = lost_revenue_transferable * margin_adjusted
            lost_profit_needs_supply = lost_profit - lost_profit_transferable

        # --- Section 2: confidence score ---
        confidence_score = 0
        if d_rate >= 20:
            confidence_score += 1
        std_v = cv_std.loc[pair] if pair in cv_std.index else np.nan
        mean_v = cv_mean.loc[pair] if pair in cv_mean.index else np.nan
        if mean_v and not np.isnan(mean_v) and mean_v != 0:
            cv = std_v / mean_v if not np.isnan(std_v) else np.nan
            if not np.isnan(cv) and cv < 1.0:
                confidence_score += 1
        if d_out <= effective_d_out:
            confidence_score += 1
        confidence_label = {
            0: "🔴 Low", 1: "🟠 Medium", 2: "🟡 Good", 3: "🟢 High",
        }[confidence_score]

        results.append({
            "shop_name": shop,
            "product_code": code,
            "days_out_of_stock": d_out,
            "days_used_for_rate": d_rate,
            "daily_rate": round(daily_rate_adjusted, 2),
            "daily_rate_raw": round(daily_rate, 2),
            "seasonal_adjustment": round(seasonal_adjustment, 3),
            "lost_qty": int(lost_qty),
            "lost_revenue": round(lost_revenue, 0),
            "lost_profit": round(lost_profit, 0) if not np.isnan(lost_profit) else np.nan,
            "days_out_transferable": d_out_transferable,
            "days_out_needs_supply": d_out_needs_supply,
            "lost_revenue_transferable": round(lost_revenue_transferable, 0),
            "lost_revenue_needs_supply": round(lost_revenue_needs_supply, 0),
            "lost_profit_transferable": (
                round(lost_profit_transferable, 0)
                if not (isinstance(lost_profit_transferable, float) and np.isnan(lost_profit_transferable))
                else np.nan
            ),
            "lost_profit_needs_supply": (
                round(lost_profit_needs_supply, 0)
                if not (isinstance(lost_profit_needs_supply, float) and np.isnan(lost_profit_needs_supply))
                else np.nan
            ),
            "confidence": confidence_label,
        })

    result_df = (
        pd.DataFrame(results).sort_values("lost_revenue", ascending=False)
        if results else pd.DataFrame()
    )
    excluded_eol_df = pd.DataFrame(excluded_eol)
    excluded_insufficient_df = pd.DataFrame(excluded_insufficient)
    return result_df, excluded_eol_df, excluded_insufficient_df




# ─────────────────────────────────────────────────────────────────────────────
#  INVENTORY TURNOVER
# ─────────────────────────────────────────────────────────────────────────────

def discount_elasticity_simulation(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Optimal discount simulation based on a log-log elasticity regression.

    At CATEGORY level (not enough data per product).
    Result: demand elasticity, recommended additional discount, forecast Δ revenue/profit.

    Data sufficiency criteria:
      - at least 30 days with sales in the category
      - at least 3 distinct discount levels
      - R² >= 0.15 (weak but meaningful correlation)

    Returns (result_df, diagnostics) — diagnostics show how many categories were
    filtered out at each criterion, so it is visible that the function works rather
    than "found nothing": e.g. "18 categories passed the days/discount threshold
    but their R² is below 0.15" is more informative than an empty result.
    """
    empty_diag = {"total_categories": 0, "failed_min_days": 0,
                  "failed_min_discounts": 0, "failed_r_squared": 0, "passed": 0}
    if df.empty:
        return pd.DataFrame(), empty_diag

    # Only real sales: returns (quantity<0) give log(quantity+1)<=0,
    # down to log(0)=-inf, which distorts the regression with an illusory high R².
    df = df[df["quantity"] > 0].copy()
    if df.empty:
        return pd.DataFrame(), empty_diag

    # Daily panel by (category, sale_date)
    daily = (
        df.groupby(["category", "sale_date"])
        .agg(
            quantity=("quantity", "sum"),
            revenue=("revenue", "sum"),
            discount_total=("discount", "sum"),
        )
        .reset_index()
    )
    # revenue here is already net — restore the denominator to the gross price (revenue+discount).
    daily["discount_pct"] = (
        daily["discount_total"] / (daily["revenue"] + daily["discount_total"]).replace(0, np.nan) * 100
    )
    daily["discount_pct"] = daily["discount_pct"].fillna(0).clip(0, 100)

    diag = dict(empty_diag)
    diag["total_categories"] = daily["category"].nunique()

    results = []
    for cat in daily["category"].unique():
        cat_data = daily[daily["category"] == cat].copy()

        # Criterion 1: at least 30 days
        n_days = cat_data["sale_date"].nunique()
        if n_days < 30:
            diag["failed_min_days"] += 1
            continue

        # Criterion 2: at least 3 distinct discount levels
        unique_discounts = cat_data["discount_pct"].nunique()
        if unique_discounts < 3:
            diag["failed_min_discounts"] += 1
            continue

        # Log-log regression: ln(qty+1) ~ ln(1 - discount_pct/100)
        cat_data["log_qty"] = np.log(cat_data["quantity"] + 1)
        cat_data["log_discount_factor"] = np.log(
            1 - cat_data["discount_pct"].clip(0, 99) / 100 + 0.01  # +0.01 to avoid ln(0)
        )

        # Regression
        try:
            coeffs = np.polyfit(cat_data["log_discount_factor"], cat_data["log_qty"], 1)
            elasticity = coeffs[0]  # slope

            # Prediction and R²
            y_pred = np.polyval(coeffs, cat_data["log_discount_factor"])
            ss_res = np.sum((cat_data["log_qty"] - y_pred) ** 2)
            ss_tot = np.sum((cat_data["log_qty"] - cat_data["log_qty"].mean()) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        except Exception:
            diag["failed_r_squared"] += 1
            continue

        # Criterion 3: R² >= 0.15
        if r_squared < 0.15:
            diag["failed_r_squared"] += 1
            continue

        diag["passed"] += 1

        # Current discount and margin
        current_discount = cat_data["discount_pct"].mean()
        current_qty = cat_data["quantity"].sum()
        current_revenue = cat_data["revenue"].sum()
        current_margin = (df[df["category"] == cat]["gross_profit"].sum() /
                         current_revenue if current_revenue > 0 else 0)
        avg_daily_qty = current_qty / n_days if n_days else 0

        # Simulate additional discounts
        simulations = []
        for additional_discount in [0, 5, 10, 15, 20]:
            new_discount_pct = current_discount + additional_discount
            new_discount_factor = 1 - new_discount_pct / 100
            # The regression model is trained on DAILY rows → the prediction here is for one day.
            # Multiply by n_days to compare with current_qty/current_revenue
            # (the total for the whole period), otherwise the scales don't match.
            predicted_daily_qty = np.exp(np.polyval(coeffs, np.log(new_discount_factor + 0.01))) - 1
            predicted_daily_qty = max(predicted_daily_qty, avg_daily_qty * 0.5)  # don't fall below 50%
            predicted_qty = predicted_daily_qty * n_days

            # Revenue forecast. current_revenue here is already net (after the current
            # discount) — first restore the PRICE BEFORE DISCOUNT (gross), then
            # apply the new (current + additional) discount factor.
            avg_price_net = current_revenue / current_qty if current_qty > 0 else 0
            avg_price_gross = (
                avg_price_net / (1 - current_discount / 100) if current_discount < 100 else 0
            )
            predicted_revenue = predicted_qty * avg_price_gross * (1 - new_discount_pct / 100)
            predicted_profit = predicted_revenue * current_margin

            simulations.append({
                "additional_discount": additional_discount,
                "predicted_revenue": predicted_revenue,
                "predicted_profit": predicted_profit,
                "delta_revenue_pct": (predicted_revenue - current_revenue) / current_revenue * 100 if current_revenue else 0,
                "delta_profit_pct": (predicted_profit - current_revenue * current_margin) / (current_revenue * current_margin) * 100 if current_revenue * current_margin else 0,
            })

        # Recommendation = profit maximum, not revenue!
        sim_df = pd.DataFrame(simulations)
        if sim_df["predicted_profit"].notna().any():
            best_idx = sim_df["predicted_profit"].idxmax()
            best_sim = sim_df.loc[best_idx]
        else:
            best_sim = sim_df.iloc[0]

        results.append({
            "category": cat,
            "n_days": n_days,
            "current_discount_pct": round(current_discount, 1),
            "elasticity": round(elasticity, 2),
            "r_squared": round(r_squared, 3),
            "quality": "✅ Good" if r_squared >= 0.3 else "⚠️ Weak",
            "recommended_additional_discount": int(best_sim["additional_discount"]),
            "predicted_delta_revenue_pct": round(best_sim["delta_revenue_pct"], 1),
            "predicted_delta_profit_pct": round(best_sim["delta_profit_pct"], 1),
        })

    if not results:
        return pd.DataFrame(), diag

    result_df = pd.DataFrame(results).sort_values("predicted_delta_profit_pct", ascending=False)
    return result_df, diag


def discount_simulation_grid(df: pd.DataFrame, category: str) -> pd.DataFrame:
    """Full discount simulation grid for ONE category (for the chart).

    Repeats the regression from discount_elasticity_simulation() for a specific
    category, but returns all grid points (2% step, 0-30%) instead of only the
    best one — needed for a chart with two lines (revenue/profit).
    Empty df if the category does not meet the data sufficiency criteria.
    """
    if df.empty:
        return pd.DataFrame()

    sub = df[(df["quantity"] > 0) & (df["category"] == category)].copy()
    if sub.empty:
        return pd.DataFrame()

    daily = (
        sub.groupby("sale_date")
        .agg(quantity=("quantity", "sum"), revenue=("revenue", "sum"),
             discount_total=("discount", "sum"))
        .reset_index()
    )
    # revenue here is already net — restore the denominator to the gross price (revenue+discount).
    daily["discount_pct"] = (
        daily["discount_total"] / (daily["revenue"] + daily["discount_total"]).replace(0, np.nan) * 100
    ).fillna(0).clip(0, 100)

    n_days = daily["sale_date"].nunique()
    if n_days < 30 or daily["discount_pct"].nunique() < 3:
        return pd.DataFrame()

    daily["log_qty"] = np.log(daily["quantity"] + 1)
    daily["log_discount_factor"] = np.log(1 - daily["discount_pct"].clip(0, 99) / 100 + 0.01)

    try:
        coeffs = np.polyfit(daily["log_discount_factor"], daily["log_qty"], 1)
    except Exception:
        return pd.DataFrame()

    current_discount = daily["discount_pct"].mean()
    current_qty = daily["quantity"].sum()
    current_revenue = daily["revenue"].sum()
    current_margin = (
        sub["gross_profit"].sum() / current_revenue if current_revenue > 0 else 0
    )
    avg_daily_qty = current_qty / n_days if n_days else 0
    # current_revenue here is already net (after the current discount) — restore the
    # PRICE BEFORE DISCOUNT (gross), as in discount_elasticity_simulation.
    avg_price_net = current_revenue / current_qty if current_qty > 0 else 0
    avg_price_gross = (
        avg_price_net / (1 - current_discount / 100) if current_discount < 100 else 0
    )

    rows = []
    for additional_discount in range(0, 32, 2):
        new_discount_pct = current_discount + additional_discount
        new_discount_factor = 1 - new_discount_pct / 100
        predicted_daily_qty = np.exp(np.polyval(coeffs, np.log(new_discount_factor + 0.01))) - 1
        predicted_daily_qty = max(predicted_daily_qty, avg_daily_qty * 0.5)
        predicted_qty = predicted_daily_qty * n_days

        predicted_revenue = predicted_qty * avg_price_gross * (1 - new_discount_pct / 100)
        predicted_profit = predicted_revenue * current_margin

        rows.append({
            "additional_discount": additional_discount,
            "predicted_revenue": predicted_revenue,
            "predicted_profit": predicted_profit,
        })

    return pd.DataFrame(rows)


def inventory_turnover(stock_df: pd.DataFrame,
                        sales_df: pd.DataFrame) -> pd.DataFrame:
    """Stock turnover by SKU (model) across the whole chain — warehouse + shops.

    Aggregated at SKU level (product_code): all colours and sizes of a model
    are summed into one row.

    turnover        = net sales for the period (sales minus returns) / current stock
    days_of_supply  = stock / average daily net sales (calendar days of the period)

    Net sales can be <= 0 (not sold, or more returns than sales in the selected
    period — e.g. a return of a product bought before the period started). For such
    rows turnover/days of supply make no sense (they come out negative and the
    status filter shows "nan") — they explicitly get NaN and the status "⚪ Not sold".
    """
    if stock_df.empty or sales_df.empty:
        return pd.DataFrame()

    # Calendar days of the period — consistent with forecast_stock / transfer_recommendations
    n_days = max((sales_df["sale_date"].max() - sales_df["sale_date"].min()).days + 1, 1)

    stock_agg = (
        stock_df.groupby("product_code")
        .agg(
            stock_qty=("stock_qty", "sum"),
            capital=("capital", "sum"),
            product_name=("product_name", lambda s: _model_name(
                s.mode().iloc[0] if len(s.mode()) > 0 else s.iloc[0]
            )),
        )
        .reset_index()
    )

    sold = (
        sales_df.groupby("product_code")
        .agg(sold_qty=("quantity", "sum"))
        .reset_index()
    )

    result = stock_agg.merge(sold, on="product_code", how="left")
    result["sold_qty"] = result["sold_qty"].fillna(0)
    result["avg_daily_sales"] = np.where(
        result["sold_qty"] > 0, result["sold_qty"] / n_days, 0
    )

    has_sales = result["sold_qty"] > 0
    result["turnover"] = np.where(
        has_sales & (result["stock_qty"] > 0),
        result["sold_qty"] / result["stock_qty"].replace(0, np.nan),
        np.nan,
    )
    result["turnover"] = result["turnover"].round(2)
    result["days_of_supply"] = np.where(
        has_sales,
        result["stock_qty"] / np.where(has_sales, result["sold_qty"] / n_days, np.nan),
        np.nan,
    )
    result["days_of_supply"] = result["days_of_supply"].round(0)

    result["stock_status"] = pd.cut(
        result["days_of_supply"],
        bins=[-1, 7, 30, 90, np.inf],
        labels=["🔴 Critically low", "🟡 Low", "🟢 Normal", "⚪ Surplus"],
    ).astype(str)
    result.loc[~has_sales, "stock_status"] = "⚪ Not sold"

    return (
        result[["product_code", "product_name", "stock_qty", "sold_qty",
                "avg_daily_sales", "turnover", "days_of_supply",
                "capital", "stock_status"]]
        .sort_values("days_of_supply", ascending=True, na_position="last")
    )


# ─────────────────────────────────────────────────────────────────────────────
#  GMROI
# ─────────────────────────────────────────────────────────────────────────────

def gmroi_analysis(stock_df: pd.DataFrame,
                    sales_df: pd.DataFrame) -> pd.DataFrame:
    """GMROI by SKU (model) across the whole chain — aggregated by product_code,
    without a breakdown by colour/size."""
    if stock_df.empty or sales_df.empty:
        return pd.DataFrame()

    stock_agg = (
        stock_df.groupby("product_code")
        .agg(
            capital=("capital", "sum"),
            product_name=("product_name", lambda s: _model_name(
                s.mode().iloc[0] if len(s.mode()) > 0 else s.iloc[0]
            )),
        )
        .reset_index()
    )
    # Category — directly from the model name (not from sales_df), so it is not lost for
    # SKUs without a single sale in the period.
    stock_agg["category"] = (
        stock_agg["product_name"].str.strip().str.lower().str.split().str[0]
        .map(lambda c: CATEGORY_ALIASES.get(c, c))
    )

    sold = (
        sales_df.groupby("product_code")
        .agg(
            gross_profit=("gross_profit", "sum"),
            revenue=("revenue", "sum"),
        )
        .reset_index()
    )
    result = stock_agg.merge(sold, on="product_code", how="left")
    result["gross_profit"] = result["gross_profit"].fillna(0)
    result["revenue"]      = result["revenue"].fillna(0)

    result["gmroi"] = (
        result["gross_profit"] / result["capital"].replace(0, np.nan)
    ).round(2)

    result["gmroi_status"] = pd.cut(
        result["gmroi"].fillna(0),
        bins=[-np.inf, 0, 0.5, 1.0, 2.0, np.inf],
        labels=["🔴 Loss", "🟠 Weak", "🟡 Normal", "🟢 Good", "⭐ Excellent"],
    ).astype(str)
    # A product without a single sale in the period is not a "Loss" (that would mislead),
    # but a separate status: capital is frozen, but there are no losses from sales either.
    result.loc[result["revenue"] == 0, "gmroi_status"] = "⚪ Not sold"
    result.loc[result["revenue"] == 0, "gmroi"] = np.nan

    return (
        result[["product_code", "product_name", "category",
                "gross_profit", "capital", "gmroi", "gmroi_status"]]
        .sort_values("gmroi", ascending=False, na_position="last")
    )


# ─────────────────────────────────────────────────────────────────────────────
#  EXECUTIVE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

def executive_summary(df: pd.DataFrame, abc_df: pd.DataFrame,
                       xyz_df: pd.DataFrame, stock_df: pd.DataFrame,
                       total_inventory_df: pd.DataFrame = None) -> dict:
    if df.empty:
        return {}

    total_rev  = float(df["revenue"].sum())
    total_prof = float(df["gross_profit"].sum())
    margin     = total_prof / total_rev * 100 if total_rev else 0

    top_cat  = df.groupby("category")["revenue"].sum().idxmax() if total_rev else "—"
    top_shop = df.groupby("shop_name")["revenue"].sum().idxmax() if total_rev else "—"
    top_prod = df.groupby("product_name")["revenue"].sum().idxmax() if total_rev else "—"

    a_products  = int(abc_df[abc_df["abc"] == "A"]["product_code"].nunique()) if not abc_df.empty else 0
    ax_products = 0
    if not abc_df.empty and not xyz_df.empty:
        ax = abc_df[abc_df["abc"] == "A"].merge(
            xyz_df[xyz_df["xyz"] == "X"][["product_code"]], on="product_code",
        )
        ax_products = int(ax["product_code"].nunique())

    # Dead products — relative to today, regardless of the date filter
    from datetime import date as _date
    today = pd.Timestamp(_date.today())
    recency = product_recency(df)
    dead_products = int(
        (recency["last_sale_date"] < today - pd.Timedelta(days=90)).sum()
    ) if not recency.empty else 0

    # Capital across all locations if available, otherwise warehouse only
    if total_inventory_df is not None and not total_inventory_df.empty:
        inventory_capital = float(total_inventory_df["capital"].sum())
    elif not stock_df.empty:
        inventory_capital = float(stock_df["capital"].sum())
    else:
        inventory_capital = 0.0

    # revenue here is already net — restore the denominator to the gross price (total_rev+discounts).
    total_disc = float(df[df["discount"] > 0]["discount"].sum())
    avg_disc = total_disc / (total_rev + total_disc) * 100 if (total_rev + total_disc) > 0 else 0

    # GMROI = profit / total capital, annualised
    n_days = int(df["sale_date"].nunique())
    gmroi_avg = 0.0
    if inventory_capital > 0 and n_days > 0:
        period_gmroi = total_prof / inventory_capital
        gmroi_avg = period_gmroi * (365 / n_days)

    return {
        "total_revenue":     total_rev,
        "total_profit":      total_prof,
        "margin":            margin,
        "top_category":      top_cat,
        "top_shop":          top_shop,
        "top_product":       top_prod,
        "A_products":        a_products,
        "AX_products":       ax_products,
        "dead_products":     dead_products,
        "inventory_capital": inventory_capital,
        "avg_discount_pct":  avg_disc,
        "gmroi_avg":         gmroi_avg,
        "n_days":            n_days,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  RETURNS ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def returns_analysis(df: pd.DataFrame) -> dict:
    """Returns analysis from the combined df (sales + negative return rows)."""
    if df.empty:
        return {}

    sales   = df[df["quantity"] > 0].copy()
    ret     = df[df["quantity"] < 0].copy()
    # make return values positive for display
    ret["quantity"]     = ret["quantity"].abs()
    ret["revenue"]      = ret["revenue"].abs()
    ret["gross_profit"] = ret["gross_profit"].abs()

    if ret.empty:
        return {"empty": True}

    gross_revenue  = float(sales["revenue"].sum())
    return_revenue = float(ret["revenue"].sum())
    return_rate    = return_revenue / gross_revenue * 100 if gross_revenue else 0
    return_qty     = float(ret["quantity"].sum())
    gross_qty      = float(sales["quantity"].sum())
    return_qty_pct = return_qty / gross_qty * 100 if gross_qty else 0

    # By shop
    by_shop = (
        ret.groupby("shop_name")
        .agg(
            returns_pcs=("quantity", "sum"),
            returns_uah=("revenue", "sum"),
            items=("product_code", "nunique"),
        )
        .reset_index()
        .join(
            sales.groupby("shop_name").agg(sales_uah=("revenue", "sum")),
            on="shop_name",
        )
        .assign(
            pct_uah=lambda x: x["returns_uah"] / x["sales_uah"].replace(0, np.nan) * 100
        )
        .sort_values("returns_uah", ascending=False)
        .reset_index(drop=True)
    )

    # By product
    by_product = (
        ret.groupby(["product_code", "category"])
        .agg(
            returns_pcs=("quantity", "sum"),
            returns_uah=("revenue", "sum"),
            product_name=("product_name", lambda s: _model_name(s.iloc[0])),
        )
        .reset_index()
        .join(
            sales.groupby("product_code").agg(sales_pcs=("quantity", "sum")),
            on="product_code",
        )
        .assign(
            pct_pcs=lambda x: x["returns_pcs"] / x["sales_pcs"].replace(0, np.nan) * 100
        )
        .sort_values("returns_uah", ascending=False)
        .reset_index(drop=True)
    )

    # By category
    by_category = (
        ret.groupby("category")
        .agg(returns_pcs=("quantity", "sum"), returns_uah=("revenue", "sum"))
        .reset_index()
        .join(
            sales.groupby("category").agg(sales_uah=("revenue", "sum")),
            on="category",
        )
        .assign(
            pct_uah=lambda x: x["returns_uah"] / x["sales_uah"].replace(0, np.nan) * 100
        )
        .sort_values("returns_uah", ascending=False)
        .reset_index(drop=True)
    )

    # Daily trend
    by_day = (
        ret.groupby("sale_date")
        .agg(returns_uah=("revenue", "sum"), returns_pcs=("quantity", "sum"))
        .reset_index()
    )

    return {
        "empty":          False,
        "return_revenue": return_revenue,
        "return_rate":    return_rate,
        "return_qty":     return_qty,
        "return_qty_pct": return_qty_pct,
        "gross_revenue":  gross_revenue,
        "by_shop":        by_shop,
        "by_product":     by_product,
        "by_category":    by_category,
        "by_day":         by_day,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  CUSTOMER PORTRAIT (target audience)
# ─────────────────────────────────────────────────────────────────────────────

AGE_BUCKET_LABELS = ["18-24", "25-34", "35-44", "45-54", "55+"]
AGE_BUCKET_BINS = [18, 25, 35, 45, 55, 200]


def _age_from_dob(dob) -> float | None:
    """Age from the date of birth. The year in the database is real even if the month/day
    is a default placeholder (01.01), so it is good enough for an age bucket."""
    if pd.isna(dob):
        return None
    dob_ts = pd.to_datetime(dob, errors="coerce")
    if pd.isna(dob_ts) or dob_ts.year <= 1900:
        return None
    today = pd.Timestamp.now()
    age = today.year - dob_ts.year - ((today.month, today.day) < (dob_ts.month, dob_ts.day))
    return age if 14 <= age <= 90 else None


def customer_portrait(df: pd.DataFrame, recency_days: int = 60) -> dict:
    if df.empty:
        return {}

    d = df.copy()
    d["date_z"] = pd.to_datetime(d["date_z"])

    card_dob = d.groupby("card_id")["dob"].first()
    card_age = card_dob.apply(_age_from_dob)
    d["age"] = d["card_id"].map(card_age)
    d["age_bucket"] = pd.cut(
        d["age"], bins=AGE_BUCKET_BINS, right=False, labels=AGE_BUCKET_LABELS
    )

    total_spend = float(d["spend"].sum())

    # 1. Core audience by spend
    by_age = (
        d.dropna(subset=["age_bucket"])
        .groupby("age_bucket", observed=True)["spend"].sum()
        .reindex(AGE_BUCKET_LABELS).fillna(0)
        .reset_index()
    )
    by_age.columns = ["Age group", "Spend"]
    by_age["Share %"] = by_age["Spend"] / total_spend * 100 if total_spend else 0
    median_age = float(d["age"].dropna().median()) if d["age"].notna().any() else None

    # 2. Breakdown by shop (geo)
    by_shop_age = (
        d.dropna(subset=["age_bucket"])
        .groupby(["shop_name", "age_bucket"], observed=True)["spend"].sum()
        .reset_index()
        .pivot(index="shop_name", columns="age_bucket", values="spend")
        .reindex(columns=AGE_BUCKET_LABELS, fill_value=0)
        .fillna(0)
    )
    shop_totals = by_shop_age.sum(axis=1)
    by_shop_age_pct = (
        by_shop_age.div(shop_totals.replace(0, np.nan), axis=0) * 100
    ).fillna(0)

    # 3. Behaviour
    per_card = (
        d.groupby("card_id")
        .agg(
            spend=("spend", "sum"),
            visits=("zakaz_id", "nunique"),
            first_purchase=("date_z", "min"),
            last_purchase=("date_z", "max"),
            age_bucket=("age_bucket", "first"),
            phone=("phone", "first"),
        )
        .reset_index()
        .sort_values("spend", ascending=False)
    )
    n_cards = len(per_card)
    top10_n = max(1, int(np.ceil(n_cards * 0.1)))
    top10_share = (
        per_card["spend"].head(top10_n).sum() / total_spend * 100 if total_spend else 0
    )

    one_time_pct = float((per_card["visits"] == 1).mean() * 100) if n_cards else 0
    multi_pct = float((per_card["visits"] >= 2).mean() * 100) if n_cards else 0

    max_date = d["date_z"].max()
    # The data is already limited to a one-year window, so "new" is counted relative to the last 90 days
    # of that window — otherwise with cutoff=365 days practically all customers would be
    # "new" (a tautology: the first purchase within the loaded data is always within a year).
    new_cutoff = max_date - pd.Timedelta(days=90)
    per_card["is_new"] = per_card["first_purchase"] >= new_cutoff
    new_customers_pct = float(per_card["is_new"].mean() * 100) if n_cards else 0
    new_customers_spend_share = (
        per_card.loc[per_card["is_new"], "spend"].sum() / total_spend * 100
        if total_spend else 0
    )

    # 4. Action list: core 25-34, bought once, have not returned for N days
    recency_cutoff = max_date - pd.Timedelta(days=recency_days)
    action_list = per_card[
        (per_card["age_bucket"] == "25-34")
        & (per_card["visits"] == 1)
        & (per_card["last_purchase"] < recency_cutoff)
    ][["card_id", "spend", "last_purchase", "phone"]].rename(columns={
        "card_id": "Card", "spend": "Spent",
        "last_purchase": "Last purchase", "phone": "Phone",
    }).sort_values("Spent", ascending=False).reset_index(drop=True)

    return {
        "by_age":                     by_age,
        "median_age":                 median_age,
        "by_shop_age":                by_shop_age.reset_index(),
        "by_shop_age_pct":            by_shop_age_pct.reset_index(),
        "top10_share":                top10_share,
        "one_time_pct":               one_time_pct,
        "multi_pct":                  multi_pct,
        "new_customers_pct":          new_customers_pct,
        "new_customers_spend_share":  new_customers_spend_share,
        "action_list":                action_list,
        "total_spend":                total_spend,
        "n_cards":                    n_cards,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  CROSS-SELL (LIFT)
# ─────────────────────────────────────────────────────────────────────────────

def cross_sell_pairs(df: pd.DataFrame, min_together: int = 20) -> pd.DataFrame:
    """Lift for category pairs within one check: lift = P(A and B) / (P(A)·P(B)).

    lift > 1 means the categories are bought together more often than by chance.
    """
    if df.empty:
        return pd.DataFrame()

    baskets = (
        df.dropna(subset=["category"])
        .groupby("oid")["category"]
        .apply(lambda s: sorted(set(s)))
    )

    pair_counts, cat_counts, n = Counter(), Counter(), 0
    for cats in baskets:
        if not cats:
            continue
        n += 1
        for c in cats:
            cat_counts[c] += 1
        for a, b in combinations(cats, 2):
            pair_counts[(a, b)] += 1

    if n == 0 or not pair_counts:
        return pd.DataFrame()

    rows = []
    for (a, b), together in pair_counts.items():
        pa, pb = cat_counts[a] / n, cat_counts[b] / n
        lift = (together / n) / (pa * pb) if pa and pb else 0
        rows.append((a, b, together, round(lift, 2)))

    result = pd.DataFrame(rows, columns=["Category A", "Category B", "Combined", "Lift"])
    return (
        result[result["Combined"] >= min_together]
        .sort_values("Lift", ascending=False)
        .reset_index(drop=True)
    )


# ─────────────────────────────────────────────────────────────────────────────
#  BASKET STATS
# ─────────────────────────────────────────────────────────────────────────────

def basket_stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {}

    d = df.copy()
    d["date_z"] = pd.to_datetime(d["date_z"])

    by_shop = (
        d.groupby("shop_name")["items"].mean().round(2)
        .reset_index()
        .rename(columns={"shop_name": "Shop", "items": "Avg. items per check"})
        .sort_values("Avg. items per check", ascending=False)
    )

    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    d["weekday_n"] = d["date_z"].dt.weekday
    d["weekday"] = d["weekday_n"].map(lambda x: day_names[x])
    by_weekday = (
        d.groupby(["weekday_n", "weekday"])["items"].mean().round(2)
        .reset_index()
        .sort_values("weekday_n")
        .rename(columns={"weekday": "Weekday", "items": "Avg. items per check"})
        [["Weekday", "Avg. items per check"]]
    )

    def _bucket(n):
        if n <= 1:
            return "1"
        if n == 2:
            return "2"
        return "3+"

    d["bucket"] = d["items"].apply(_bucket)
    dist = (
        d["bucket"].value_counts(normalize=True).mul(100).round(1)
        .reindex(["1", "2", "3+"]).fillna(0)
        .reset_index()
    )
    dist.columns = ["Items per check", "Share %"]

    return {
        "by_shop":     by_shop,
        "by_weekday":  by_weekday,
        "distribution": dist,
        "avg_overall": round(float(d["items"].mean()), 2),
        "n_checks":    len(d),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  WEIGHTED AVERAGE PRICE (descriptive, NO causal conclusions)
# ─────────────────────────────────────────────────────────────────────────────

def weighted_avg_price(df: pd.DataFrame) -> pd.DataFrame:
    """Weighted (by sell-through speed) vs simple average price by category.

    A purely descriptive metric — NOT a "price drives demand" model. In this data
    a discount is usually applied to a product that already sells poorly (reverse
    causality), so any causal interpretation here would be wrong.
    """
    if df.empty:
        return pd.DataFrame()

    pure_sales = df[df["quantity"] > 0].copy()
    if pure_sales.empty:
        return pd.DataFrame()

    per_item = (
        pure_sales.groupby(["tovar_id", "category"])
        .agg(avg_price=("price", "mean"), qty_sold=("quantity", "sum"))
        .reset_index()
    )

    def _wavg(g):
        w = g["qty_sold"]
        return (g["avg_price"] * w).sum() / w.sum() if w.sum() else 0

    result = (
        per_item.groupby("category")
        .apply(lambda g: pd.Series({
            "weighted_price": _wavg(g),
            "simple_price":  g["avg_price"].mean(),
            "products":      g["tovar_id"].nunique(),
            "sold_pcs":   g["qty_sold"].sum(),
        }), include_groups=False)
        .reset_index()
    )
    result["diff_%"] = (
        (result["weighted_price"] - result["simple_price"])
        / result["simple_price"].replace(0, np.nan) * 100
    )
    return result.sort_values("sold_pcs", ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
#  AI EXPORT (compact snapshot for a prompt)
# ─────────────────────────────────────────────────────────────────────────────

def build_ai_snapshot(df: pd.DataFrame, stock_df: pd.DataFrame,
                       abc_df: pd.DataFrame, period_label: str) -> str:
    """Compact markdown snapshot of the data (a few KB) to paste into an AI prompt."""
    lines = [
        "You are analysing data from a retail apparel chain (physical shops",
        "and an online channel). Below is a snapshot",
        f"of the data for the period {period_label}. Help me answer my business",
        "question based on this data. [I will add my question below]",
        "",
        "---",
        "OVERALL METRICS:",
    ]

    metrics = summary_metrics(df) if not df.empty else {}
    lines.append(f"  Revenue: {metrics.get('revenue', 0):,.0f} UAH")
    lines.append(f"  Sold: {metrics.get('sales_count', 0):,.0f} pcs")
    lines.append(f"  Margin: {metrics.get('margin', 0):.1f}%")
    lines.append("")

    lines.append("REVENUE BY SHOP:")
    by_shop = revenue_by_shop(df) if not df.empty else pd.DataFrame()
    if not by_shop.empty:
        t = by_shop[["shop_name", "revenue", "margin"]].head(15).copy()
        t.columns = ["Shop", "Revenue", "Margin %"]
        t["Revenue"] = t["Revenue"].round(0)
        t["Margin %"] = t["Margin %"].round(1)
        lines.append(t.to_string(index=False))
    else:
        lines.append("  (no data)")
    lines.append("")

    lines.append("REVENUE BY CATEGORY:")
    by_cat = revenue_by_category(df) if not df.empty else pd.DataFrame()
    if not by_cat.empty:
        t = by_cat.head(20).copy()
        t.columns = ["Category", "Revenue", "Quantity", "Share %"]
        t["Revenue"] = t["Revenue"].round(0)
        t["Share %"] = t["Share %"].round(1)
        lines.append(t.to_string(index=False))
    else:
        lines.append("  (no data)")
    lines.append("")

    lines.append("ABC ANALYSIS (top 15 per group):")
    if not abc_df.empty:
        for grp in ["A", "B", "C"]:
            sub = abc_df[abc_df["abc"] == grp].head(15)
            if sub.empty:
                continue
            lines.append(f"  Group {grp}:")
            t = sub[["product_code", "product_name", "revenue", "margin"]].copy()
            t.columns = ["Code", "Name", "Revenue", "Margin %"]
            t["Revenue"] = t["Revenue"].round(0)
            t["Margin %"] = t["Margin %"].round(1)
            lines.append(t.to_string(index=False))
    else:
        lines.append("  (no data)")
    lines.append("")

    lines.append("STOCK THAT NEEDS ATTENTION (group C, large capital):")
    if not stock_df.empty and not abc_df.empty:
        c_codes = set(abc_df[abc_df["abc"] == "C"]["product_code"])
        stock_real = stock_df[
            ~stock_df["product_name"].str.lower().str.contains(
                "|".join(NON_PRODUCT_NAME_WORDS), na=False
            )
        ]
        stock_by_model = aggregate_stock_by_model(stock_real)
        stock_c = (
            stock_by_model[stock_by_model["product_code"].isin(c_codes)]
            .sort_values("capital", ascending=False)
            .head(15)
        )
        if not stock_c.empty:
            t = stock_c[["product_name", "stock_qty", "capital"]].copy()
            t.columns = ["Name", "In warehouse (pcs)", "Frozen (UAH)"]
            t["Frozen (UAH)"] = t["Frozen (UAH)"].round(0)
            lines.append(t.to_string(index=False))
        else:
            lines.append("  (no data)")
    else:
        lines.append("  (no data)")
    lines.append("")

    lines.append("---")
    lines.append("MY QUESTION:")
    lines.append("[write your question here]")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
#  COMPARISON REPORT (period A vs period B)
# ─────────────────────────────────────────────────────────────────────────────

def _pct_change(a: float, b: float) -> float | None:
    """% change of b relative to a. None if the base value is 0 — division makes no sense."""
    if not a:
        return None
    return (b - a) / a * 100


def compare_periods(df_a: pd.DataFrame, df_b: pd.DataFrame) -> dict:
    """Comparison of two periods by category and key indicators.

    df_a — the base (earlier) period, df_b — the period compared with it.
    Only computed data (tables, % changes) — no generated conclusions/text.
    """
    metrics_a = summary_metrics(df_a)
    metrics_b = summary_metrics(df_b)

    empty_cat = pd.DataFrame(columns=["category", "revenue", "quantity", "share_pct"])
    cat_a = revenue_by_category(df_a) if not df_a.empty else empty_cat
    cat_b = revenue_by_category(df_b) if not df_b.empty else empty_cat

    merged = (
        cat_a[["category", "revenue", "quantity"]]
        .merge(
            cat_b[["category", "revenue", "quantity"]],
            on="category", how="outer", suffixes=("_a", "_b"),
        )
        .fillna(0)
    )
    if not merged.empty:
        for col in ("revenue_a", "quantity_a", "revenue_b", "quantity_b"):
            merged[col] = merged[col].astype(float)
        merged["change_pct"] = np.where(
            merged["revenue_a"] > 0,
            (merged["revenue_b"] - merged["revenue_a"]) / merged["revenue_a"].replace(0, np.nan) * 100,
            np.where(merged["revenue_b"] > 0, 100.0, 0.0),
        )
        merged = merged.sort_values("revenue_b", ascending=False).reset_index(drop=True)
    else:
        merged["change_pct"] = pd.Series(dtype=float)

    # Declines: categories that existed in period A (including those that disappeared in B —
    # that is the most extreme decline, -100%, and must be visible).
    top_decline = merged[merged["revenue_a"] > 0].sort_values("change_pct").head(10)
    # Growth: categories present in B (new categories get change_pct=100%,
    # as a conventional "from zero" marker).
    top_growth = merged[merged["revenue_b"] > 0].sort_values("change_pct", ascending=False).head(10)

    metrics_compare = pd.DataFrame([
        {"metric": "Revenue (UAH)", "a": metrics_a["revenue"], "b": metrics_b["revenue"],
         "change_pct": _pct_change(metrics_a["revenue"], metrics_b["revenue"])},
        {"metric": "Quantity (pcs)", "a": metrics_a["sales_count"], "b": metrics_b["sales_count"],
         "change_pct": _pct_change(metrics_a["sales_count"], metrics_b["sales_count"])},
        {"metric": "Average price (UAH)", "a": metrics_a["avg_item_price"], "b": metrics_b["avg_item_price"],
         "change_pct": _pct_change(metrics_a["avg_item_price"], metrics_b["avg_item_price"])},
        {"metric": "Gross profit (UAH)", "a": metrics_a["gross_profit"], "b": metrics_b["gross_profit"],
         "change_pct": _pct_change(metrics_a["gross_profit"], metrics_b["gross_profit"])},
        {"metric": "Margin (%)", "a": metrics_a["margin"], "b": metrics_b["margin"],
         "change_pct": None},
    ])

    return dict(
        cat_a=cat_a, cat_b=cat_b, merged=merged,
        top_decline=top_decline, top_growth=top_growth,
        metrics_a=metrics_a, metrics_b=metrics_b,
        metrics_compare=metrics_compare,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# REPRICING: ELASTICITY ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def reprice_waves(reprices_df: pd.DataFrame) -> pd.DataFrame:
    """Normalises repricing into waves with semantics."""
    if reprices_df.empty:
        return pd.DataFrame()

    # Group by (reprice_date, tovar_id)
    waves = reprices_df.groupby(["reprice_date", "tovar_id"]).agg({
        "new_price": "max",
        "cost_price": "max",
        "old_price": lambda x: x[reprices_df.loc[x.index, "quantity"].idxmax()] if (reprices_df.loc[x.index, "quantity"] > 0).any() else x.mode()[0] if len(x.mode()) > 0 else x.iloc[0],
        "quantity": "sum",
        "product_name": "first",
        "product_code": "first",
    }).reset_index()

    # Classification
    waves["type"] = waves.apply(
        lambda r: "initial setup" if r["old_price"] == 0 else
                   "no change" if r["new_price"] == r["old_price"] else
                   "markdown" if r["new_price"] < r["old_price"] else "price increase",
        axis=1
    )

    # Derived values
    waves["change_%"] = (waves["new_price"] - waves["old_price"]) / waves["old_price"] * 100
    waves["change_%"] = waves["change_%"].where(waves["type"] != "initial setup", np.nan)
    waves["new_margin_%"] = (waves["new_price"] - waves["cost_price"]) / waves["new_price"] * 100

    # Category
    waves["category"] = waves["product_name"].str.lower().str.split().str[0]
    waves["category"] = waves["category"].map(lambda x: CATEGORY_ALIASES.get(x, x))

    # Model
    waves["model"] = waves["product_name"].apply(_model_name)

    # Column names
    waves.rename(columns={
        "new_price": "new_price",
        "old_price": "old_price",
        "cost_price": "cost",
        "quantity": "stock_on_date",
    }, inplace=True)

    return waves[["reprice_date", "tovar_id", "product_code", "model", "category", "type",
                  "old_price", "new_price", "cost", "change_%", "new_margin_%", "stock_on_date"]]


def reprice_effect(waves_df: pd.DataFrame, sales_daily_df: pd.DataFrame,
                   first_receipts_df: pd.DataFrame, window=21,
                   min_stock=3) -> pd.DataFrame:
    """Effect of repricing on the sales rate, and elasticity."""
    if waves_df.empty or sales_daily_df.empty:
        return pd.DataFrame()

    # Filter: markdowns/price increases only
    waves_df = waves_df[~waves_df["type"].isin(["initial setup", "no change"])].copy()
    if waves_df.empty:
        return pd.DataFrame()

    # Exclude waves with a MIXED direction: if within one (date, code) some
    # items get more expensive and some cheaper at the same time — that is not a
    # directed price change but price alignment between sizes/colours (all items
    # converge on one price from different sides). Such waves have no
    # unambiguous "type" and distort the sign of the effect.
    type_counts = waves_df.groupby(["reprice_date", "product_code"])["type"].nunique()
    mixed_keys = set(type_counts[type_counts > 1].index)
    if mixed_keys:
        key_idx = pd.MultiIndex.from_frame(waves_df[["reprice_date", "product_code"]])
        waves_df = waves_df[~key_idx.isin(mixed_keys)]
    if waves_df.empty:
        return pd.DataFrame()

    # Aggregate by (reprice_date, product_code): prices weighted by stock,
    # simple averages when total stock is zero (such waves are filtered out by
    # min_stock below anyway). At the same time record which tovar_ids actually
    # take part in this wave — this is critical for the sales-rate calculation
    # below (you cannot take ALL sizes of the model over all history: many waves
    # include only some sizes, and mixing them in can flip the sign of the
    # measured effect).
    agg_rows = []
    wave_tovars = {}
    for (rdate, code), g in waves_df.groupby(["reprice_date", "product_code"]):
        w = g["stock_on_date"]
        tot = w.sum()
        if tot > 0:
            old_p = float((g["old_price"] * w).sum() / tot)
            new_p = float((g["new_price"] * w).sum() / tot)
            cost_p = float((g["cost"] * w).sum() / tot)
        else:
            old_p = float(g["old_price"].mean())
            new_p = float(g["new_price"].mean())
            cost_p = float(g["cost"].mean())
        agg_rows.append({
            "reprice_date": rdate, "product_code": code,
            "old_price": old_p, "new_price": new_p, "cost": cost_p,
            "stock_on_date": float(tot),
            "model": g["model"].iloc[0], "category": g["category"].iloc[0],
            "type": g["type"].iloc[0],
        })
        wave_tovars[(rdate, code)] = g["tovar_id"].tolist()
    agg_waves = pd.DataFrame(agg_rows)

    # NO_CODE (gift certificates etc.) — not models
    agg_waves = agg_waves[~agg_waves["product_code"].astype(str).str.startswith("NO_CODE")]

    # Filter: min. stock (nothing to sell — the effect cannot be measured)
    agg_waves = agg_waves[agg_waves["stock_on_date"] >= min_stock]

    # Polluted "before" window: another wave of the same model within window days
    agg_waves = agg_waves.sort_values(["product_code", "reprice_date"])
    prev_date = agg_waves.groupby("product_code")["reprice_date"].shift(1)
    gap_days = (
        pd.to_datetime(agg_waves["reprice_date"]) - pd.to_datetime(prev_date)
    ).dt.days
    agg_waves = agg_waves[gap_days.isna() | (gap_days > window)]

    if agg_waves.empty:
        return pd.DataFrame()

    rows = []
    for _, wave in agg_waves.iterrows():
        code = wave["product_code"]
        reprice_date = pd.to_datetime(wave["reprice_date"]).date()
        tovars = wave_tovars.get((wave["reprice_date"], code), [])

        if not tovars:
            continue

        sales_sub = sales_daily_df[sales_daily_df["tovar_id"].isin(tovars)].copy()
        sales_sub["sale_date_only"] = sales_sub["sale_date"].dt.date

        # Before/after windows
        date_before = reprice_date - timedelta(days=window)
        date_after = reprice_date + timedelta(days=window)

        # Rate before (exclude the day itself)
        sales_before = sales_sub[
            (sales_sub["sale_date_only"] >= date_before) &
            (sales_sub["sale_date_only"] < reprice_date)
        ]["qty"].sum()
        rate_before = sales_before / window if sales_before > 0 else 0

        # Rate after
        sales_after = sales_sub[
            (sales_sub["sale_date_only"] > reprice_date) &
            (sales_sub["sale_date_only"] <= date_after)
        ]["qty"].sum()
        rate_after = sales_after / window if sales_after > 0 else 0

        # Window check (not closed — skip)
        if date_after > datetime.now().date():
            continue

        # Both rates are zero — the wave is unmeasurable, noise
        if rate_before == 0 and rate_after == 0:
            continue

        prymitka = "not sold before repricing" if rate_before == 0 else ""

        uplift = rate_after / rate_before if rate_before > 0 else np.nan

        # Elasticity
        if rate_before > 0 and rate_after > 0 and wave["old_price"] > 0 and wave["new_price"] > 0:
            elasticity = np.log(rate_after / rate_before) / np.log(wave["new_price"] / wave["old_price"])
            if elasticity < -10 or elasticity > 10:
                elasticity = np.nan
        else:
            elasticity = np.nan

        # Money effect (markdowns only)
        if wave["type"] == "markdown":
            margin_after = rate_after * window * (wave["new_price"] - wave["cost"])
            margin_before = rate_before * window * (wave["old_price"] - wave["cost"])
            effect_grn = margin_after - margin_before
            verdict = "paid off" if effect_grn > 0 else "did not pay off"
            cleared_pct = min(100, rate_after * window / wave["stock_on_date"] * 100)
        else:
            effect_grn = np.nan
            verdict = ""
            cleared_pct = np.nan

        rows.append({
            "reprice_date": reprice_date,
            "SKU": code,
            "model": wave["model"],
            "category": wave["category"],
            "type": wave["type"],
            "old_price": wave["old_price"],
            "new_price": wave["new_price"],
            "change_%": (wave["new_price"] - wave["old_price"]) / wave["old_price"] * 100,
            "stock_on_date": wave["stock_on_date"],
            "rate_before": rate_before,
            "rate_after": rate_after,
            "uplift": uplift,
            "elasticity": elasticity,
            "interpretation": elasticity_label(elasticity),
            "effect_uah": effect_grn,
            "verdict": verdict,
            "stock_cleared_%": cleared_pct,
            "note": prymitka,
        })

    return pd.DataFrame(rows)


def elasticity_label(e: float) -> str:
    """Human-readable description of a price-elasticity value: direction + strength.

    Sign: negative = normal demand (cheaper → people buy more — almost any product
    behaves like this). Positive = an anomaly: sales grew TOGETHER with a price
    increase (or fell together with a markdown) — usually a coincidence with a
    season/promotion/other factor rather than a reaction to the price itself
    (the model does not adjust for seasonality, see the explanation in the UI).

    Magnitude |e|: how strongly demand reacts to a price change.
    """
    if e is None or (isinstance(e, float) and pd.isna(e)):
        return "—"
    direction = "normal demand" if e < 0 else "anomaly (check season/promotions)"
    m = abs(e)
    if m < 0.5:
        strength = "very inelastic (price barely affects volume)"
    elif m < 1.0:
        strength = "inelastic (volume reacts more weakly than price)"
    elif m < 1.5:
        strength = "roughly unitary (volume reacts almost 1:1 with price)"
    elif m < 3.0:
        strength = "elastic (volume reacts more strongly than price)"
    else:
        strength = "very elastic (volume very sensitive to price)"
    return f"{strength}, {direction}"




def price_history(waves_df: pd.DataFrame, code: str) -> pd.DataFrame:
    """Price history of a model for a step chart and a table.

    Waves are at tovar_id level (size/colour); for the model we aggregate by date
    using the median (within a wave the prices of sizes are almost always the same).
    """
    if waves_df.empty:
        return pd.DataFrame()

    waves_sub = waves_df[waves_df["product_code"] == code]
    if waves_sub.empty:
        return pd.DataFrame()

    hist = (
        waves_sub.groupby("reprice_date")
        .agg(
            old_price=("old_price", "median"),
            new_price=("new_price", "median"),
            type=("type", lambda s: s.mode()[0] if len(s.mode()) > 0 else s.iloc[0]),
        )
        .reset_index()
        .sort_values("reprice_date")
        .rename(columns={"reprice_date": "date"})
    )
    hist["change_%"] = np.where(
        hist["old_price"] > 0,
        (hist["new_price"] - hist["old_price"]) / hist["old_price"] * 100,
        np.nan,
    )
    return hist


# ═══════════════════════════════════════════════════════════════════════════════
#  CONVERSION (counter traffic × checks) — the "Conversions" tab
# ═══════════════════════════════════════════════════════════════════════════════
#
# Inputs:
#   visitors_df — counters.load_visitors(): [date, hour, shop_id, entries, exits,
#                 visitors, imbalance_pct]. shop_id — a physical shop, WITHOUT shop_name.
#   checks_df   — db.load_checks_hourly()/load_checks_daily(): [shop_id, shop_name,
#                 date, (hour), checks, items, revenue]. Only PAID checks
#                 (CHECK_REVENUE_CALC_TYPES) — reservations/unclosed orders
#                 are excluded because they are not purchases.
#
# The visitor counter counts all traffic (staff, couriers, repeat entries),
# so absolute conversion is ALWAYS understated relative to the "true" one — the metrics below
# are meant for DYNAMICS and COMPARISON between shops, not for industry benchmarks.

WEEKDAY_NAMES_UA = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Counter diagnostic thresholds, chosen as "an obvious anomaly", not a
# "statistical bound" — deliberately conservative so as not to throw out
# normal traffic fluctuations.
# An entry/exit mismatch NO LONGER excludes a day (see _status): visitors are
# taken from entries, so an exit-sensor failure does not affect the number. The constant
# is kept as the threshold for "worth showing in equipment diagnostics".
HEALTH_IMBALANCE_THRESHOLD_PCT = 20.0
HEALTH_LOW_RATIO = 0.20                 # traffic below 20% of its own weekday median — suspicious_low
HEALTH_HIGH_RATIO = 3.0                 # traffic above 3× the median — suspicious_high
HEALTH_MAX_CONVERSION_PCT = 100.0       # conversion > 100% is physically impossible — suspicious_low


def _aggregate_visitors_daily(visitors_df: pd.DataFrame) -> pd.DataFrame:
    """Rolls hourly traffic up to daily: [date, shop_id, entries, exits, visitors, imbalance_pct]."""
    if visitors_df.empty:
        return pd.DataFrame(columns=["date", "shop_id", "entries", "exits", "visitors", "imbalance_pct"])
    d = visitors_df.groupby(["date", "shop_id"], as_index=False).agg(
        entries=("entries", "sum"), exits=("exits", "sum"), visitors=("visitors", "sum"),
    )
    # Base — the average of the two sensors, as in counters.load_visitors: visitors
    # now equal entries, and dividing the mismatch by it would measure it
    # differently than at the hourly level.
    avg = (d["entries"] + d["exits"]) / 2
    denom = avg.where(avg != 0)
    d["imbalance_pct"] = ((d["entries"] - d["exits"]).abs() / denom * 100).fillna(0.0)
    return d


def _aggregate_checks_daily(checks_df: pd.DataFrame) -> pd.DataFrame:
    """Rolls hourly checks up to daily: [date, shop_id, shop_name, checks, items, revenue].

    Also accepts an already daily checks_df (without the 'hour' column) — then it simply returns a copy
    with the correct grouping (idempotent).
    """
    if checks_df.empty:
        return pd.DataFrame(columns=["date", "shop_id", "shop_name", "checks", "items",
                                     "items_socks", "revenue"])
    agg = dict(checks=("checks", "sum"), items=("items", "sum"), revenue=("revenue", "sum"))
    if "items_socks" in checks_df.columns:
        agg["items_socks"] = ("items_socks", "sum")
    return checks_df.groupby(["date", "shop_id", "shop_name"], as_index=False).agg(**agg)


def merge_traffic_checks(visitors_df: pd.DataFrame, checks_df: pd.DataFrame) -> pd.DataFrame:
    """Joins traffic and checks into one tidy DataFrame.

    Hourly if checks_df has an 'hour' column (and visitors_df is not empty) —
    otherwise daily. Outer join: days with checks but no traffic (a shop without a
    counter) or with traffic but no checks (a zero day) — both are kept, zeros
    are not silently substituted (NaN stays NaN rather than 0, to distinguish
    "no counter" from "zero visitors").

    Returns: [date, (hour), shop_id, shop_name, visitors, entries, exits,
              imbalance_pct, checks, items, revenue]
    """
    hourly = "hour" in checks_df.columns and not visitors_df.empty
    keys = ["date", "hour", "shop_id"] if hourly else ["date", "shop_id"]

    v = visitors_df.copy() if hourly else _aggregate_visitors_daily(visitors_df)
    c = checks_df.copy() if hourly else _aggregate_checks_daily(checks_df)

    if v.empty and c.empty:
        cols = keys + ["shop_name", "visitors", "entries", "exits", "imbalance_pct",
                       "checks", "items", "revenue"]
        return pd.DataFrame(columns=cols)

    # date from counters.py/db.py arrives as a python date — normalise to
    # datetime64, otherwise later merge() with counter_health() (which also
    # converts to datetime64) would fail on mismatched column types.
    if not v.empty:
        v["date"] = pd.to_datetime(v["date"])
    if not c.empty:
        c["date"] = pd.to_datetime(c["date"])

    shop_names = c[["shop_id", "shop_name"]].drop_duplicates() if not c.empty else pd.DataFrame(columns=["shop_id", "shop_name"])

    merged = pd.merge(v, c.drop(columns=["shop_name"], errors="ignore"), on=keys, how="outer")
    merged = merged.merge(shop_names, on="shop_id", how="left")
    merged["shop_name"] = merged["shop_name"].fillna(merged["shop_id"].map(SHOP_NAMES))

    for col in ("visitors", "entries", "exits", "checks", "items", "items_socks", "revenue"):
        if col not in merged.columns:
            merged[col] = np.nan

    return merged.sort_values(keys).reset_index(drop=True)


def counter_health(visitors_df: pd.DataFrame, checks_df: pd.DataFrame) -> pd.DataFrame:
    """Counter diagnostics by day and shop — a safeguard against conversion >100%.

    Statuses:
      ok              — traffic is normal, conversion is calculated
      no_data         — the day is missing from the API response entirely (a shop without a counter,
                        or the counter is not yet connected / disconnected)
      dead            — 0 visitors with ≥1 paid check
      suspicious_low  — conversion >100% OR traffic < 20% of its own weekday median
      suspicious_high — traffic > 3× its own weekday median (zones counted twice)

    There is NO imbalanced status any more: visitors are counted by entries, so an
    exit-sensor failure does not affect the number and is no reason to discard a day.
    The mismatch remains in the imbalance_pct column as an equipment indicator.

    The median is calculated FOR THE SAME SHOP AND WEEKDAY (Saturday ≠ Tuesday),
    so as not to confuse "a normal busy weekend" with an anomaly.
    Requires ≥ 4 observations of the weekday in the period — otherwise the median is unreliable
    and the status stays 'ok' (not enough data for diagnostics, not a signal of a problem).
    """
    vd = _aggregate_visitors_daily(visitors_df)
    cd = _aggregate_checks_daily(checks_df)

    if vd.empty and cd.empty:
        return pd.DataFrame(columns=["shop_id", "shop_name", "date", "status",
                                     "visitors", "checks", "conversion_pct", "imbalance_pct"])

    merged = pd.merge(vd, cd, on=["date", "shop_id"], how="outer")
    merged["shop_name"] = merged["shop_id"].map(SHOP_NAMES)
    merged["date"] = pd.to_datetime(merged["date"])
    merged["weekday"] = merged["date"].dt.weekday

    has_traffic = merged["visitors"].notna()
    merged["visitors"] = merged["visitors"].fillna(0)
    merged["checks"] = merged["checks"].fillna(0)
    merged["imbalance_pct"] = merged["imbalance_pct"].fillna(0)
    merged["conversion_pct"] = np.where(
        merged["visitors"] > 0, merged["checks"] / merged["visitors"] * 100, np.nan
    )

    # Traffic median by (shop, weekday) among days when the counter responded at all
    med = (
        merged[has_traffic]
        .groupby(["shop_id", "weekday"])["visitors"]
        .agg(median="median", n="count")
        .reset_index()
    )
    merged = merged.merge(med, on=["shop_id", "weekday"], how="left")

    def _status(row):
        if not row["_has_traffic"]:
            return "no_data"
        if row["visitors"] == 0 and row["checks"] >= 1:
            return "dead"
        # An entry/exit mismatch NO LONGER EXCLUDES a day (since switching to
        # "visitors = entries"). Averaging (entries+exits)/2 used to mean that a broken
        # EXIT sensor spoiled the number, so the day had to be discarded. Now the
        # number comes from entries only, and an exit problem does not affect it. If the
        # entry sensor itself fails, the checks below catch it (suspicious_low/high
        # against the shop's own median, and conversion > 100%), which look directly at entries.
        # imbalance_pct remains in the data as an equipment-health indicator.
        if pd.notna(row["conversion_pct"]) and row["conversion_pct"] > HEALTH_MAX_CONVERSION_PCT:
            return "suspicious_low"
        if row["n"] >= 4 and row["median"] > 0:
            ratio = row["visitors"] / row["median"]
            if ratio < HEALTH_LOW_RATIO:
                return "suspicious_low"
            if ratio > HEALTH_HIGH_RATIO:
                return "suspicious_high"
        return "ok"

    merged["_has_traffic"] = has_traffic.values
    merged["status"] = merged.apply(_status, axis=1)

    return merged[["shop_id", "shop_name", "date", "status", "visitors", "checks",
                   "conversion_pct", "imbalance_pct"]].sort_values(["shop_name", "date"]).reset_index(drop=True)


def conversion_table(merged_df: pd.DataFrame, health_df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """Conversion summary table for the period, with a counter-health filter.

    freq:
      'H' — PROFILE BY HOUR OF DAY (0-23), summed over all days of the period.
            Not "every hour of every day": over 75 days that would give ~1800 points on the axis —
            an unreadable chart, while the management question "at what hour do we
            lose conversion" requires exactly a day profile.
      'D' daily, 'W' weekly (week start), 'M' monthly.

    Days with a status other than 'ok' are EXCLUDED — conversion is not calculated for them
    (better an honest gap than a made-up number).

    period_start — a machine value for sorting (string labels like
    '01.06.2026' cannot be sorted: pandas parses them day-month reversed,
    and does not parse '06.2026' at all). For 'H' it is a dummy date + hour.

    Returns: [period, period_start, shop_id, shop_name, visitors, checks,
              conversion_pct, items, revenue, atv, upv, rpv]
    """
    cols = ["period", "period_start", "shop_id", "shop_name", "visitors", "checks",
            "conversion_pct", "items", "items_socks", "revenue", "atv", "upv",
            "upv_no_socks", "rpv"]
    if merged_df.empty:
        return pd.DataFrame(columns=cols)

    df = merged_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    ok = health_df.loc[health_df["status"] == "ok", ["shop_id", "date"]].copy()
    if ok.empty:
        return pd.DataFrame(columns=cols)
    ok["date"] = pd.to_datetime(ok["date"])
    df = df.merge(ok.drop_duplicates(), on=["shop_id", "date"], how="inner")
    if df.empty:
        return pd.DataFrame(columns=cols)

    if "items_socks" not in df.columns:
        df["items_socks"] = 0.0

    if freq == "H":
        if "hour" not in df.columns:
            return pd.DataFrame(columns=cols)
        hours = df["hour"].astype(int)
        df["period"] = hours.astype(str).str.zfill(2) + ":00"
        df["period_start"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(hours, unit="h")
    elif freq == "W":
        starts = df["date"].dt.to_period("W").dt.start_time
        df["period"] = starts.dt.strftime("%d.%m.%Y")
        df["period_start"] = starts
    elif freq == "M":
        starts = df["date"].dt.to_period("M").dt.start_time
        df["period"] = starts.dt.strftime("%m.%Y")
        df["period_start"] = starts
    else:
        df["period"] = df["date"].dt.strftime("%d.%m.%Y")
        df["period_start"] = df["date"]

    agg = df.groupby(["period", "period_start", "shop_id", "shop_name"], as_index=False).agg(
        visitors=("visitors", "sum"), checks=("checks", "sum"),
        items=("items", "sum"), items_socks=("items_socks", "sum"),
        revenue=("revenue", "sum"),
    )
    agg["conversion_pct"] = np.where(agg["visitors"] > 0, agg["checks"] / agg["visitors"] * 100, np.nan)
    agg["atv"] = np.where(agg["checks"] > 0, agg["revenue"] / agg["checks"], np.nan)
    agg["upv"] = np.where(agg["checks"] > 0, agg["items"] / agg["checks"], np.nan)
    # UPT without socks: they are cheap compared to the rest of the assortment, so they
    # raise "items per check" while adding almost no money. The two numbers side by side
    # answer different questions: how many things were taken at all, and how many
    # of them are full-value purchases.
    agg["upv_no_socks"] = np.where(
        agg["checks"] > 0, (agg["items"] - agg["items_socks"].fillna(0)) / agg["checks"], np.nan)
    agg["rpv"] = np.where(agg["visitors"] > 0, agg["revenue"] / agg["visitors"], np.nan)

    return agg[cols].sort_values(["period_start", "shop_name"]).reset_index(drop=True)


def conversion_by_shop(merged_df: pd.DataFrame, health_df: pd.DataFrame) -> pd.DataFrame:
    """Conversion summary by shop for the whole given period (for comparison).

    The items column is DELIBERATELY kept in the result: without it the caller
    computed the average items per check from the raw merged_df (all days, including
    days without a counter) while dividing by checks of 'ok' days only — overstating UPT.
    """
    t = conversion_table(merged_df, health_df, freq="D")
    if t.empty:
        return pd.DataFrame(columns=["shop_id", "shop_name", "visitors", "checks",
                                     "revenue", "items", "items_socks", "conversion_pct",
                                     "atv", "upv", "upv_no_socks", "rpv"])
    agg = t.groupby(["shop_id", "shop_name"], as_index=False).agg(
        visitors=("visitors", "sum"), checks=("checks", "sum"), revenue=("revenue", "sum"),
        items=("items", "sum"), items_socks=("items_socks", "sum"),
    )
    agg["conversion_pct"] = np.where(agg["visitors"] > 0, agg["checks"] / agg["visitors"] * 100, np.nan)
    agg["atv"] = np.where(agg["checks"] > 0, agg["revenue"] / agg["checks"], np.nan)
    agg["upv"] = np.where(agg["checks"] > 0, agg["items"] / agg["checks"], np.nan)
    agg["upv_no_socks"] = np.where(
        agg["checks"] > 0, (agg["items"] - agg["items_socks"].fillna(0)) / agg["checks"], np.nan)
    agg["rpv"] = np.where(agg["visitors"] > 0, agg["revenue"] / agg["visitors"], np.nan)
    return agg.sort_values("conversion_pct", ascending=False)


def traffic_seasonality(merged_df: pd.DataFrame, health_df: pd.DataFrame) -> dict:
    """Seasonality indices of traffic and conversion separately by month, weekday, hour.

    Index = (value in the period) / (value over all periods); 1.0 = normal.

    TWO FIXES (both used to flip the conclusion):

    1. checks is filled with zeros. In merged_df an hour with traffic but not a single
       sale has checks=NaN (the outer join found no check row) — and that is not
       "no data", it is "nobody bought". Such rows silently dropped out of the
       average conversion and overstated it. The filter on 'ok' days guarantees the
       counter worked that day, so missing checks = a true zero.

    2. Conversion is calculated as a RATIO OF SUMS (total checks / total visitors),
       not as an average of hourly percentages. Otherwise an hour with 1 visitor
       and 1 check gives 100% and pulls the average up: a late hour could get an
       index of 2+ ("the best hour of the day"), although by the ratio of sums it
       is the worst. Traffic stays an average (it is a level, not a share).
    """
    # Check for emptiness BEFORE accessing the column: a completely empty
    # DataFrame has no columns at all, and health_df["status"] would raise a KeyError.
    empty = pd.DataFrame(columns=["shop_name", "period", "traffic_index", "conversion_index"])
    if merged_df.empty or health_df.empty or "status" not in health_df.columns:
        return {"by_month": empty, "by_weekday": empty.copy(), "by_hour": empty.copy(),
                "insufficient_months": []}

    ok_pairs = health_df[health_df["status"] == "ok"][["shop_id", "date"]]
    if ok_pairs.empty:
        return {"by_month": empty, "by_weekday": empty.copy(), "by_hour": empty.copy(),
                "insufficient_months": []}

    df = merged_df.merge(ok_pairs, on=["shop_id", "date"], how="inner").copy()
    df["date"] = pd.to_datetime(df["date"])
    for col in ("checks", "visitors"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    def _index_by(group_col, label_col, values, min_groups=None):
        rows = []
        insufficient = []
        for shop, g in df.groupby("shop_name"):
            gg = g.groupby(group_col).agg(
                v=("visitors", "mean"), checks=("checks", "sum"), vis=("visitors", "sum"),
            )
            gg["c"] = np.where(gg["vis"] > 0, gg["checks"] / gg["vis"], np.nan)
            if min_groups and gg.shape[0] < min_groups:
                insufficient.append(shop)
            overall_v = g["visitors"].mean()
            overall_c = (g["checks"].sum() / g["visitors"].sum()) if g["visitors"].sum() else 0
            for val in values:
                if val in gg.index and overall_v:
                    iv = gg.loc[val, "v"] / overall_v
                    ic = gg.loc[val, "c"] / overall_c if overall_c else np.nan
                else:
                    iv, ic = 1.0, 1.0
                rows.append({"shop_name": shop, label_col: val, "traffic_index": iv, "conversion_index": ic})
        return pd.DataFrame(rows), insufficient

    df["month"] = df["date"].dt.month
    by_month, insufficient_months = _index_by("month", "month", list(range(1, 13)), min_groups=6)

    df["weekday_n"] = df["date"].dt.weekday
    by_weekday, _ = _index_by("weekday_n", "weekday_n", list(range(7)))
    if not by_weekday.empty:
        by_weekday["weekday"] = by_weekday["weekday_n"].map(lambda x: WEEKDAY_NAMES_UA[x])

    by_hour, _ = _index_by("hour", "hour", list(range(24))) if "hour" in df.columns else (pd.DataFrame(), [])

    return {"by_month": by_month, "by_weekday": by_weekday, "by_hour": by_hour,
            "insufficient_months": insufficient_months}


def hour_weekday_heatmap(merged_df: pd.DataFrame, health_df: pd.DataFrame,
                         metric: str = "visitors") -> pd.DataFrame:
    """Hour × weekday heatmap. metric: 'visitors' | 'checks' | 'conversion_pct' | 'revenue'.

    Only for shops/days with status 'ok' (mandatory for conversion_pct, and
    applied to the other metrics too for consistency).

    Hours when the shop is closed are DROPPED: many of the 24 columns (night and
    early morning) are always empty, and they squeezed working hours into an
    unreadable strip. Working hours are determined from the data itself, not hard-coded.
    """
    if merged_df.empty or "hour" not in merged_df.columns:
        return pd.DataFrame()

    ok_pairs = health_df[health_df["status"] == "ok"][["shop_id", "date"]]
    df = merged_df.merge(ok_pairs, on=["shop_id", "date"], how="inner").copy()
    if df.empty:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["date"])
    df["weekday_n"] = df["date"].dt.weekday

    if metric == "conversion_pct":
        g = df.groupby(["weekday_n", "hour"]).agg(visitors=("visitors", "sum"), checks=("checks", "sum"))
        g["value"] = np.where(g["visitors"] > 0, g["checks"] / g["visitors"] * 100, np.nan)
    else:
        g = df.groupby(["weekday_n", "hour"])[metric].sum().rename("value").to_frame()

    pivot = g["value"].unstack("hour")
    pivot.index = [WEEKDAY_NAMES_UA[i] for i in pivot.index]
    pivot = pivot.reindex(WEEKDAY_NAMES_UA)

    # Working hours are those when the shop has any traffic at all. Always take them from
    # visitors, not from the selected metric: for conversion_pct zero night
    # traffic gives NaN, and for revenue — 0, so the bounds would "drift" with the metric.
    traffic = df.groupby("hour")["visitors"].sum()
    open_hours = traffic[traffic > 0].index
    if len(open_hours) > 0:
        keep = [h for h in pivot.columns if h in set(open_hours)]
        if keep:
            pivot = pivot[keep]
    return pivot


def traffic_vs_basket(merged_df: pd.DataFrame, health_df: pd.DataFrame) -> pd.DataFrame:
    """Correlation of daily traffic with the average number of items per check, by shop.

    Pearson (linear correlation) on daily sums/averages. Significance is a rough
    "|r| > 2/sqrt(n)" estimate (an approximation of the 95% confidence interval for large n,
    without depending on scipy). n < 10 — flagged as not enough data,
    the correlation is still calculated, but without the significant flag.
    """
    cols = ["shop_name", "n", "correlation", "significant"]
    if merged_df.empty:
        return pd.DataFrame(columns=cols)

    ok_pairs = health_df[health_df["status"] == "ok"][["shop_id", "date"]]
    df = merged_df.merge(ok_pairs, on=["shop_id", "date"], how="inner").copy()
    if "hour" in df.columns:
        df = df.groupby(["shop_name", "date"], as_index=False).agg(
            visitors=("visitors", "sum"), checks=("checks", "sum"), items=("items", "sum"),
        )
    if df.empty:
        return pd.DataFrame(columns=cols)

    df["upv"] = np.where(df["checks"] > 0, df["items"] / df["checks"], np.nan)
    df = df.dropna(subset=["visitors", "upv"])

    rows = []
    for shop, g in df.groupby("shop_name"):
        n = len(g)
        if n < 3 or g["visitors"].std() == 0 or g["upv"].std() == 0:
            rows.append({"shop_name": shop, "n": n, "correlation": np.nan, "significant": False})
            continue
        r = g["visitors"].corr(g["upv"])
        threshold = 2 / np.sqrt(n)
        rows.append({"shop_name": shop, "n": n, "correlation": round(r, 3),
                    "significant": bool(abs(r) > threshold) if pd.notna(r) else False})

    return pd.DataFrame(rows, columns=cols).sort_values("correlation", ascending=False, na_position="last")


def shop_benchmark(merged_df: pd.DataFrame, health_df: pd.DataFrame) -> pd.DataFrame:
    """Shop comparison: conversion/traffic/RPV/ATV + z-score relative to the chain median."""
    base = conversion_by_shop(merged_df, health_df)
    if base.empty:
        return base

    out = base.copy()
    for metric in ("conversion_pct", "rpv", "atv", "visitors"):
        med = out[metric].median()
        std = out[metric].std()
        out[f"z_{metric}"] = (out[metric] - med) / std if std else 0.0
    return out


def revenue_bridge(curr: dict, prev: dict) -> dict:
    """Multiplicative decomposition of a revenue change: Revenue = Traffic × Conversion × ATV.

    curr/prev — {"visitors": .., "checks": .., "revenue": ..} for two periods
    (e.g. conversion_by_shop(...).sum() or a chain aggregate).

    Decomposition by the chain-substitution method (as in economic factor
    analysis): factors are changed one at a time in the order traffic→conversion→ATV,
    and the contribution of each is the difference of intermediate revenues. The sum of
    contributions exactly equals the total revenue delta (unlike a naive "share of each
    % separately", which does not add up because of multiplicative cross effects).
    """
    def _rates(d):
        v = d.get("visitors", 0) or 0
        c = d.get("checks", 0) or 0
        r = d.get("revenue", 0) or 0
        conv = c / v if v else 0
        atv = r / c if c else 0
        return v, conv, atv, r

    v0, conv0, atv0, rev0 = _rates(prev)
    v1, conv1, atv1, rev1 = _rates(curr)

    base = v0 * conv0 * atv0
    after_traffic = v1 * conv0 * atv0
    after_conversion = v1 * conv1 * atv0
    after_atv = v1 * conv1 * atv1

    return {
        "revenue_prev": round(rev0, 2), "revenue_curr": round(rev1, 2),
        "delta_total": round(rev1 - rev0, 2),
        "delta_traffic": round(after_traffic - base, 2),
        "delta_conversion": round(after_conversion - after_traffic, 2),
        "delta_atv": round(after_atv - after_conversion, 2),
        "visitors_prev": v0, "visitors_curr": v1,
        "conversion_prev_pct": round(conv0 * 100, 2), "conversion_curr_pct": round(conv1 * 100, 2),
        "atv_prev": round(atv0, 2), "atv_curr": round(atv1, 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  WEAK HOURS ANALYSIS (statistically sound)
# ─────────────────────────────────────────────────────────────────────────────
# Slot = HOUR (across all days of the period), NOT "weekday × hour".
#
# Why: over a typical period a "weekday × hour" breakdown yields ~95 slots with a
# median of only a few checks per slot — at such numbers a conversion percentage is
# pure noise. "Hour only" gives ~14 slots with dozens of checks each, which is workable.
#
# A slot like "Mon 16:00, conversion 1.1%" against a shop average of 6.6% can easily be
# 90 visitors and 1 check over 6 Mondays. A Poisson test gives p≈0.017 — but with ~95
# slots tested the Bonferroni threshold is ~0.0005, so such a "dip" is statistically
# indistinguishable from chance.
MIN_EXPECTED_CHECKS = 10    # fewer — the slot has no statistical weight
SIGNIFICANCE_ALPHA = 0.05   # divided by the number of slots tested (Bonferroni)
NON_TRADING_RATIO = 0.15    # conversion below 15% of the shop's average =
                            # an hour when the shop is not actually trading


def _poisson_lower_tail(k: int, lam: float) -> float:
    """P(X <= k) for a Poisson distribution with mean lam. Without scipy.

    The Poisson approximation of the binomial is valid here because the purchase
    probability is small (conversion ~7%) and the number of visitors is large.
    """
    if lam <= 0:
        return 1.0
    # Recursively, so as not to compute factorials and lose precision for large lam
    term = math.exp(-lam)
    total = term
    for i in range(1, int(k) + 1):
        term *= lam / i
        total += term
    return min(total, 1.0)


def _weak_hour_slots(merged_df: pd.DataFrame, health_df: pd.DataFrame) -> pd.DataFrame:
    """Common basis for staffing_pressure and lost_revenue_by_hour.

    For each (shop, hour) computes: traffic, checks, conversion, the expected
    number of checks at the shop's average conversion, the shortfall p-value and a
    statistical significance flag with a multiple-comparisons correction.
    """
    cols = ["shop_name", "hour", "visitors", "checks", "conv_slot", "conv_shop",
            "expected", "p_value", "non_trading", "significant", "atv", "n_days", "gap"]
    if merged_df.empty or "hour" not in merged_df.columns:
        return pd.DataFrame(columns=cols)

    ok_pairs = health_df[health_df["status"] == "ok"][["shop_id", "date"]]
    df = merged_df.merge(ok_pairs, on=["shop_id", "date"], how="inner").copy()
    if df.empty:
        return pd.DataFrame(columns=cols)

    # An hour with traffic and no sales is a zero, not "no data".
    for c in ("checks", "visitors", "revenue"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    rows = []
    for shop, g in df.groupby("shop_name"):
        tot_v, tot_c = g["visitors"].sum(), g["checks"].sum()
        if tot_v <= 0 or tot_c <= 0:
            continue
        p_shop = tot_c / tot_v
        atv = g["revenue"].sum() / tot_c if tot_c else 0.0

        slot = g[g["visitors"] > 0].groupby("hour", as_index=False).agg(
            visitors=("visitors", "sum"), checks=("checks", "sum"),
            n_days=("date", "nunique"),
        )
        slot = slot[slot["visitors"] > 0]
        if slot.empty:
            continue

        slot["expected"] = slot["visitors"] * p_shop
        # Bonferroni correction: we go through all hours of the shop, so a single
        # "outlier" among them is expected even with no problems at all.
        alpha = SIGNIFICANCE_ALPHA / max(len(slot), 1)

        for _, r in slot.iterrows():
            expected = float(r["expected"])
            observed = int(r["checks"])
            pv = _poisson_lower_tail(observed, expected)
            # A non-trading hour is not a "weak" one. The counter counts staff
            # coming in for a shift before opening, and cleaning after closing.
            # A threshold of "exactly zero checks" is too strict: an opening hour may have
            # 1 check over months against dozens expected, which is obviously not a
            # "conversion failure" but an hour when the shop is still closed.
            # So the criterion is conversion below NON_TRADING_RATIO of the shop's own
            # average: nothing is actually sold there, rather than sold worse.
            conv_slot = observed / r["visitors"]
            non_trading = conv_slot < NON_TRADING_RATIO * p_shop
            rows.append({
                "shop_name": shop, "hour": int(r["hour"]),
                "visitors": float(r["visitors"]), "checks": observed,
                "conv_slot": observed / r["visitors"],
                "conv_shop": p_shop, "expected": expected,
                "p_value": pv,
                "non_trading": non_trading,
                "significant": bool(expected >= MIN_EXPECTED_CHECKS
                                    and pv < alpha and not non_trading),
                "atv": atv, "n_days": int(r["n_days"]),
                "gap": max(p_shop - observed / r["visitors"], 0.0),
            })

    return pd.DataFrame(rows, columns=cols)


def non_trading_hours(merged_df: pd.DataFrame, health_df: pd.DataFrame) -> pd.DataFrame:
    """Hours with traffic but WITHOUT a single check over the whole period.

    This is staff before opening / cleaning after closing. Such traffic really
    drags the shop's average conversion down, so it is useful to see it separately —
    but not as "lost revenue".
    """
    cols = ["Shop", "Hour", "traffic", "days"]
    s = _weak_hour_slots(merged_df, health_df)
    if s.empty:
        return pd.DataFrame(columns=cols)
    nt = s[s["non_trading"] & (s["visitors"] > 0)].copy()
    if nt.empty:
        return pd.DataFrame(columns=cols)
    nt["traffic"] = nt["visitors"].round(0)
    out = nt.rename(columns={"shop_name": "Shop", "hour": "Hour", "n_days": "days"})
    return out[cols].sort_values(["Shop", "Hour"]).reset_index(drop=True)


def conversion_excluding_non_trading(merged_df: pd.DataFrame,
                                     health_df: pd.DataFrame) -> pd.DataFrame:
    """Conversion "as is" vs conversion over trading hours only, by shop.

    Traffic during hours when the shop is not trading (staff before opening, cleaning
    after closing) goes into the denominator and drags conversion down. This function
    shows both numbers side by side — so it is visible by how much, and so that nobody
    compares our "raw" conversion with industry benchmarks blindly.
    """
    cols = ["Shop", "conversion_raw_pct", "conversion_trading_hours_pct",
            "diff_pp", "off_hours_traffic", "traffic_share_pct"]
    s = _weak_hour_slots(merged_df, health_df)
    if s.empty:
        return pd.DataFrame(columns=cols)

    # "Raw" conversion is calculated over ALL 'ok' rows, as in conversion_by_shop and
    # in the KPIs, not over slots: _weak_hour_slots drops hours with zero
    # traffic, but a check can occur there (someone came in at 19:59 and paid at
    # 20:01). Such small discrepancies on one screen undermine trust in the numbers.
    ok = health_df[health_df["status"] == "ok"][["shop_id", "date"]].copy()
    ok["date"] = pd.to_datetime(ok["date"])
    full = merged_df.copy()
    full["date"] = pd.to_datetime(full["date"])
    for col in ("visitors", "checks"):
        full[col] = pd.to_numeric(full[col], errors="coerce").fillna(0)
    full = full.merge(ok, on=["shop_id", "date"], how="inner")
    totals = full.groupby("shop_name")[["visitors", "checks"]].sum()

    rows = []
    for shop, g in s.groupby("shop_name"):
        if shop not in totals.index:
            continue
        v_all = totals.loc[shop, "visitors"]
        c_all = totals.loc[shop, "checks"]
        # Non-trading traffic comes from slots; the rest (including hours with zero
        # traffic) is considered trading, so the parts always add up to the whole.
        nt = g[g["non_trading"]]
        v_nt, c_nt = nt["visitors"].sum(), nt["checks"].sum()
        v_tr, c_tr = v_all - v_nt, c_all - c_nt
        if v_all <= 0:
            continue
        raw = c_all / v_all * 100
        clean = (c_tr / v_tr * 100) if v_tr > 0 else np.nan
        rows.append({
            "Shop": shop,
            "conversion_raw_pct": round(raw, 1),
            "conversion_trading_hours_pct": round(clean, 1) if pd.notna(clean) else np.nan,
            "diff_pp": round(clean - raw, 1) if pd.notna(clean) else np.nan,
            "off_hours_traffic": round(v_nt),
            "traffic_share_pct": round(v_nt / v_all * 100, 1),
        })
    return pd.DataFrame(rows, columns=cols).sort_values(
        "traffic_share_pct", ascending=False).reset_index(drop=True)


def lost_revenue_by_hour(merged_df: pd.DataFrame, health_df: pd.DataFrame) -> pd.DataFrame:
    """Revenue potential in hours where conversion is SIGNIFICANTLY below average.

    Only slots where the shortfall cannot be explained by chance are shown:
    expected number of checks >= MIN_EXPECTED_CHECKS and p-value below the
    Bonferroni threshold. Estimate = (shop_average - slot_conversion) × traffic × ATV.

    Returns an empty DataFrame if there are no statistically significant dips —
    that is a normal and honest result, not an error.
    """
    cols = ["Shop", "Hour", "traffic", "revenue_potential", "conversion_slot_pct",
            "shop_avg_pct", "checks", "expected", "days"]
    s = _weak_hour_slots(merged_df, health_df)
    if s.empty:
        return pd.DataFrame(columns=cols)

    s = s[s["significant"] & (s["gap"] > 0)].copy()
    if s.empty:
        return pd.DataFrame(columns=cols)

    s["revenue_potential"] = s["gap"] * s["visitors"] * s["atv"]
    s["conversion_slot_pct"] = (s["conv_slot"] * 100).round(1)
    s["shop_avg_pct"] = (s["conv_shop"] * 100).round(1)
    s["expected"] = s["expected"].round(0)
    s["traffic"] = s["visitors"].round(0)
    out = s.rename(columns={"shop_name": "Shop", "hour": "Hour",
                            "checks": "checks", "n_days": "days"})
    return out[cols].sort_values("revenue_potential", ascending=False).reset_index(drop=True)




def traffic_elasticity(merged_df: pd.DataFrame, health_df: pd.DataFrame) -> pd.DataFrame:
    """Elasticity of checks to traffic per shop: regression log(checks) ~ log(visitors).

    Coefficient ≈1 — the shop converts any inflow of traffic linearly.
    Coefficient noticeably <1 — checks grow more slowly than traffic: a sign that the
    shop hits its throughput limit (tills/staff/assortment), and extra traffic
    (advertising, location) monetises worse.
    """
    cols = ["shop_name", "n_days", "elasticity", "r2"]
    if merged_df.empty:
        return pd.DataFrame(columns=cols)

    ok_pairs = health_df[health_df["status"] == "ok"][["shop_id", "date"]]
    df = merged_df.merge(ok_pairs, on=["shop_id", "date"], how="inner").copy()
    if "hour" in df.columns:
        df = df.groupby(["shop_name", "date"], as_index=False).agg(
            visitors=("visitors", "sum"), checks=("checks", "sum"),
        )
    df = df[(df["visitors"] > 0) & (df["checks"] > 0)]

    rows = []
    for shop, g in df.groupby("shop_name"):
        n = len(g)
        if n < 10:
            rows.append({"shop_name": shop, "n_days": n, "elasticity": np.nan, "r2": np.nan})
            continue
        x = np.log(g["visitors"].values)
        y = np.log(g["checks"].values)
        slope, intercept = np.polyfit(x, y, 1)
        pred = slope * x + intercept
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot else np.nan
        rows.append({"shop_name": shop, "n_days": n, "elasticity": round(slope, 3),
                    "r2": round(r2, 3) if pd.notna(r2) else np.nan})

    return pd.DataFrame(rows, columns=cols).sort_values("elasticity", ascending=False, na_position="last")


# ─────────────────────────────────────────────────────────────────────────────
#  AUTOMATIC FINDINGS
# ─────────────────────────────────────────────────────────────────────────────
# A deterministic rule engine, not "AI analytics": every finding is a fact from the
# database with a specific number, a trigger threshold and an action. Where chance is
# possible, the same significance test as in the weak-hours analysis is used —
# a rule is not allowed to fire on noise.

INSIGHT_SEVERITY_ORDER = {"critical": 0, "warning": 1, "opportunity": 2, "info": 3}

INSIGHT_MISSING_DAYS_PCT = 20.0    # % of days without a counter → warning


def _prop_z_test(c1: float, n1: float, c2: float, n2: float) -> float:
    """Two-sample z-test of proportions. Returns |z|; > 1.96 ≈ significant at the 95% level."""
    if n1 <= 0 or n2 <= 0:
        return 0.0
    p1, p2 = c1 / n1, c2 / n2
    p = (c1 + c2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) if 0 < p < 1 else 0.0
    return abs(p1 - p2) / se if se > 0 else 0.0


def conversion_insights(merged_df: pd.DataFrame, health_df: pd.DataFrame,
                        bridge: dict | None = None,
                        period_label: str = "") -> list[dict]:
    """Automatic findings for the conversions tab.

    Each finding: severity (critical|warning|opportunity|info), title, detail,
    action, value (money estimate for sorting; 0 if not applicable).
    """
    out: list[dict] = []
    if merged_df.empty or health_df.empty:
        return out

    by_shop = conversion_by_shop(merged_df, health_df)

    # Does the period touch the present? For a long-finished period, "the counter
    # is not working, file a request" is wrong advice: the counter may simply not
    # have existed yet. The wording must depend on whether the problem is current.
    try:
        period_end = pd.to_datetime(health_df["date"]).max()
        is_current = (pd.Timestamp.today().normalize() - period_end).days <= 7
    except Exception:
        is_current = True

    # ── 1. Dead and half-dead counters ──────────────────────────────
    per_shop = health_df.groupby("shop_name")["status"].agg(
        total="count", missing=lambda s: (s == "no_data").sum()
    )
    for name in per_shop[per_shop["missing"] == per_shop["total"]].index:
        if is_current:
            out.append({
                "severity": "critical", "value": 0,
                "title": f"{name}: the counter is not working",
                "detail": f"Over the whole period ({period_label or 'the selected range'}) not a single day "
                          "data, although the shop is trading.",
                "action": "Request to the supplier — check the device's power and connection.",
            })
        else:
            out.append({
                "severity": "info", "value": 0,
                "title": f"{name}: no counter data for this period",
                "detail": f"For {period_label or 'the selected range'} not a single day of data. "
                          "The period ended long ago, so it is more likely that the counter "
                          "was not connected yet, than about a current malfunction.",
                "action": "The shop is excluded from conversion calculations for this period.",
            })
    partial = per_shop[(per_shop["missing"] > 0) & (per_shop["missing"] < per_shop["total"])]
    flaky = [(name, int(r["missing"]), int(r["total"]), r["missing"] / r["total"] * 100)
             for name, r in partial.iterrows()
             if r["missing"] / r["total"] * 100 >= INSIGHT_MISSING_DAYS_PCT]
    if len(flaky) >= 3:
        # Three or more — this is about the reliability of the counter system, not individual locations.
        worst = max(flaky, key=lambda x: x[3])
        out.append({
            "severity": "warning", "value": 0,
            "title": f"Counters are unstable: gaps at {len(flaky)} locations",
            "detail": "; ".join(f"{n} — {m} of {t} days ({p:.0f}%)" for n, m, t, p in flaky)
                      + ". Worst — " + worst[0] + ".",
            "action": "This is a question for the supplier as a whole, not for an individual shop: "
                      "find out why the devices regularly lose connection.",
        })
    else:
        for name, miss, total, pct in flaky:
            out.append({
                "severity": "warning", "value": 0,
                "title": f"{name}: the counter was silent for {miss} of {total} days",
                "detail": f"{pct:.0f}% of the period without data — the shop's indicators rely "
                          "on an incomplete picture.",
                "action": "Check the stability of the device's connection.",
            })

    # ── 2. Gap between shops ─────────────────────────────────────────
    b = by_shop.dropna(subset=["conversion_pct"]).sort_values("conversion_pct")
    if len(b) >= 3:
        worst_row, best_row = b.iloc[0], b.iloc[-1]
        median_conv = b["conversion_pct"].median()
        gap_money = (median_conv - worst_row["conversion_pct"]) / 100 \
            * worst_row["visitors"] * (worst_row["atv"] or 0)
        z = _prop_z_test(worst_row["checks"], worst_row["visitors"],
                         best_row["checks"], best_row["visitors"])
        if gap_money > 0 and z > 1.96:
            out.append({
                "severity": "opportunity", "value": float(gap_money),
                "title": f"{worst_row['shop_name']} lags behind the chain",
                "detail": f"Conversion {worst_row['conversion_pct']:.1f}% vs {median_conv:.1f}% "
                          f"median and {best_row['conversion_pct']:.1f}% at "
                          f"{best_row['shop_name']} (the difference is significant).",
                "action": f"Reaching the median would give ~{gap_money:,.0f} UAH for the period. "
                          "Compare display, schedule and assortment with the leader.",
            })

    out.sort(key=lambda x: (INSIGHT_SEVERITY_ORDER.get(x["severity"], 9), -x["value"]))
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  YEAR OVER YEAR, FORECAST, REPRICING IMPACT
# ─────────────────────────────────────────────────────────────────────────────

YOY_MIN_MATCHED_DAYS = 14   # fewer — the comparison is unreliable, shown as "not enough days"


def traffic_yoy(curr_merged: pd.DataFrame, curr_health: pd.DataFrame,
                prev_merged: pd.DataFrame, prev_health: pd.DataFrame) -> pd.DataFrame:
    """Traffic of the current period vs the same period a year ago, by shop.

    MATCHING PRINCIPLE: only days where the counter is 'ok' IN BOTH periods at the
    same time are counted. If last year the counter was silent for 12 of 30 days and
    this year for 3 of 30, comparing sums over different numbers of days would be
    unfair (fewer days → a smaller sum, which would look like "traffic fell", although
    only data completeness fell). Instead, for each (shop, calendar day) pair the
    status is checked in both periods and only days that are 'ok' on both sides are kept.

    Days are matched by a shift of EXACTLY 1 YEAR (29 February → 28 February) —
    a calendar date match, not a weekday alignment.

    Shops whose counter was not connected yet last year naturally get 0 matched
    days and go into "not enough data" rather than a false "traffic grew from zero".
    """
    cols = ["shop_name", "visitors_curr", "visitors_prev", "delta_pct",
            "matched_days", "conversion_curr_pct", "conversion_prev_pct"]
    if curr_merged.empty or prev_merged.empty:
        return pd.DataFrame(columns=cols)

    def _daily_ok(merged_df, health_df):
        ok = health_df[health_df["status"] == "ok"][["shop_id", "date"]].copy()
        if ok.empty:
            return pd.DataFrame(columns=["shop_id", "shop_name", "date", "visitors", "checks"])
        ok["date"] = pd.to_datetime(ok["date"])
        d = merged_df.copy()
        d["date"] = pd.to_datetime(d["date"])
        for c in ("visitors", "checks"):
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
        d = d.merge(ok, on=["shop_id", "date"], how="inner")
        return d.groupby(["shop_id", "shop_name", "date"], as_index=False).agg(
            visitors=("visitors", "sum"), checks=("checks", "sum")
        )

    c = _daily_ok(curr_merged, curr_health)
    p = _daily_ok(prev_merged, prev_health)
    if c.empty or p.empty:
        return pd.DataFrame(columns=cols)

    # Shift last year's dates by +1 year (handling 29.02) to match
    # them with the current calendar dates.
    def _plus_one_year(ts: pd.Timestamp) -> pd.Timestamp:
        try:
            return ts.replace(year=ts.year + 1)
        except ValueError:
            return ts.replace(month=2, day=28, year=ts.year + 1)

    p = p.copy()
    p["date_aligned"] = p["date"].apply(_plus_one_year)

    matched = c.merge(
        p[["shop_id", "date_aligned", "visitors", "checks"]].rename(
            columns={"date_aligned": "date", "visitors": "visitors_prev", "checks": "checks_prev"}
        ),
        on=["shop_id", "date"], how="inner",
    )
    if matched.empty:
        return pd.DataFrame(columns=cols)

    agg = matched.groupby("shop_name", as_index=False).agg(
        visitors_curr=("visitors", "sum"), checks_curr=("checks", "sum"),
        visitors_prev=("visitors_prev", "sum"), checks_prev=("checks_prev", "sum"),
        matched_days=("date", "nunique"),
    )
    agg["delta_pct"] = np.where(
        agg["visitors_prev"] > 0,
        (agg["visitors_curr"] - agg["visitors_prev"]) / agg["visitors_prev"] * 100,
        np.nan,
    )
    agg["conversion_curr_pct"] = np.where(agg["visitors_curr"] > 0,
                                          agg["checks_curr"] / agg["visitors_curr"] * 100, np.nan)
    agg["conversion_prev_pct"] = np.where(agg["visitors_prev"] > 0,
                                          agg["checks_prev"] / agg["visitors_prev"] * 100, np.nan)
    return agg[cols].sort_values("matched_days", ascending=False).reset_index(drop=True)


def forecast_traffic_next_week(merged_df: pd.DataFrame, health_df: pd.DataFrame,
                               start_date=None, lookback_days: int = 56) -> pd.DataFrame:
    """Traffic forecast 7 days ahead: average traffic for the same weekday
    over the last lookback_days 'ok' days, separately per shop.

    This is not a time series or an ML model, but the simplest seasonal baseline —
    "how many usually come on a Saturday" — on purpose: with the available history
    depth (not every shop has a year+ of live counter data) a more complex model would
    give false precision. Each row carries n_obs — how many times this weekday was
    actually observed in the window; with n_obs < 3 the forecast is flagged unreliable.
    """
    cols = ["shop_name", "date", "weekday", "forecast_visitors", "n_obs", "reliable"]
    if merged_df.empty:
        return pd.DataFrame(columns=cols)

    ok = health_df[health_df["status"] == "ok"][["shop_id", "date"]].copy()
    if ok.empty:
        return pd.DataFrame(columns=cols)
    ok["date"] = pd.to_datetime(ok["date"])

    d = merged_df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["visitors"] = pd.to_numeric(d["visitors"], errors="coerce").fillna(0)
    d = d.merge(ok, on=["shop_id", "date"], how="inner")
    daily = d.groupby(["shop_id", "shop_name", "date"], as_index=False)["visitors"].sum()
    if daily.empty:
        return pd.DataFrame(columns=cols)

    anchor = pd.Timestamp(start_date) if start_date else daily["date"].max() + pd.Timedelta(days=1)
    cutoff = anchor - pd.Timedelta(days=lookback_days)
    recent = daily[(daily["date"] >= cutoff) & (daily["date"] < anchor)].copy()
    if recent.empty:
        return pd.DataFrame(columns=cols)
    recent["weekday"] = recent["date"].dt.weekday

    stats = recent.groupby(["shop_name", "weekday"]).agg(
        forecast_visitors=("visitors", "mean"), n_obs=("date", "nunique")
    ).reset_index()

    future_dates = [anchor + pd.Timedelta(days=i) for i in range(7)]
    rows = []
    for shop in stats["shop_name"].unique():
        sub = stats[stats["shop_name"] == shop].set_index("weekday")
        for dt in future_dates:
            wd = dt.weekday()
            if wd in sub.index:
                fv, n = sub.loc[wd, "forecast_visitors"], int(sub.loc[wd, "n_obs"])
            else:
                fv, n = np.nan, 0
            rows.append({
                "shop_name": shop, "date": dt, "weekday": WEEKDAY_NAMES_UA[wd],
                "forecast_visitors": round(fv, 0) if pd.notna(fv) else np.nan,
                "n_obs": n, "reliable": n >= 3,
            })
    return pd.DataFrame(rows, columns=cols)




# ─────────────────────────────────────────────────────────────────────────────
#  ITEMS PER VISITOR (IPV) AND THE EFFECT OF MARKDOWNS ON BASKET DEPTH
# ─────────────────────────────────────────────────────────────────────────────
# Conversion only answers "how many people bought". It does not see how much
# each took: 5 checks of 2 items and 5 checks of 1 item give the same
# conversion with results that differ by a factor of two.
#
# So the key quantity here is ITEMS PER VISITOR:
#     IPV = items / visitors = conversion × items_per_check
# Splitting into two factors shows directly WHAT changed:
#   • conversion grew, basket the same   → the discount brought NEW buyers;
#   • conversion the same, basket deeper → the same people BUY MORE;
#   • both                               → both.

MARKDOWN_MIN_ITEMS = 30      # fewer items in a group — not enough statistics
MARKDOWN_MIN_DAYS = 5        # fewer days in a group — nothing to compare with


def _log_rate_z(c1: float, e1: float, c2: float, e2: float) -> float:
    """Significance of the difference of two intensities (events per unit of exposure).

    Conversion is a proportion, and a z-test of proportions works for it (_prop_z_test). But
    "items per visitor" is an intensity: the numerator is not bounded by the
    denominator (one person can take 3 things), so a proportion test is
    incorrect here. The log of the intensity ratio with a Poisson error is used:
    SE(log(r1/r2)) = sqrt(1/c1 + 1/c2).
    """
    if c1 <= 0 or c2 <= 0 or e1 <= 0 or e2 <= 0:
        return 0.0
    r1, r2 = c1 / e1, c2 / e2
    if r1 <= 0 or r2 <= 0:
        return 0.0
    se = math.sqrt(1.0 / c1 + 1.0 / c2)
    return abs(math.log(r1 / r2)) / se if se > 0 else 0.0




def _markdown_shadow_days(reprices_raw_df: pd.DataFrame, followup_days: int,
                          by_category: bool = False):
    """{(shop_id[, category]): set(dates in the markdown shadow)}.

    The "shadow" is the markdown day itself and the following followup_days-1 days.
    """
    rp = reprices_raw_df[(reprices_raw_df["new_price"] < reprices_raw_df["old_price"])
                         & (reprices_raw_df["old_price"] > 0)].copy()
    if rp.empty or "shop_id" not in rp.columns:
        return {}
    rp["reprice_date"] = pd.to_datetime(rp["reprice_date"])
    if by_category:
        rp["category"] = _db_category_from_name(rp["product_name"])
        keys = ["shop_id", "category"]
    else:
        keys = ["shop_id"]

    shadow = {}
    for key, g in rp.groupby(keys):
        # groupby with a LIST of keys always returns a tuple, even when there is
        # one key: (14,) instead of 14. Normalise, otherwise a lookup by a scalar
        # shop_id silently found nothing and the analysis came out empty.
        if isinstance(key, tuple) and len(keys) == 1:
            key = key[0]
        elif isinstance(key, tuple):
            key = tuple(key)
        dates = set()
        for d in g["reprice_date"].unique():
            d = pd.Timestamp(d)
            for i in range(followup_days):
                dates.add(d + pd.Timedelta(days=i))
        shadow[key] = dates
    return shadow


def markdown_basket_effect(reprices_raw_df: pd.DataFrame, merged_df: pd.DataFrame,
                           health_df: pd.DataFrame, followup_days: int = 7) -> pd.DataFrame:
    """Markdown effect by shop in THREE metrics at once.

    Shows conversion, items per check and items per visitor on days "in the markdown
    shadow" against the other usable days. Putting the three numbers side by side answers
    the question "new buyers, or the same people buying more".

    A description of a coincidence in time, NOT proof of causality: discounts are often
    applied to a product that was already selling poorly.
    """
    cols = ["Shop", "conversion_markdown_pct", "conversion_regular_pct", "conv_diff_pp",
            "conv_significant", "items_per_check_markdown", "items_per_check_regular",
            "check_diff_pct", "check_significant", "IPV_markdown", "IPV_regular",
            "IPV_diff_pct", "IPV_significant", "days_markdown", "days_regular",
            "shadow_days_share_pct", "enough_data"]
    if reprices_raw_df.empty or merged_df.empty or health_df.empty:
        return pd.DataFrame(columns=cols)

    shadow = _markdown_shadow_days(reprices_raw_df, followup_days)
    if not shadow:
        return pd.DataFrame(columns=cols)

    ok = health_df[health_df["status"] == "ok"][["shop_id", "shop_name", "date"]].copy()
    ok["date"] = pd.to_datetime(ok["date"])
    d = merged_df.copy()
    d["date"] = pd.to_datetime(d["date"])
    for c in ("visitors", "checks", "items"):
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    daily = d.groupby(["shop_id", "date"], as_index=False).agg(
        visitors=("visitors", "sum"), checks=("checks", "sum"), items=("items", "sum"))
    daily = daily.merge(ok, on=["shop_id", "date"], how="inner")
    if daily.empty:
        return pd.DataFrame(columns=cols)

    daily["shadow"] = [d_ in shadow.get(s, ()) for s, d_ in
                       zip(daily["shop_id"], daily["date"])]

    rows = []
    for shop, g in daily.groupby("shop_name"):
        mk, base = g[g["shadow"]], g[~g["shadow"]]
        if mk.empty or base.empty:
            continue
        v1, c1, i1 = mk["visitors"].sum(), mk["checks"].sum(), mk["items"].sum()
        v2, c2, i2 = base["visitors"].sum(), base["checks"].sum(), base["items"].sum()
        if v1 <= 0 or v2 <= 0 or c1 <= 0 or c2 <= 0:
            continue
        enough = (min(i1, i2) >= MARKDOWN_MIN_ITEMS
                  and min(mk["date"].nunique(), base["date"].nunique()) >= MARKDOWN_MIN_DAYS)
        conv1, conv2 = c1 / v1 * 100, c2 / v2 * 100
        upv1, upv2 = i1 / c1, i2 / c2
        ipv1, ipv2 = i1 / v1, i2 / v2
        rows.append({
            "Shop": shop,
            "conversion_markdown_pct": round(conv1, 1), "conversion_regular_pct": round(conv2, 1),
            "conv_diff_pp": round(conv1 - conv2, 1),
            "conv_significant": bool(enough and _prop_z_test(c1, v1, c2, v2) > 1.96),
            "items_per_check_markdown": round(upv1, 2), "items_per_check_regular": round(upv2, 2),
            "check_diff_pct": round((upv1 / upv2 - 1) * 100, 1) if upv2 else np.nan,
            "check_significant": bool(enough and _log_rate_z(i1, c1, i2, c2) > 1.96),
            "IPV_markdown": round(ipv1, 3), "IPV_regular": round(ipv2, 3),
            "IPV_diff_pct": round((ipv1 / ipv2 - 1) * 100, 1) if ipv2 else np.nan,
            "IPV_significant": bool(enough and _log_rate_z(i1, v1, i2, v2) > 1.96),
            "days_markdown": mk["date"].nunique(), "days_regular": base["date"].nunique(),
            # Markdowns happen almost every day, so few "regular" days remain.
            # When the shadow share is high, the comparison base is thin and may be
            # systematically different (e.g. only the start of the season) — this is visible here.
            "shadow_days_share_pct": round(
                mk["date"].nunique() / (mk["date"].nunique() + base["date"].nunique()) * 100, 0),
            "enough_data": bool(enough),
        })
    return pd.DataFrame(rows, columns=cols).sort_values(
        "IPV_diff_pct", ascending=False, na_position="last").reset_index(drop=True)


def markdown_effect_by_category(reprices_raw_df: pd.DataFrame, cat_df: pd.DataFrame,
                                merged_df: pd.DataFrame, health_df: pd.DataFrame,
                                followup_days: int = 7) -> pd.DataFrame:
    """The same analysis broken down by product CATEGORY.

    The "markdown shadow" here is specific to each category: a T-shirt markdown puts
    "in the shadow" only T-shirts of the same shop, not the whole assortment.
    The denominator is the shop's visitors (shared by all categories), so
    items_per_visitor reads as "this many units of this category
    per shop visitor".

    Categories with too little data (< MARKDOWN_MIN_ITEMS items in one of the
    groups or < MARKDOWN_MIN_DAYS days) are NOT silently dropped — they
    are returned with enough_data=False so that the UI says so explicitly.
    """
    cols = ["Category", "IPV_markdown", "IPV_regular", "IPV_diff_pct", "IPV_significant",
            "items_per_check_markdown", "items_per_check_regular", "check_diff_pct",
            "items_markdown", "items_regular", "days_markdown", "days_regular", "enough_data"]
    if reprices_raw_df.empty or cat_df.empty or health_df.empty:
        return pd.DataFrame(columns=cols)

    shadow = _markdown_shadow_days(reprices_raw_df, followup_days, by_category=True)
    if not shadow:
        return pd.DataFrame(columns=cols)

    ok = health_df[health_df["status"] == "ok"][["shop_id", "date"]].copy()
    ok["date"] = pd.to_datetime(ok["date"])

    # Shop visitors per day — a shared denominator for all categories.
    v = merged_df.copy()
    v["date"] = pd.to_datetime(v["date"])
    v["visitors"] = pd.to_numeric(v["visitors"], errors="coerce").fillna(0)
    vis = v.groupby(["shop_id", "date"], as_index=False)["visitors"].sum()
    vis = vis.merge(ok, on=["shop_id", "date"], how="inner")
    if vis.empty:
        return pd.DataFrame(columns=cols)

    c = cat_df.copy()
    c["date"] = pd.to_datetime(c["date"])
    for col in ("checks", "items"):
        c[col] = pd.to_numeric(c[col], errors="coerce").fillna(0)
    c = c.merge(vis, on=["shop_id", "date"], how="inner")
    if c.empty:
        return pd.DataFrame(columns=cols)

    c["shadow"] = [d_ in shadow.get((s, cat), ()) for s, cat, d_ in
                   zip(c["shop_id"], c["category"], c["date"])]

    rows = []
    for cat, g in c.groupby("category"):
        mk, base = g[g["shadow"]], g[~g["shadow"]]
        if mk.empty or base.empty:
            continue
        # Denominator — shop visitors on the same days as the category items.
        v1 = mk.drop_duplicates(["shop_id", "date"])["visitors"].sum()
        v2 = base.drop_duplicates(["shop_id", "date"])["visitors"].sum()
        i1, i2 = mk["items"].sum(), base["items"].sum()
        c1, c2 = mk["checks"].sum(), base["checks"].sum()
        if v1 <= 0 or v2 <= 0:
            continue
        enough = (min(i1, i2) >= MARKDOWN_MIN_ITEMS
                  and min(mk["date"].nunique(), base["date"].nunique()) >= MARKDOWN_MIN_DAYS)
        ipv1, ipv2 = i1 / v1, i2 / v2
        upv1 = i1 / c1 if c1 else np.nan
        upv2 = i2 / c2 if c2 else np.nan
        rows.append({
            "Category": cat,
            "IPV_markdown": round(ipv1, 4), "IPV_regular": round(ipv2, 4),
            "IPV_diff_pct": round((ipv1 / ipv2 - 1) * 100, 1) if ipv2 else np.nan,
            "IPV_significant": bool(enough and _log_rate_z(i1, v1, i2, v2) > 1.96),
            "items_per_check_markdown": round(upv1, 2) if pd.notna(upv1) else np.nan,
            "items_per_check_regular": round(upv2, 2) if pd.notna(upv2) else np.nan,
            "check_diff_pct": round((upv1 / upv2 - 1) * 100, 1)
                               if (pd.notna(upv1) and pd.notna(upv2) and upv2) else np.nan,
            "items_markdown": int(i1), "items_regular": int(i2),
            "days_markdown": mk["date"].nunique(), "days_regular": base["date"].nunique(),
            "enough_data": bool(enough),
        })
    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(rows, columns=cols)
    # First those with enough data, within that — by effect strength.
    return out.sort_values(["enough_data", "IPV_diff_pct"],
                           ascending=[False, False], na_position="last").reset_index(drop=True)


CATEGORY_ELASTICITY_MIN_DAYS = 12   # fewer points — the regression makes no sense


def category_traffic_elasticity(cat_df: pd.DataFrame, merged_df: pd.DataFrame,
                                health_df: pd.DataFrame, category: str) -> pd.DataFrame:
    """Sales elasticity of ONE category to shop traffic.

    Regression log(category items) ~ log(shop visitors) on daily data,
    separately per shop plus a "Chain" row over all shops together.

    How to read the coefficient:
      ≈1   — category sales grow proportionally to the flow: as many people came in,
             that many bought; the category "rides on traffic";
      <<1  — the flow barely converts into this category: demand for it does not
             depend on how many people are in the shop (a seasonal or destination
             product people come for on purpose);
      >1   — the category gains disproportionately from busy days (impulse purchase).

    R² shows whether there is a relationship at all: a coefficient with R² < 0.1 should
    not be read, so it is returned alongside and flagged.
    """
    cols = ["Shop", "elasticity", "R2", "days", "items", "reliable"]
    if cat_df.empty or merged_df.empty or health_df.empty:
        return pd.DataFrame(columns=cols)

    ok = health_df[health_df["status"] == "ok"][["shop_id", "date"]].copy()
    if ok.empty:
        return pd.DataFrame(columns=cols)
    ok["date"] = pd.to_datetime(ok["date"])

    v = merged_df.copy()
    v["date"] = pd.to_datetime(v["date"])
    v["visitors"] = pd.to_numeric(v["visitors"], errors="coerce").fillna(0)
    vis = v.groupby(["shop_id", "shop_name", "date"], as_index=False)["visitors"].sum()
    vis = vis.merge(ok, on=["shop_id", "date"], how="inner")

    c = cat_df[cat_df["category"] == category].copy()
    if c.empty:
        return pd.DataFrame(columns=cols)
    c["date"] = pd.to_datetime(c["date"])
    c["items"] = pd.to_numeric(c["items"], errors="coerce").fillna(0)
    c = c.groupby(["shop_id", "date"], as_index=False)["items"].sum()

    # LEFT join: days when the shop was open but the category did not sell are
    # true zeros, not missing data. Dropping them would mean looking only
    # at the good days and overstating the relationship.
    d = vis.merge(c, on=["shop_id", "date"], how="left")
    d["items"] = d["items"].fillna(0)

    def _fit(g, label):
        # The logarithm requires positive values; zeros are dropped exactly here, after
        # they have already influenced the day selection.
        gg = g[(g["visitors"] > 0) & (g["items"] > 0)]
        n = len(gg)
        items_total = int(g["items"].sum())
        if n < CATEGORY_ELASTICITY_MIN_DAYS or gg["visitors"].std() == 0:
            return {"Shop": label, "elasticity": np.nan, "R2": np.nan,
                    "days": n, "items": items_total, "reliable": False}
        x = np.log(gg["visitors"].values)
        y = np.log(gg["items"].values)
        slope, intercept = np.polyfit(x, y, 1)
        pred = slope * x + intercept
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot else np.nan
        return {"Shop": label, "elasticity": round(float(slope), 2),
                "R2": round(float(r2), 2) if pd.notna(r2) else np.nan,
                "days": n, "items": items_total,
                "reliable": bool(n >= CATEGORY_ELASTICITY_MIN_DAYS
                                and pd.notna(r2) and r2 >= 0.1)}

    rows = [_fit(g, shop) for shop, g in d.groupby("shop_name")]
    # Chain: first aggregate by day, so as not to mix shops of different size
    # into one point cloud — otherwise the slope would reflect the difference BETWEEN shops
    # rather than the reaction to traffic within a shop.
    net = d.groupby("date", as_index=False).agg(visitors=("visitors", "sum"),
                                                items=("items", "sum"))
    rows.append(_fit(net, "Chain (all shops)"))

    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["reliable", "items"], ascending=[False, False]).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
#  PRICE ELASTICITY AND MARKUP POLICY
# ─────────────────────────────────────────────────────────────────────────────
# Everything here works in MARKUPS (cost + N%), because that is how prices are set
# in the ERP. Margin (profit share of the price) is used only inside formulas.
#   markup k = (price − cost) / cost
#   margin m = (price − cost) / price
#   k = m / (1 − m)        m = k / (1 + k)

BRANCH_SHOP_IDS = [i for i in BRANCH_AGENT_IDS if i in SHOP_IDS]  # shops that live in the optional branch database
ELAST_MIN_CUT_PCT = 10.0                  # a markdown from 10% = "a discount for everyone"
ELAST_WINDOW = 21                         # days before/after repricing
ELAST_MIN_QTY = 3                         # min. sales in the "before" window
ELAST_MIN_CONTROL_QTY = 20                # min. sales in the control group
ELAST_MIN_WAVES = 5                       # min. meaningful waves per category


def pricing_category(names: pd.Series) -> pd.Series:
    """Category for price analysis; jeans are merged with trousers.

    The merge is not cosmetic: a drop in jeans sales can be the result of a
    classification change and stopped purchasing rather than demand, so on their
    own they would give a false elasticity.
    """
    from db import category_from_name
    return category_from_name(names).replace(
        {"jeans": "trousers & jeans", "trousers": "trousers & jeans"})


def build_markdown_waves(reprices_df: pd.DataFrame,
                         shop_ids: list | None = None) -> pd.DataFrame:
    """Markdown waves: (date, SKU) with prices before/after, weighted by stock.

    Source — repricing (oper_id=13), i.e. a price change in the CATALOGUE. That is exactly
    "a discount for everyone": personal card discounts live in the check
    (r_zakaz.suma_discount) and do not get here at all.
    """
    cols = ["date", "SKU", "category", "price_before", "price_after",
            "cost", "change_%", "tovar_ids", "shops"]
    if reprices_df.empty:
        return pd.DataFrame(columns=cols)
    from db import SHOP_IDS
    rp = reprices_df[(reprices_df["old_price"] > 0) & (reprices_df["new_price"] > 0)].copy()
    rp = rp[rp["shop_id"].isin(shop_ids if shop_ids is not None else SHOP_IDS)]
    if rp.empty:
        return pd.DataFrame(columns=cols)
    rp["change_%"] = (rp["new_price"] - rp["old_price"]) / rp["old_price"] * 100
    rp = rp[rp["change_%"] <= -ELAST_MIN_CUT_PCT]
    if rp.empty:
        return pd.DataFrame(columns=cols)
    rp["reprice_date"] = pd.to_datetime(rp["reprice_date"])
    rp["category"] = pricing_category(rp["product_name"])

    rows = []
    for (dt, code), g in rp.groupby(["reprice_date", "product_code"]):
        if str(code).startswith("NO_CODE"):
            continue
        w = g["quantity"].clip(lower=0)
        tot = w.sum()
        if tot > 0:
            old_p = float((g["old_price"] * w).sum() / tot)
            new_p = float((g["new_price"] * w).sum() / tot)
            cost = float((g["cost_price"] * w).sum() / tot)
        else:
            old_p, new_p = float(g["old_price"].mean()), float(g["new_price"].mean())
            cost = float(g["cost_price"].mean())
        if old_p <= 0 or new_p <= 0 or new_p >= old_p:
            continue
        rows.append({"date": dt, "SKU": code, "category": g["category"].mode().iloc[0],
                     "price_before": old_p, "price_after": new_p, "cost": cost,
                     "change_%": (new_p - old_p) / old_p * 100,
                     "tovar_ids": sorted(g["tovar_id"].unique().tolist()),
                     "shops": g["shop_id"].nunique()})
    waves = pd.DataFrame(rows, columns=cols)
    if waves.empty:
        return waves
    # Polluted window: another markdown of the same SKU nearby
    waves = waves.sort_values(["SKU", "date"])
    gap = (waves["date"] - waves.groupby("SKU")["date"].shift(1)).dt.days
    return waves[gap.isna() | (gap > ELAST_WINDOW)].reset_index(drop=True)


def category_price_elasticity(waves: pd.DataFrame, sales: pd.DataFrame,
                              tovar_cat: dict, shop_ids: list,
                              repriced_dates: dict | None = None) -> pd.DataFrame:
    """Elasticity by wave with a CONTROL GROUP (difference-in-differences).

    Why a control. A naive "sales after ÷ sales before" calculation gives
    POSITIVE elasticities (price lowered — sales fell), because markdowns hit products
    that had already stopped selling at the end of the season. Price and demand fall
    together, and the relationship comes out reversed. So the change in sales of a
    marked-down SKU is divided by the change in sales of THE SAME category over products
    whose price was not touched in this window:

        net_response = (after/before)_marked_down ÷ (after/before)_control
        Ed = ln(net_response) / ln(price_after / price_before)

    This substantially raises the share of economically meaningful observations
    (Ed < 0). Waves where the response stays reversed even with the control are NOT
    included in the average — taking their absolute value would pass off a
    seasonality artefact as price sensitivity.
    """
    cols = ["category", "SKU", "date", "price_change_%", "pcs_before", "pcs_after",
            "uplift_net", "Ed", "price_before", "price_after", "cost"]
    if waves.empty or sales.empty:
        return pd.DataFrame(columns=cols)

    s = sales[sales["shop_id"].isin(shop_ids)].copy()
    if s.empty:
        return pd.DataFrame(columns=cols)
    s["cat"] = s["tovar_id"].map(tovar_cat)
    by_tovar = {t: g for t, g in s.groupby("tovar_id")}
    by_cat = {c: g for c, g in s.groupby("cat")}
    last_date = s["date"].max()
    repriced_dates = repriced_dates or {}

    def _contaminated(tid, d):
        for x in repriced_dates.get(tid, ()):
            if abs((x - d).days) <= ELAST_WINDOW:
                return True
        return False

    out = []
    for _, w in waves.iterrows():
        d = w["date"]
        if d + timedelta(days=ELAST_WINDOW) > last_date:
            continue
        tids = set(w["tovar_ids"])
        parts = [by_tovar[t] for t in tids if t in by_tovar]
        if not parts:
            continue
        sub = pd.concat(parts)
        q_b = sub[(sub["date"] >= d - timedelta(days=ELAST_WINDOW)) & (sub["date"] < d)]["qty"].sum()
        q_a = sub[(sub["date"] > d) & (sub["date"] <= d + timedelta(days=ELAST_WINDOW))]["qty"].sum()
        if q_b < ELAST_MIN_QTY or q_a <= 0:
            continue

        cg = by_cat.get(w["category"])
        if cg is None:
            continue
        win = cg[(cg["date"] >= d - timedelta(days=ELAST_WINDOW)) &
                 (cg["date"] <= d + timedelta(days=ELAST_WINDOW))]
        win = win[~win["tovar_id"].isin(tids)]
        if win.empty:
            continue
        cand = [t for t in win["tovar_id"].unique() if not _contaminated(t, d)]
        if not cand:
            continue
        ctrl = win[win["tovar_id"].isin(cand)]
        c_b = ctrl[ctrl["date"] < d]["qty"].sum()
        c_a = ctrl[ctrl["date"] > d]["qty"].sum()
        if c_b < ELAST_MIN_CONTROL_QTY or c_a <= 0:
            continue

        net = (q_a / q_b) / (c_a / c_b)
        e = np.log(net) / np.log(w["price_after"] / w["price_before"])
        if not np.isfinite(e) or abs(e) > 10:
            continue
        out.append({"category": w["category"], "SKU": w["SKU"], "date": d,
                    "price_change_%": w["change_%"], "pcs_before": q_b, "pcs_after": q_a,
                    "uplift_net": net, "Ed": e, "price_before": w["price_before"],
                    "price_after": w["price_after"], "cost": w["cost"]})
    return pd.DataFrame(out, columns=cols)


def aggregate_elasticity(per_wave: pd.DataFrame) -> pd.DataFrame:
    """Rolls waves up to a category: median |Ed| over MEANINGFUL observations."""
    cols = ["Category", "waves_total", "waves_meaningful", "meaningful_share_%",
            "|Ed|", "reliable"]
    if per_wave.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for cat, g in per_wave.groupby("category"):
        neg = g[g["Ed"] < 0]
        rows.append({"Category": cat, "waves_total": len(g), "waves_meaningful": len(neg),
                     "meaningful_share_%": len(neg) / len(g) * 100,
                     "|Ed|": abs(neg["Ed"].median()) if len(neg) else np.nan,
                     "reliable": len(neg) >= ELAST_MIN_WAVES})
    return (pd.DataFrame(rows, columns=cols)
            .sort_values("|Ed|", ascending=False, na_position="last").reset_index(drop=True))


def marked_down_tovar_ids(reprices_df: pd.DataFrame,
                          min_cut_pct: float = ELAST_MIN_CUT_PCT) -> set:
    """tovar_ids that were marked down at least once by min_cut_pct or more."""
    if reprices_df.empty:
        return set()
    rp = reprices_df[(reprices_df["old_price"] > 0) & (reprices_df["new_price"] > 0)]
    if rp.empty:
        return set()
    cut = (rp["new_price"] - rp["old_price"]) / rp["old_price"] * 100
    return set(rp.loc[cut <= -min_cut_pct, "tovar_id"].unique())


def category_economics(sales_df: pd.DataFrame, min_qty: int = 20,
                       marked_down_ids: set | None = None,
                       ref_prices: pd.Series | None = None) -> pd.DataFrame:
    """Category economics: price, cost, MARKUPS, shares, profit.

    Distinguishes TWO markups because they answer different questions:

      initial — over products that were NOT marked down. This is effectively the markup
                built into the price list: "how much we put on top of cost".
      actual  — over all sales together. It is lower by exactly as much as
                the product was sold at a discount.

    Why separate them: a category can have a normal initial markup, yet most of it
    is sold marked down, so the actual markup is much lower. Without this split it
    looks like a "cheap category", although it is really a category with a normal
    price tag and very deep discounts — and the lever for it is completely different
    (mark down less, rather than change the price tag).
    """
    cols = ["Category", "pcs", "revenue", "profit", "price", "cost",
            "markup_%", "markup_initial_%", "marked_down_share_%",
            "revenue_share_%", "profit_share_%", "economics_ok"]
    if sales_df.empty:
        return pd.DataFrame(columns=cols)
    g = sales_df[(sales_df["cost_price"] > 0) & (sales_df["quantity"] > 0)].copy()
    if g.empty:
        return pd.DataFrame(columns=cols)
    g["cat"] = pricing_category(g["product_name"])
    md = marked_down_ids or set()
    g["_marked_down"] = g["tovar_id"].isin(md) if "tovar_id" in g.columns else False
    # Reference price (before markdowns) for the same units sold — see the explanation
    # of the "initial" markup below.
    g["_line_price"] = g["revenue"] / g["quantity"].replace(0, np.nan)
    if ref_prices is not None and len(ref_prices) and "tovar_id" in g.columns:
        _r = g["tovar_id"].map(ref_prices)
        g["_ref_price"] = np.maximum(_r.fillna(g["_line_price"]), g["_line_price"])
    else:
        g["_ref_price"] = g["_line_price"]
    rows = []
    for cat, x in g.groupby("cat"):
        q = x["quantity"].sum()
        if q < min_qty:
            continue
        rev = x["revenue"].sum()
        cost = (x["cost_price"] * x["quantity"]).sum()
        if cost <= 0 or rev <= 0:
            continue
        # Initial markup — over THE SAME units, but at the price they started
        # at (before markdowns). Using the markup of the subset of non-marked-down
        # products would compare two different baskets: if a shop marks down
        # high-margin items, the "initial" markup could come out LOWER than the
        # actual one. Now an inversion is impossible by construction.
        base = ((x["_ref_price"] * x["quantity"]).sum() / cost - 1) * 100
        rows.append({"Category": cat, "pcs": q, "revenue": rev, "profit": rev - cost,
                     "price": rev / q, "cost": cost / q,
                     "markup_%": (rev / cost - 1) * 100,
                     "markup_initial_%": base,
                     "marked_down_share_%": x.loc[x["_marked_down"], "quantity"].sum() / q * 100})
    e = pd.DataFrame(rows)
    if e.empty:
        return pd.DataFrame(columns=cols)
    e["revenue_share_%"] = e["revenue"] / e["revenue"].sum() * 100
    e["profit_share_%"] = e["profit"] / e["profit"].sum() * 100
    # Categories with broken economics (near-zero cost, absurd markup) cannot
    # be modelled: a category with a cost of 1 and a markup of tens of thousands
    # of percent would break the forecast total on its own.
    e["economics_ok"] = (e["cost"] >= 50) & (e["markup_%"].between(20, 400))
    return e[cols].sort_values("revenue", ascending=False).reset_index(drop=True)


def markup_profit_curve(econ_row: pd.Series, ed: float,
                        markups=(125, 150, 175, 200, 225, 250, 275, 300),
                        ed_multiplier: float = 1.0) -> pd.DataFrame:
    """Category profit and revenue at different markups.

    q_new = q × (price_new / price_old) ^ (−|Ed|)
    """
    rows = []
    for k in markups:
        p_new = econ_row["cost"] * (1 + k / 100)
        ratio = p_new / econ_row["price"]
        q = econ_row["pcs"] * ratio ** (-abs(ed) * ed_multiplier)
        rows.append({"markup_%": k, "price": p_new,
                     "price_change_%": (ratio - 1) * 100, "pcs": q,
                     "revenue": q * p_new,
                     "profit": q * (p_new - econ_row["cost"])})
    d = pd.DataFrame(rows)
    d["Δprofit_%"] = (d["profit"] / econ_row["profit"] - 1) * 100
    d["Δrevenue_%"] = (d["revenue"] / econ_row["revenue"] - 1) * 100
    return d


def optimal_markup(ed: float) -> float:
    """Optimal markup by the Lerner rule: k* = 1 / (|Ed| − 1).

    CAREFUL: the formula explodes near |Ed|=1 (at 1.05 it gives 2000%). So
    it cannot be used as a point — only as a direction, and the decision should be
    made using the profit curve, which is very flat near the optimum.
    """
    e = abs(ed)
    if not np.isfinite(e) or e <= 1.02:
        return np.nan
    return 1 / (e - 1) * 100


def markup_policy(econ: pd.DataFrame, elas: pd.DataFrame,
                  safe_cap_pct: float = 200.0) -> pd.DataFrame:
    """Decision for each category in MARKUPS.

    safe_cap_pct — a cap above which we do not recommend raising even if the
    formula allows it: the profit curve is flat there and the risk of error grows.
    """
    cols = ["Category", "revenue_share_%", "profit_share_%",
            "markup_initial_%", "markup_now_%", "marked_down_share_%",
            "|Ed|", "demand_type", "markup_theor_optimum_%", "markup_recommended_%",
            "price_change_%", "DECISION", "HOW TO ACT", "Ed_source", "waves"]
    if econ.empty:
        return pd.DataFrame(columns=cols)
    rel = elas[elas["reliable"] & elas["|Ed|"].notna()] if not elas.empty else pd.DataFrame()
    fallback = rel["|Ed|"].median() if len(rel) else np.nan

    m = econ.merge(elas[["Category", "|Ed|", "reliable", "waves_meaningful"]],
                   on="Category", how="left") if not elas.empty else econ.copy()
    if "reliable" not in m.columns:
        m["reliable"] = False
        m["|Ed|"] = np.nan
        m["waves_meaningful"] = np.nan
    own = m["reliable"].fillna(False)
    m["Ed_used"] = np.where(own, m["|Ed|"], fallback)
    m["Ed_source"] = np.where(own, "own estimate",
                               f"chain median {fallback:.2f}" if pd.notna(fallback) else "—")
    m["demand_type"] = np.where(m["Ed_used"] > 1.05, "elastic",
                        np.where(m["Ed_used"] < 0.95, "inelastic", "single"))
    m["markup_theor_optimum_%"] = m["Ed_used"].apply(optimal_markup)

    rec, decision = [], []
    for _, r in m.iterrows():
        cur, opt = r["markup_%"], r["markup_theor_optimum_%"]
        if pd.isna(r["Ed_used"]) or not r["economics_ok"]:
            rec.append(np.nan); decision.append("no data"); continue
        if pd.isna(opt):
            # |Ed| ≈ 1: demand barely reacts, the formula is undefined —
            # move carefully towards the cap, but no further.
            target = min(max(cur, safe_cap_pct), safe_cap_pct)
        else:
            target = min(opt, safe_cap_pct) if opt > cur else opt
        rec.append(target)
        d = target - cur
        decision.append("🔼 RAISE" if d > 7 else ("🔽 LOWER" if d < -7 else "⏸ keep"))
    m["markup_recommended_%"] = rec
    m["DECISION"] = decision

    # Which lever to pull. If the actual markup is much lower than the initial one —
    # the price tag is already high, and discounts eat it; then changing the price list is pointless,
    # the depth/coverage of markdowns should be reduced. And vice versa.
    lever = []
    for _, r in m.iterrows():
        gap = (r.get("markup_initial_%", np.nan) - r["markup_%"])
        share = r.get("marked_down_share_%", np.nan)
        if pd.isna(r["markup_recommended_%"]):
            lever.append("—")
        elif "keep" in r["DECISION"]:
            lever.append("change nothing")
        elif pd.notna(gap) and gap >= 25 and pd.notna(share) and share >= 30:
            lever.append("FEWER DISCOUNTS (price tag already high)")
        elif pd.notna(share) and share < 15:
            lever.append("price tag (almost no discounts)")
        else:
            lever.append("price tag + discount depth")
    m["HOW TO ACT"] = lever
    m["price_change_%"] = ((1 + m["markup_recommended_%"] / 100) /
                         (1 + m["markup_%"] / 100) - 1) * 100
    m = m.rename(columns={"waves_meaningful": "waves", "markup_%": "markup_now_%"})
    m["|Ed|"] = m["Ed_used"]
    for c in cols:
        if c not in m.columns:
            m[c] = np.nan
    return m[cols].sort_values("revenue_share_%", ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
#  SHOP SCORECARD (the "Shop indicators" tab)
#
#  Unlike the rest of the file, these functions are explicitly designed for EACH
#  shop's OWN period (not the shared sidebar period) — so each takes data already
#  loaded for that period and splits it into freq sub-periods itself.
# ─────────────────────────────────────────────────────────────────────────────

def _to_period_start(dt: pd.Series, freq: str) -> pd.Series:
    return pd.to_datetime(dt).dt.to_period(freq).dt.to_timestamp()


REPEAT_LOOKBACK_DAYS = 365


def repeat_customers_series(cards_df: pd.DataFrame, freq: str = "M",
                            period_from=None,
                            lookback_days: int = REPEAT_LOOKBACK_DAYS) -> pd.DataFrame:
    """Share of checks from repeat customers by shop and sub-period.

    "Repeat check" = this card had a PREVIOUS check in the same shop no earlier
    than lookback_days ago. The definition is deliberately NOT tied to a
    calendar window: a "≥2 checks within the sub-period" variant gave a number
    that depends on the chosen granularity (e.g. 20% monthly vs 40% for the whole
    period on the same data) and mechanically counted as "not repeat" a customer
    who bought on 31 January and 1 February.

    cards_df must contain history for lookback_days BEFORE period_from — otherwise
    the first sub-periods are understated because earlier purchases are simply not loaded.
    period_from cuts off the warm-up: sub-periods earlier than it are not returned.
    """
    cols = ["shop_name", "period", "checks", "identified_%", "repeat_%", "unique_customers"]
    if cards_df.empty:
        return pd.DataFrame(columns=cols)
    d = cards_df.copy()
    d["_dt"] = pd.to_datetime(d["date"])
    d["period"] = _to_period_start(d["_dt"], freq)

    ident_all = d[d["card_id"] > 0].sort_values("_dt")
    # Date of the previous purchase of the same card in the same shop.
    prev = ident_all.groupby(["shop_name", "card_id"])["_dt"].shift(1)
    ident_all = ident_all.assign(
        _repeat=prev.notna() & ((ident_all["_dt"] - prev).dt.days <= lookback_days)
    )

    if period_from is not None:
        cutoff = pd.Timestamp(period_from)
        d = d[d["_dt"] >= cutoff]
        ident_all = ident_all[ident_all["_dt"] >= cutoff]
        if d.empty:
            return pd.DataFrame(columns=cols)

    total = d.groupby(["shop_name", "period"]).size().rename("checks")
    ident_n = ident_all.groupby(["shop_name", "period"]).size().rename("_ident")
    rep_n = ident_all.groupby(["shop_name", "period"])["_repeat"].sum().rename("_rep")
    uniq = ident_all.groupby(["shop_name", "period"])["card_id"].nunique().rename("unique_customers")

    out = pd.concat([total, ident_n, rep_n, uniq], axis=1).reset_index()
    out["_ident"] = out["_ident"].fillna(0)
    out["_rep"] = out["_rep"].fillna(0)
    out["unique_customers"] = out["unique_customers"].fillna(0).astype(int)
    out["identified_%"] = np.where(out["checks"] > 0, out["_ident"] / out["checks"] * 100, np.nan)
    out["repeat_%"] = np.where(out["_ident"] > 0, out["_rep"] / out["_ident"] * 100, np.nan)
    return out[cols].sort_values(["shop_name", "period"])


def assortment_coverage_series(sales_df: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    """What share of the chain's assortment (unique SKUs) the shop sells, by period.

    The denominator (chain assortment) is calculated SEPARATELY for each sub-period —
    otherwise the depth of the summer assortment would be compared with a winter denominator.
    """
    cols = ["shop_name", "period", "SKUs", "chain_coverage_%", "pcs_per_sku"]
    if sales_df.empty:
        return pd.DataFrame(columns=cols)
    d = sales_df[sales_df["quantity"] > 0].copy()
    d["period"] = _to_period_start(d["sale_date"], freq)

    rows = []
    for per, gp in d.groupby("period"):
        net_codes = set(gp["product_code"].dropna())
        for shop, g in gp.groupby("shop_name"):
            codes = set(g["product_code"].dropna())
            rows.append({
                "shop_name": shop, "period": per,
                "SKUs": len(codes),
                "chain_coverage_%": len(codes) / len(net_codes) * 100 if net_codes else np.nan,
                "pcs_per_sku": g["quantity"].sum() / len(codes) if codes else np.nan,
            })
    return pd.DataFrame(rows, columns=cols).sort_values(["shop_name", "period"])


def reference_price_map(reprices_df: pd.DataFrame) -> pd.Series:
    """tovar_id → the highest price the product ever had in the price list (before markdowns).

    The maximum `old_price` over all repricing of the product is taken. That is the price
    it started from — the reference for "how much markup was given away in discounts".
    """
    if reprices_df.empty:
        return pd.Series(dtype=float)
    rp = reprices_df[(reprices_df["old_price"] > 0) & (reprices_df["new_price"] > 0)]
    if rp.empty:
        return pd.Series(dtype=float)
    return rp.groupby("tovar_id")["old_price"].max()


def price_discipline_series(sales_df: pd.DataFrame, ref_prices: pd.Series,
                            freq: str = "M", min_qty: int = 20) -> pd.DataFrame:
    """How much markup the shop gives away in discounts — THE SAME basket, two prices.

    before_markdowns — how much would have been earned if all these units had sold at the
                       price they started from (reference_price_map);
    actual           — how much was actually earned;
    lost_pp          — the difference, always ≥ 0 by construction.

    ⚠️ Why not "markup over non-marked-down products".
    That variant compared TWO DIFFERENT BASKETS: the markup of products that were never
    marked down with the markup of all sales. If a shop marks down exactly the high-margin
    items, the "actual" came out HIGHER than the "initial", and the chart showed
    negative losses — i.e. nonsense. Now both prices are taken over the same
    units sold, so a negative result is impossible.

    Sub-periods with fewer than min_qty units sold are skipped — on a small
    sample the markup jumps and the numbers mislead.
    """
    cols = ["shop_name", "period", "sold_at_discount_%",
            "markup_before_markdowns_%", "markup_actual_%", "lost_pp"]
    if sales_df.empty:
        return pd.DataFrame(columns=cols)
    d = sales_df[sales_df["quantity"] > 0].copy()
    d["period"] = _to_period_start(d["sale_date"], freq)

    d["_line_price"] = d["revenue"] / d["quantity"].replace(0, np.nan)
    ref = d["tovar_id"].map(ref_prices) if len(ref_prices) else pd.Series(np.nan, index=d.index)
    # The reference cannot be lower than the actual price of the row: if the product was never
    # marked down (or sold above the historical price list) — there are no "losses".
    d["_ref_price"] = np.maximum(ref.fillna(d["_line_price"]), d["_line_price"])

    rows = []
    for (shop, per), g in d.groupby(["shop_name", "period"]):
        q = g["quantity"].sum()
        if q < min_qty:
            continue
        cost = (g["cost_price"] * g["quantity"]).sum()
        if cost <= 0:
            continue
        rev_actual = g["revenue"].sum()
        rev_ref = (g["_ref_price"] * g["quantity"]).sum()
        mk_ref = (rev_ref / cost - 1) * 100
        mk_act = (rev_actual / cost - 1) * 100
        # "At a discount" — units that went cheaper than their reference (1% tolerance
        # for price rounding).
        disc_qty = g.loc[g["_line_price"] < g["_ref_price"] * 0.99, "quantity"].sum()
        rows.append({
            "shop_name": shop, "period": per,
            "sold_at_discount_%": disc_qty / q * 100,
            "markup_before_markdowns_%": mk_ref,
            "markup_actual_%": mk_act,
            "lost_pp": mk_ref - mk_act,
        })
    return pd.DataFrame(rows, columns=cols).sort_values(["shop_name", "period"])


def shop_stock_efficiency(sales_shop_df: pd.DataFrame, stock_df: pd.DataFrame,
                          shop_name: str, n_days: int,
                          sales_all_df: pd.DataFrame | None = None) -> dict | None:
    """GMROI and stock turnover of ONE shop for the selected period.

    Stock is a SNAPSHOT as of now (there is no stock history by date),
    so this is not a trend but a one-off card: profit for the selected period against
    the capital frozen in goods NOW.

    Cost is taken from the catalogue (stock_df['cost_price'] = t_tovar.price_in),
    and only where it is missing is the median from sales substituted — first chain-wide,
    then by shop. Deriving cost ONLY from sales is not possible: a product that did not
    sell in the period would remain without a price, and capital would be understated
    by a different factor in each shop — invalidating exactly the shop comparison
    the metric exists for.

    Also returns cost_coverage_% — what share of units on the shelf actually
    got a price. If it is noticeably below 100%, GMROI is overstated.

    n_days — the length of the selected period, but normalisation uses the ACTUAL
    data window of the shop (up to the last day with sales). This matters for
    locations whose data ends early (e.g. after a database split): dividing profit
    by the full calendar period would understate their GMROI for no reason.
    Returned as window_days — if it is shorter than the period, the data is incomplete.
    """
    st_shop = stock_df[stock_df["shop_name"] == shop_name]
    if st_shop.empty or sales_shop_df.empty or n_days <= 0:
        return None

    eff_days, last_sale = n_days, None
    if "sale_date" in sales_shop_df.columns:
        sd = pd.to_datetime(sales_shop_df["sale_date"])
        if sd.notna().any():
            last_sale = sd.max()
            eff_days = max(int((last_sale - sd.min()).days) + 1, 1)

    cost = pd.to_numeric(st_shop.get("cost_price"), errors="coerce") \
        if "cost_price" in st_shop.columns else pd.Series(np.nan, index=st_shop.index)
    cost = cost.where(cost > 0)
    for src in (sales_all_df, sales_shop_df):
        if cost.isna().any() and src is not None and not src.empty:
            med = src[src["cost_price"] > 0].groupby("tovar_id")["cost_price"].median()
            cost = cost.fillna(st_shop["tovar_id"].map(med))

    stock_qty = st_shop["stock"].sum()
    priced = cost.notna() & (cost > 0)
    capital = (st_shop.loc[priced, "stock"] * cost[priced]).sum()
    if not capital or pd.isna(capital) or capital <= 0:
        return None

    sold_qty = sales_shop_df["quantity"].sum()
    profit = sales_shop_df["gross_profit"].sum()
    days_of_supply = stock_qty / (sold_qty / eff_days) if sold_qty > 0 else np.nan
    turns_year = 365 / days_of_supply if pd.notna(days_of_supply) and days_of_supply > 0 else np.nan
    gmroi = (profit * 365 / eff_days) / capital
    return {
        "stock_pcs": stock_qty, "stock_value_uah": capital,
        "sold_pcs": sold_qty, "profit_period": profit,
        "days_of_supply": days_of_supply, "turns_per_year": turns_year, "GMROI": gmroi,
        "cost_coverage_%": st_shop.loc[priced, "stock"].sum() / stock_qty * 100
            if stock_qty > 0 else np.nan,
        "window_days": eff_days, "period_days": n_days,
        "last_sale": last_sale.date() if last_sale is not None else None,
    }


def shop_revenue_profit_series(sales_df: pd.DataFrame, shop_name: str, freq: str = "M") -> pd.DataFrame:
    """Revenue and gross profit of a shop by sub-period (document layer)."""
    cols = ["period", "revenue", "profit", "quantity", "margin_%"]
    d = sales_df[sales_df["shop_name"] == shop_name]
    if d.empty:
        return pd.DataFrame(columns=cols)
    d = d.copy()
    d["period"] = _to_period_start(d["sale_date"], freq)
    agg = d.groupby("period", as_index=False).agg(
        revenue=("revenue", "sum"), profit=("gross_profit", "sum"), quantity=("quantity", "sum"),
    )
    agg["margin_%"] = np.where(agg["revenue"] > 0, agg["profit"] / agg["revenue"] * 100, np.nan)
    return agg.sort_values("period")
