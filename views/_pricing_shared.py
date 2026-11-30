# -*- coding: utf-8 -*-
"""Single source of truth for price elasticity.

Historically the app had TWO elasticity calculations: a naive one
(reprice_effect → category_elasticity) on the "Repricing" tab and a
difference-in-differences one on "Pricing policy". They gave different numbers
for the same category, and the naive one was systematically wrong (markdowns
hit products that had already stopped selling, so price and demand fall
together and the relationship flips). Both pages now take elasticity FROM HERE.
"""
import streamlit as st
import pandas as pd
import db
import analytics as an


@st.cache_data(ttl=1800, show_spinner="Calculating elasticity…")
def elasticity_tables(date_from: str, date_to: str, shop_ids: tuple):
    """Returns (per_wave, aggregated) using the control-group method."""
    rp = db.load_reprices(date_from)
    sales = db.load_daily_sales_by_tovar_shop(date_from, date_to)
    cat = db.load_tovar_catalog().copy()
    cat["c"] = an.pricing_category(cat["name"])
    tmap = dict(zip(cat["tovar_id"], cat["c"]))
    waves = an.build_markdown_waves(rp)
    r2 = rp[(rp["old_price"] > 0) & (rp["new_price"] > 0)].copy()
    r2["_ch"] = (r2["new_price"] - r2["old_price"]) / r2["old_price"] * 100
    r2["_dt"] = pd.to_datetime(r2["reprice_date"])
    rdates = r2[r2["_ch"].abs() >= 5].groupby("tovar_id")["_dt"].apply(list).to_dict()
    per_wave = an.category_price_elasticity(waves, sales, tmap, list(shop_ids), rdates)
    aggregated = an.aggregate_elasticity(per_wave)
    return per_wave, aggregated
