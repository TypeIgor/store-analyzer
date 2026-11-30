# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
from datetime import date, timedelta
import db
import counters
from views._shared import Ctx, set_ctx
from views import (
    overview,
    shops,
    attributes,
    search,
    abc_view,
    capital,
    what_to_discount,
    shop_top,
    stock_forecast,
    transfers,
    conversion,
    customers,
    basket,
    returns_view,
    compare,
    pricing_policy,
    markdown_effect,
    shop_card,
    export_view,
)

st.set_page_config(
    page_title="Store Analyzer",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🏬 Store Analyzer")
    st.markdown("Sales analytics")
    st.divider()

    today = date.today()
    first_this_month = today.replace(day=1)
    first_last_month = (first_this_month - timedelta(days=1)).replace(day=1)
    last_last_month = first_this_month - timedelta(days=1)
    first_quarter = date(today.year, ((today.month - 1) // 3) * 3 + 1, 1)

    if "date_from" not in st.session_state:
        st.session_state["date_from"] = first_this_month
    if "date_to" not in st.session_state:
        st.session_state["date_to"] = today

    col1, col2 = st.columns(2)
    if col1.button("This month", width="stretch"):
        st.session_state["date_from"] = first_this_month
        st.session_state["date_to"] = today
    if col2.button("Last month", width="stretch"):
        st.session_state["date_from"] = first_last_month
        st.session_state["date_to"] = last_last_month
    col3, col4 = st.columns(2)
    if col3.button("This quarter", width="stretch"):
        st.session_state["date_from"] = first_quarter
        st.session_state["date_to"] = today
    if col4.button("This year", width="stretch"):
        st.session_state["date_from"] = date(today.year, 1, 1)
        st.session_state["date_to"] = today

    date_from = st.date_input("From", key="date_from")
    date_to = st.date_input("To", key="date_to")

    all_shop_names = [db.SHOP_NAMES[i] for i in db.SHOP_IDS]
    selected_shops = st.multiselect("Shops", all_shop_names, default=all_shop_names)

    st.divider()
    if st.button("🔄 Refresh data", width="stretch"):
        st.cache_data.clear()
        st.cache_resource.clear()
        db.clear_sales_cache()
        counters.clear_cache()
        st.rerun()
    st.caption("History is cached on disk; the button reloads everything from the database.")

# ── load data ─────────────────────────────────────────────────────────────────

df_raw = pd.DataFrame()
try:
    with st.spinner("Loading data..."):
        df_raw = db.load_sales(str(date_from), str(date_to))
except Exception as e:
    st.error(f"Could not connect to the database: {e}")

df = df_raw[df_raw["shop_name"].isin(selected_shops)].copy() if not df_raw.empty and selected_shops else df_raw.copy()

if not df.empty:
    all_cats = sorted(df["category"].dropna().unique())
    selected_cats = st.sidebar.multiselect("Categories", all_cats, default=all_cats)
    if selected_cats:
        df = df[df["category"].isin(selected_cats)]
else:
    st.sidebar.caption("Categories load after data is fetched")

# ── build context ─────────────────────────────────────────────────────────────

set_ctx(Ctx(
    df=df,
    df_raw=df_raw,
    date_from=date_from,
    date_to=date_to,
    selected_shops=selected_shops,
    today=today,
    first_this_month=first_this_month,
    first_last_month=first_last_month,
    last_last_month=last_last_month,
))

# ── navigation ────────────────────────────────────────────────────────────────

pages = {
    "📊 Overview": [
        st.Page(overview.render, title="Home", icon="📊", url_path="overview", default=True),
        st.Page(compare.render, title="Period comparison", icon="📅", url_path="compare"),
    ],
    "🏪 Shops": [
        st.Page(shops.render, title="Shop comparison", icon="🗺", url_path="shops"),
        st.Page(shop_card.render, title="Shop card", icon="🎯", url_path="shop-card"),
        st.Page(shop_top.render, title="Top products in shop", icon="🏆", url_path="shop-top"),
    ],
    "📦 Assortment": [
        st.Page(search.render, title="Product search", icon="🔍", url_path="search"),
        st.Page(abc_view.render, title="ABC analysis", icon="🔤", url_path="abc"),
        st.Page(attributes.render, title="Sizes and colours", icon="📐", url_path="attributes"),
    ],
    "🔮 Stock": [
        st.Page(stock_forecast.render, title="Forecast and stockouts", icon="🔮", url_path="stock"),
        st.Page(transfers.render, title="Transfers", icon="🔄", url_path="transfers"),
        st.Page(capital.render, title="Capital and turnover", icon="💰", url_path="capital"),
    ],
    "🏷 Prices": [
        st.Page(pricing_policy.render, title="Pricing policy", icon="🏷", url_path="pricing"),
        st.Page(markdown_effect.render, title="Markdown effect", icon="💹", url_path="markdowns"),
        st.Page(what_to_discount.render, title="What to mark down", icon="🔻", url_path="discount-what"),
    ],
    "👥 Customers & traffic": [
        st.Page(conversion.render, title="Conversions", icon="📈", url_path="conversion"),
        st.Page(customers.render, title="Customer profile", icon="👤", url_path="customers"),
        st.Page(basket.render, title="Basket & cross-sell", icon="🛒", url_path="basket"),
        st.Page(returns_view.render, title="Returns", icon="↩", url_path="returns"),
    ],
    "📤 Data": [
        st.Page(export_view.render, title="Export", icon="📤", url_path="export"),
    ],
}

st.navigation(pages).run()
