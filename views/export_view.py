# -*- coding: utf-8 -*-
"""Data export and AI snapshot."""
import streamlit as st
import pandas as pd
import db
import analytics as an
from views._shared import get_ctx, export_btns


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    date_from, date_to = ctx.date_from, ctx.date_to

    st.header("📤 Export")

    if df.empty:
        st.info("No data for the selected period — choose a date range in the sidebar")
    else:
        st.subheader("Data export")
        st.markdown(f"Current range: **{date_from}** — **{date_to}** · {len(df):,} rows")
        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Raw sales data")
            raw_export = df[[
                "sale_date", "shop_name", "product_code", "product_name",
                "category", "size", "quantity", "price", "revenue",
                "discount", "cost_price", "gross_profit",
            ]].copy()
            raw_export.columns = [
                "Date", "Shop", "Code", "Name", "Category", "Size",
                "Quantity", "Price", "Revenue", "Discount", "Cost", "Profit",
            ]
            st.caption(f"{len(raw_export):,} rows · all individual lines for the selected period")
            export_btns(raw_export, f"sales_{date_from}_{date_to}", key="exp_raw")

        with col2:
            st.markdown("#### Summary by shop")
            shop_mx = an.shop_matrix(df)
            shop_exp = shop_mx[["shop_name", "revenue", "quantity", "avg_item_price",
                                "avg_daily", "gross_profit", "margin"]].copy()
            shop_exp.columns = ["Shop", "Revenue", "Quantity",
                                "Avg. price/pc", "Avg. day", "Profit", "Margin %"]
            st.caption("Aggregated by shop for the selected period")
            export_btns(shop_exp, f"shops_{date_from}_{date_to}", key="exp_shops")

        st.divider()
        col3, col4 = st.columns(2)

        with col3:
            st.markdown("#### ABC analysis")
            abc_exp = an.abc_analysis(df)[[
                "product_code", "product_name", "category",
                "revenue", "quantity", "gross_profit", "margin", "cum_pct", "abc",
            ]].copy()
            abc_exp.columns = ["Code", "Name", "Category", "Revenue", "Quantity",
                                "Profit", "Margin %", "Cum. %", "Group"]
            st.caption("ABC classification of all products for the selected period")
            export_btns(abc_exp, f"abc_{date_from}_{date_to}", key="exp_abc")

        with col4:
            st.markdown("#### Top 200 products")
            top_exp = an.top_products(df, n=200, metric="revenue", group_by="product_code")[[
                "product_code", "product_name", "category",
                "revenue", "quantity", "gross_profit", "margin", "shops",
            ]].copy()
            top_exp.columns = ["Code", "Name", "Category", "Revenue",
                                "Quantity", "Profit", "Margin %", "Shops"]
            st.caption("Top 200 products by revenue")
            export_btns(top_exp, f"top_{date_from}_{date_to}", key="exp_top")

        st.divider()
        st.markdown("#### Sales by day")
        daily_exp = an.revenue_by_day(df).copy()
        daily_exp.columns = ["Date", "Revenue", "Quantity"]
        export_btns(daily_exp, f"daily_{date_from}_{date_to}", key="exp_daily")

        st.divider()

        st.subheader("🤖 AI export — snapshot for prompting")
        st.caption(
            "Builds a compact text snapshot of the current data (for the period selected in the sidebar) "
            "with a prompt template at the top of the file — download the .txt and paste it into a chat with an AI."
        )

        period_label = f"{date_from} — {date_to}"
        abc_snap = an.abc_analysis(df)
        try:
            stock_snap = db.load_warehouse_stock_with_cost()
        except Exception:
            stock_snap = pd.DataFrame()

        snapshot_text = an.build_ai_snapshot(df, stock_snap, abc_snap, period_label)
        snapshot_kb = len(snapshot_text.encode("utf-8")) / 1024

        st.metric("Snapshot size", f"{snapshot_kb:.1f} KB")
        st.markdown("**Preview:**")
        with st.container(height=400):
            st.code(snapshot_text, language=None)

        st.download_button(
            "📥 Download .txt for an AI prompt",
            snapshot_text.encode("utf-8"),
            f"store_ai_snapshot_{date_from}_{date_to}.txt",
            "text/plain",
            key="ai_snapshot_dl",
        )
