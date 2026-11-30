# -*- coding: utf-8 -*-
"""Comparison matrix of shop indicators + reconciliation with the ERP's official report."""
import streamlit as st
import pandas as pd
import plotly.express as px
import db
import analytics as an
from views._shared import TEMPLATE, get_ctx, provisional_note


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    date_from, date_to = ctx.date_from, ctx.date_to
    provisional_note(df)
    selected_shops = ctx.selected_shops
    st.subheader("Shop analysis")

    if df.empty:
        st.info("No data for the selected period")
    else:
        shop_df = an.shop_matrix(df)
        total_rev = shop_df["revenue"].sum()
        shop_df["share"] = shop_df["revenue"] / total_rev * 100

        # summary table
        display = shop_df[["shop_name", "revenue", "share", "quantity",
                            "avg_item_price", "avg_daily", "gross_profit", "margin"]].copy()
        display.columns = ["Shop", "Revenue", "Share %", "Quantity (pcs)",
                           "Avg. price/pc", "Avg. day", "Profit", "Margin %"]

        total_qty = display["Quantity (pcs)"].sum()
        n_days_total = df["sale_date"].nunique()
        totals = pd.DataFrame([{
            "Shop": "TOTAL",
            "Revenue": display["Revenue"].sum(),
            "Share %": 100.0,
            "Quantity (pcs)": total_qty,
            "Avg. price/pc": display["Revenue"].sum() / total_qty if total_qty else 0,
            "Avg. day": display["Revenue"].sum() / n_days_total if n_days_total else 0,
            "Profit": display["Profit"].sum(),
            "Margin %": display["Profit"].sum() / display["Revenue"].sum() * 100
                        if display["Revenue"].sum() else 0,
        }])
        display_all = pd.concat([display, totals], ignore_index=True)
        st.dataframe(
            display_all.style.format({
                "Revenue": "{:,.0f}", "Quantity (pcs)": "{:,.0f}",
                "Avg. price/pc": "{:,.0f}", "Avg. day": "{:,.0f}",
                "Profit": "{:,.0f}", "Share %": "{:.1f}", "Margin %": "{:.1f}",
            }),
            width="stretch", hide_index=True,
        )

        # ── reconciliation with the ERP "Financial report" ──
        with st.expander("🧾 Reconciliation with the ERP financial report"):
            st.caption(
                'The ERP counts "Total income" as net sales PLUS write-offs '
                '(A write-off act goes as a separate line "Write-off <location>" and '
                "is counted as income). The table above shows net sales — "
                "the same revenue here, brought to the ERP methodology. "
                "Checked against printed reports: one month matched to the cent, the next — "
                "June — a 0.04% discrepancy."
            )
            try:
                erp_rev = db.load_erp_revenue(str(date_from), str(date_to))
                if selected_shops:
                    erp_rev = erp_rev[erp_rev["shop_name"].isin(
                        selected_shops + list(db.WAREHOUSE_NAMES.values())
                    )]
                if erp_rev.empty:
                    st.info("No data for the selected period")
                else:
                    erp_pz = erp_rev.rename(columns={
                        "shop_name": "Location", "sales": "Sales (net)",
                        "write-offs": "Write-offs", "erp_revenue": "Total income (ERP)",
                    })
                    pz_tot = pd.DataFrame([{
                        "Location": "TOTAL",
                        "Sales (net)": erp_pz["Sales (net)"].sum(),
                        "Write-offs": erp_pz["Write-offs"].sum(),
                        "Total income (ERP)": erp_pz["Total income (ERP)"].sum(),
                    }])
                    st.dataframe(
                        pd.concat([erp_pz, pz_tot], ignore_index=True).style.format({
                            "Sales (net)": "{:,.2f}", "Write-offs": "{:,.2f}",
                            "Total income (ERP)": "{:,.2f}",
                        }),
                        width="stretch", hide_index=True,
                    )
            except Exception as e:
                st.warning(f"Could not calculate the reconciliation: {e}")


        # bubble chart: x=revenue, y=quantity, size=margin
        # margin can be NaN (0/0) for a shop without sales in the period (e.g.
        # before it opened) — Plotly does not accept NaN in size.
        bubble_df = shop_df.copy()
        bubble_df["margin_size"] = bubble_df["margin"].fillna(0).clip(lower=0)
        fig_bubble = px.scatter(
            bubble_df, x="revenue", y="quantity",
            size="margin_size", size_max=60,
            color="shop_name",
            title="Shop matrix (size = margin %)",
            template=TEMPLATE,
            labels={
                "revenue": "Revenue (UAH)",
                "quantity": "Quantity (pcs)",
                "shop_name": "Shop",
                "margin": "Margin %",
            },
            hover_data={"avg_daily": ":,.0f", "margin": ":.1f"},
        )
        fig_bubble.update_layout(
            xaxis_title="Revenue (UAH)", yaxis_title="Quantity (pcs)",
            xaxis_tickformat=",.0f", yaxis_tickformat=",.0f",
        )
        st.plotly_chart(fig_bubble, width="stretch")


    # ═══════════════════════════════════════════════════════════════════════════════
