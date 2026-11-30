# -*- coding: utf-8 -*-
"""Capital and turnover: frozen capital by ABC group, stock turnover, GMROI."""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import db
import analytics as an
from views._shared import get_ctx, TEMPLATE, export_btns, provisional_note


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    date_from, date_to = ctx.date_from, ctx.date_to
    provisional_note(df)

    st.header("💰 Capital and turnover")

    if df.empty:
        st.info("No data for the selected period")
        return

    abc_df_full = an.abc_analysis(df)

    # ── frozen capital in warehouses ──
    st.subheader("💰 Frozen capital in warehouses by ABC group")
    stock_capital = db.load_warehouse_stock_with_cost()
    if stock_capital.empty:
        st.info("Warehouse stock data unavailable.")
    else:
        capital_by_abc = an.warehouse_capital_by_abc(stock_capital, abc_df_full)
        capital_by_abc_loc = an.warehouse_capital_by_abc(
            stock_capital, abc_df_full, by_location=True
        )
        total_capital = stock_capital["capital"].sum()

        def _cap(grp):
            rows = capital_by_abc[capital_by_abc["abc"] == grp]
            return rows["capital"].sum() if not rows.empty else 0

        a_cap   = _cap("A")
        c_cap   = _cap("C")
        dead_cap = _cap("Not sold")

        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric("Total in warehouses", f"{total_capital:,.0f} UAH")
        cm2.metric("Group A (top products)", f"{a_cap:,.0f} UAH",
                   f"{a_cap/total_capital*100:.0f}% of warehouse" if total_capital else "")
        cm3.metric("Group C (laggards)", f"{c_cap:,.0f} UAH",
                   f"{c_cap/total_capital*100:.0f}% of warehouse" if total_capital else "")
        cm4.metric("Unsold", f"{dead_cap:,.0f} UAH",
                   f"{dead_cap/total_capital*100:.0f}% of warehouse" if total_capital else "",
                   delta_color="inverse")

        if "location_name" in stock_capital.columns:
            by_loc = stock_capital.groupby("location_name")["capital"].sum()
            _wh_names = list(db.WAREHOUSE_NAMES.values())
            for _col, _wh in zip(st.columns(max(len(_wh_names), 1)), _wh_names):
                _col.metric(_wh, f"{by_loc.get(_wh, 0):,.0f} UAH")

        if not capital_by_abc_loc.empty:
            cap_colors = {"A": "#27ae60", "B": "#f39c12", "C": "#7f8c8d",
                          "Not sold": "#e74c3c"}
            fig_cap = go.Figure()
            for _, crow in capital_by_abc_loc.iterrows():
                grp = crow["abc"]
                fig_cap.add_trace(go.Bar(
                    x=[crow["capital"]], y=[crow["location_name"]],
                    orientation="h",
                    name=f"Group {grp}",
                    marker_color=cap_colors.get(grp, "#555"),
                    text=f"{grp}: {crow['capital']:,.0f} UAH ({crow['share_%']:.0f}%)",
                    textposition="inside",
                    insidetextanchor="middle",
                    hovertemplate=(
                        f"<b>Group {grp}</b><br>"
                        f"Capital: {crow['capital']:,.0f} UAH<br>"
                        f"Share: {crow['share_%']:.1f}%<br>"
                        f"Items: {crow['items']}<br>"
                        f"Units: {crow['units']:.0f}<extra></extra>"
                    ),
                ))
            fig_cap.update_layout(
                barmode="stack", template=TEMPLATE,
                height=160, showlegend=True,
                legend=dict(orientation="h", y=-0.4),
                margin=dict(l=10, r=10, t=10, b=50),
                xaxis_title="Capital (UAH)", xaxis_tickformat=",.0f",
            )
            st.plotly_chart(fig_cap, width="stretch")

        disp_cap = capital_by_abc.rename(columns={
            "abc": "Group", "items": "Items",
            "units": "Units in warehouse",
            "capital": "Capital (UAH)", "share_%": "Share %",
        }).copy()
        disp_cap["Capital (UAH)"] = disp_cap["Capital (UAH)"].map("{:,.0f}".format)
        disp_cap["Share %"] = disp_cap["Share %"].map("{:.1f}%".format)
        st.dataframe(disp_cap, width="stretch", hide_index=True)

        if dead_cap > total_capital * 0.15:
            st.warning(
                f"⚠ {dead_cap/total_capital*100:.0f}% of warehouse capital "
                f"({dead_cap:,.0f} UAH) is frozen in products that did not sell "
                f"in the selected period. Consider reviewing the purchasing assortment."
            )
        if c_cap > a_cap:
            st.warning(
                f"⚠ Group C holds more frozen capital ({c_cap:,.0f} UAH) "
                f"than group A ({a_cap:,.0f} UAH). "
                f"Consider cutting purchases of laggards."
            )

    # ── stock turnover ──
    st.divider()
    st.subheader("📊 Inventory turnover")
    st.caption("How many times the product is fully sold through in the selected period")

    with st.expander("ℹ️ How this is calculated and what the statuses mean"):
        st.markdown("""
**Formulas** (per item — SKU, i.e. a specific size+colour — across the chain: warehouse + shops):
- **Sold (pcs)** = net sales for the period selected in the sidebar (sales minus returns)
- **Turnover** = sold / current stock. E.g. 3.00 = three times more was sold in the period than is in stock now
- **Days of supply** = how many days current stock will last at the period's average sales rate (stock / pcs-per-day, calendar days)

**Statuses** (by "Days of supply"):
- 🔴 **Critically low** — less than 7 days of supply, order immediately
- 🟡 **Low** — 7–30 days of supply
- 🟢 **Normal** — 30–90 days of supply
- ⚪ **Surplus** — more than 90 days of supply, capital is frozen
- ⚪ **Not sold** — no net sales in the period (not sold at all, or returns exceeded sales) — turnover is not calculated
        """)

    stock_all = pd.DataFrame()
    try:
        stock_all = db.load_stock_with_cost()
    except Exception as e:
        st.error(f"Error loading stock: {e}")

    try:
        if not stock_all.empty and not df.empty:
            turnover_df = an.inventory_turnover(stock_all, df)
            if not turnover_df.empty:
                status_filter = st.multiselect(
                    "Filter by status",
                    options=turnover_df["stock_status"].unique(),
                    default=turnover_df["stock_status"].unique(),
                    key="turnover_status_filter"
                )
                turnover_filtered = turnover_df[turnover_df["stock_status"].isin(status_filter)]

                if not turnover_filtered.empty:
                    st.caption(f"SKUs matching the filter: {len(turnover_filtered):,}".replace(",", " "))
                    turnover_disp = turnover_filtered[[
                        "product_code", "product_name", "stock_qty", "sold_qty", "turnover",
                        "days_of_supply", "stock_status"
                    ]].copy()
                    turnover_disp.columns = [
                        "SKU", "Name", "Stock (pcs)", "Sold (pcs)", "Turnover",
                        "Days of supply", "Status"
                    ]
                    st.dataframe(
                        turnover_disp.style.format(
                            {
                                "Stock (pcs)": "{:,.0f}",
                                "Sold (pcs)": "{:,.0f}",
                                "Turnover": "{:.2f}",
                                "Days of supply": "{:.0f}",
                            },
                            na_rep="—",
                        ),
                        width="stretch", height=500, hide_index=True,
                    )
                    export_btns(turnover_disp, f"turnover_{date_from}_{date_to}", key="turnover")
                else:
                    st.info("No data for the selected statuses")
            else:
                st.info("Not enough data to calculate turnover")
        else:
            st.info("Data unavailable")
    except Exception as e:
        st.error(f"Turnover calculation error: {e}")

    # ── GMROI ──
    st.divider()
    st.subheader("💵 GMROI — Gross Margin Return on Inventory Investment")
    st.caption("UAH of profit per 1 UAH of invested capital")

    with st.expander("ℹ️ How this is calculated and what the statuses mean"):
        st.markdown("""
**Formula** (per item — SKU — across the chain: warehouse + shops):
- **GMROI** = gross profit from sales of this item in the selected period / capital (cost × current stock quantity)
- E.g. GMROI = 2.0 means: every unit of currency frozen in this product's stock earned 2 units of gross profit over the period

**Statuses:**
- 🔴 **Loss** — GMROI ≤ 0 (returns exceeded sales, profit is negative)
- 🟠 **Weak** — 0–0.5: the product barely pays back the capital invested in it
- 🟡 **Normal** — 0.5–1.0
- 🟢 **Good** — 1.0–2.0
- ⭐ **Excellent** — above 2.0: every unit of stock value earned 2+ in profit
- ⚪ **Not sold** — no sales in the period: capital is frozen, GMROI is not calculated

⚠️ GMROI depends on the length of the selected period: over a year it is naturally higher than over a month. Compare products with each other **within the same period**, not against absolute thresholds.
        """)

    try:
        if not stock_all.empty and not df.empty:
            gmroi_df = an.gmroi_analysis(stock_all, df)
            if not gmroi_df.empty:
                gmroi_status_filter = st.multiselect(
                    "Filter by GMROI status",
                    options=gmroi_df["gmroi_status"].unique(),
                    default=gmroi_df["gmroi_status"].unique(),
                    key="gmroi_status_filter"
                )
                gmroi_filtered = gmroi_df[gmroi_df["gmroi_status"].isin(gmroi_status_filter)]

                if not gmroi_filtered.empty:
                    st.caption(f"SKUs matching the filter: {len(gmroi_filtered):,}".replace(",", " "))
                    gmroi_disp = gmroi_filtered[[
                        "product_code", "product_name", "category", "gross_profit", "capital",
                        "gmroi", "gmroi_status"
                    ]].copy()
                    gmroi_disp.columns = [
                        "SKU", "Name", "Category", "Profit (UAH)", "Capital (UAH)",
                        "GMROI", "Status"
                    ]
                    st.dataframe(
                        gmroi_disp.style.format({
                            "Profit (UAH)": "{:,.0f}",
                            "Capital (UAH)": "{:,.0f}",
                            "GMROI": "{:.2f}",
                        }),
                        width="stretch", height=500, hide_index=True,
                    )
                    export_btns(gmroi_disp, f"gmroi_{date_from}_{date_to}", key="gmroi")
                else:
                    st.info("No data for the selected GMROI statuses")
            else:
                st.info("Not enough data to calculate GMROI")
        else:
            st.info("Data unavailable")
    except Exception as e:
        st.error(f"GMROI calculation error: {e}")
