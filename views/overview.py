# -*- coding: utf-8 -*-
"""Home — summary picture of the chain and automatic insights."""
import streamlit as st
import pandas as pd
import plotly.express as px
import db
import analytics as an
from views._shared import (get_ctx, ACCENT, TEMPLATE, delta_pct, export_btns,
                           fmt_pct, fmt_qty, fmt_uah, prev_period, provisional_note)


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    date_from, date_to = ctx.date_from, ctx.date_to
    provisional_note(df)
    selected_shops = ctx.selected_shops

    st.header("📊 Home")

    if df.empty:
        st.info("No data for the selected period")
    else:
        # ── Overview: metrics, charts, categories ──
        st.subheader("General overview")

        metrics = an.summary_metrics(df)

        pf, pt = prev_period(date_from, date_to)
        prev_metrics: dict = {}
        try:
            with st.spinner(""):
                df_prev = db.load_sales(str(pf), str(pt))
            if not df_prev.empty:
                if selected_shops:
                    df_prev = df_prev[df_prev["shop_name"].isin(selected_shops)]
                if not df_prev.empty:
                    prev_metrics = an.summary_metrics(df_prev)
        except Exception as _e:
            # Deltas are an optional enrichment, so don't crash the page — but
            # don't stay silent either: tell the user why they are missing.
            st.caption(f"◽ Comparison with the previous period is unavailable: {_e}")

        def d(key): return delta_pct(metrics[key], prev_metrics.get(key, 0)) if prev_metrics else None

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Revenue", fmt_uah(metrics["revenue"]), d("revenue"))
        c2.metric("Sold", fmt_qty(metrics["sales_count"]), d("sales_count"))
        c3.metric("Average unit price", fmt_uah(metrics["avg_item_price"]), d("avg_item_price"))
        c4.metric("Avg. daily takings", fmt_uah(metrics["avg_daily"]), d("avg_daily"))
        c5.metric("Gross profit", fmt_uah(metrics["gross_profit"]), d("gross_profit"))
        c6.metric("Margin", fmt_pct(metrics["margin"]))

        col_l, col_r = st.columns(2)

        with col_l:
            daily = an.revenue_by_day(df)
            fig = px.line(
                daily, x="sale_date", y="revenue",
                title="Revenue by day", template=TEMPLATE,
                color_discrete_sequence=[ACCENT],
                labels={"sale_date": "Date", "revenue": "Revenue (UAH)", "quantity": "Quantity (pcs)"},
            )
            fig.update_traces(
                hovertemplate="<b>%{x|%d.%m.%Y}</b><br>Revenue: %{y:,.0f} UAH<extra></extra>"
            )
            fig.update_layout(xaxis_title="", yaxis_title="UAH", yaxis_tickformat=",.0f")
            st.plotly_chart(fig, width="stretch")

        with col_r:
            by_shop = an.revenue_by_shop(df).sort_values("revenue")
            fig2 = px.bar(
                by_shop, x="revenue", y="shop_name", orientation="h",
                title="Revenue by shop", template=TEMPLATE,
                color_discrete_sequence=[ACCENT],
                labels={"revenue": "Revenue (UAH)", "shop_name": "Shop"},
            )
            fig2.update_traces(
                hovertemplate="<b>%{y}</b><br>%{x:,.0f} UAH<extra></extra>"
            )
            fig2.update_layout(xaxis_title="UAH", yaxis_title="", xaxis_tickformat=",.0f")
            st.plotly_chart(fig2, width="stretch")

        st.markdown("#### Revenue by category")
        by_cat = an.revenue_by_category(df)
        cat_disp = by_cat.copy()
        cat_disp.columns = ["Category", "Revenue (UAH)", "Quantity (pcs)", "Share %"]
        st.dataframe(
            cat_disp.style.format({
                "Revenue (UAH)": "{:,.0f}",
                "Quantity (pcs)": "{:,.0f}",
                "Share %": "{:.1f}",
            }),
            width="stretch", hide_index=True,
        )

        st.divider()

        # ── Summary: capital, leaders, insights ──
        st.subheader("📋 Summary — CEO dashboard")

        try:
            stock_exec  = db.load_warehouse_stock_with_cost()
            total_inv   = db.load_total_inventory_capital()
            abc_exec    = an.abc_analysis(df)
            xyz_exec    = an.xyz_analysis(df)
            summary     = an.executive_summary(df, abc_exec, xyz_exec, stock_exec,
                                               total_inventory_df=total_inv)

            if not summary:
                st.info("Not enough data for a summary.")
            else:
                # ── Assortment ──
                st.subheader("📦 Assortment")
                a1, a2, a3, a4 = st.columns(4)
                a1.metric("Group A products", summary["A_products"])
                a2.metric("AX (leaders with stable demand)", summary["AX_products"])
                a3.metric("Dead stock (90+ days without sales)", summary["dead_products"],
                          delta_color="inverse")
                a4.metric("Total capital (all locations)", fmt_uah(summary["inventory_capital"]))

                # The bare "AX" number explains nothing — show WHICH products
                # these are and what the letters mean.
                with st.expander("❓ What AX is and which products these are", expanded=False):
                    st.markdown(f"""
**AX = group A by ABC + group X by XYZ.** These are products that at the same time:

- **A** — bring the most money (top ~80% of revenue, ABC analysis);
- **X** — sell **steadily**, without sharp week-to-week jumps
  (coefficient of variation ≤ {an.XYZ_CV_X_MAX:.0f}%, XYZ analysis).

Practical meaning: this is the **backbone of the assortment**. Keep these items on
the shelf at all times and don't let them run out — demand for them is predictable,
so they are also the easiest to order. Replenishment should start with them.

Stability is calculated by week and only over the period when the product was actually
on sale (from the first to the last week with sales) — otherwise a new arrival
in the middle of the period would automatically look "unstable"
because of the zeros before its arrival.
                    """)

                    _ax = pd.DataFrame()
                    if not abc_exec.empty and not xyz_exec.empty:
                        _ax = (abc_exec[abc_exec["abc"] == "A"]
                               .merge(xyz_exec[xyz_exec["xyz"] == "X"][
                                   ["product_code", "cv_pct", "active_weeks", "mean_weekly_sales"]],
                                   on="product_code")
                               .sort_values("revenue", ascending=False))

                    if _ax.empty:
                        st.info(
                            "In this period no group A product has steady demand. "
                            "This is normal for a short period: to see stability, "
                            "you need at least several months — try widening the period "
                            'in the sidebar (e.g. "This year").'
                        )
                    else:
                        _ax_disp = _ax[["product_code", "product_name", "category", "revenue",
                                        "quantity", "mean_weekly_sales", "active_weeks",
                                        "cv_pct"]].copy()
                        _ax_disp.columns = ["Code", "Name", "Category", "Revenue (UAH)",
                                            "Sold (pcs)", "Pcs/week", "Weeks on sale",
                                            "Demand spread %"]
                        st.dataframe(
                            _ax_disp.style.format({
                                "Revenue (UAH)": "{:,.0f}", "Sold (pcs)": "{:,.0f}",
                                "Pcs/week": "{:.1f}", "Demand spread %": "{:.0f}",
                            }),
                            width="stretch", hide_index=True,
                        )
                        st.caption(
                            "\"Demand spread %\" — how much sales jump week to week. "
                            "The lower, the more predictable the product."
                        )
                        export_btns(_ax_disp, f"AX_products_{date_from}_{date_to}", key="ax_list")

                st.divider()

                # ── Capital by location ──
                st.subheader("🗺 Capital by location")
                if not total_inv.empty:
                    total_cap_all = total_inv["capital"].sum()
                    inv_disp = total_inv.copy()
                    inv_disp["Share %"] = (inv_disp["capital"] / total_cap_all * 100).map("{:.1f}%".format)
                    inv_disp["capital"]  = inv_disp["capital"].map("{:,.0f}".format)
                    inv_disp = inv_disp.rename(columns={
                        "location_name": "Location",
                        "items":       "Items",
                        "units":       "Units",
                        "capital":       "Capital (UAH)",
                    })[["Location", "Items", "Units", "Capital (UAH)", "Share %"]]
                    inv_disp["Items"] = inv_disp["Items"].astype(str)
                    inv_disp["Units"] = inv_disp["Units"].astype(str)
                    total_row = pd.DataFrame([{
                        "Location":       "TOTAL",
                        "Items":       "—",
                        "Units":       str(int(total_inv["units"].sum())),
                        "Capital (UAH)": f"{total_cap_all:,.0f}",
                        "Share %":      "100%",
                    }])
                    st.dataframe(
                        pd.concat([inv_disp, total_row], ignore_index=True),
                        hide_index=True, width="stretch",
                    )
                else:
                    st.info("Location data unavailable.")

                st.divider()

                # ── Leaders ──
                st.subheader("🏆 Leaders")
                l1, l2, l3 = st.columns(3)
                l1.metric("Top category", summary["top_category"])
                l2.metric("Top shop", summary["top_shop"])
                l3.metric("Top product", summary["top_product"][:40] + "…"
                          if len(str(summary["top_product"])) > 40 else summary["top_product"])

                st.divider()

                # ── Discounts and GMROI ──
                st.subheader("🏷 Discounts and efficiency")
                e1, e2 = st.columns(2)
                e1.metric("Average discount % of revenue", f"{summary['avg_discount_pct']:.1f}%")
                n_days_exec = summary.get("n_days", 0)
                e2.metric("GMROI (annual)",
                          f"{summary['gmroi_avg']:.2f}x",
                          help="Gross Margin Return On Inventory (annual). >1.0 = the stock pays for itself")
                st.caption(
                    f"GMROI calculated across all locations: warehouse + shops "
                    f"(annualised from {n_days_exec} days of sales)"
                )
                if n_days_exec < 30:
                    st.warning("⚠ The selected period is shorter than a month — GMROI may be inaccurate")

                split = an.discount_split(df)
                if split:
                    ds1, ds2 = st.columns(2)
                    ds1.metric(
                        "Card discounts (0–10%)",
                        fmt_uah(split["card_sum"]),
                        f"{split['card_pct_of_sum']:.0f}% of discount amount · {split['card_pct_of_txn']:.0f}% of transactions",
                    )
                    ds2.metric(
                        "Markdowns / manual discounts (10%+)",
                        fmt_uah(split["markdown_sum"]),
                        f"{split['markdown_pct_of_sum']:.0f}% of discount amount · {split['markdown_pct_of_txn']:.0f}% of transactions",
                    )
                    st.caption(
                        "Card discounts — automatic, from the loyalty programme (0–10%). "
                        "Markdowns — manual clearance of slow movers (>10%), a separate business phenomenon."
                    )

                st.divider()

                # ── Automatic insights ──
                st.subheader("💡 Automatic insights")

                if summary["dead_products"] > 20:
                    st.warning(
                        f"⚠ {summary['dead_products']} products have not sold for more than 90 days. "
                        f"Consider repricing or clearance."
                    )
                if summary["avg_discount_pct"] > 8:
                    st.warning(
                        f"⚠ Average discount level is {summary['avg_discount_pct']:.1f}% — "
                        f"above the recommended (5–8%). Check whether it is justified."
                    )
                if summary["gmroi_avg"] < 1.0 and summary["gmroi_avg"] > 0:
                    st.error(
                        f"🔴 Average GMROI = {summary['gmroi_avg']:.2f}x — the stock does not pay for itself. "
                        f"More profit comes from sales than is returned on the investment in stock."
                    )
                if summary["AX_products"] > 0:
                    st.success(
                        f"✅ {summary['AX_products']} products in group AX — stable leaders. "
                        f"Keep them permanently in stock."
                    )
                if summary["margin"] > 55:
                    st.success(f"✅ Margin {summary['margin']:.1f}% — an excellent result.")
                elif summary["margin"] < 40:
                    st.error(f"🔴 Margin {summary['margin']:.1f}% — below normal.")

        except Exception as _exec_err:
            import traceback as _tb
            st.error(f"Error: {_exec_err}")
            st.code(_tb.format_exc())
