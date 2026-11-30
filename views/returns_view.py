# -*- coding: utf-8 -*-
"""Returns analysis: amounts, by shop, by category, top products."""
import streamlit as st
import plotly.express as px
import analytics as an
from views._shared import TEMPLATE, export_btns, fmt_qty, fmt_uah, get_ctx, provisional_note


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    date_from, date_to = ctx.date_from, ctx.date_to
    provisional_note(df)
    st.subheader("↩ Returns analysis")

    if df.empty:
        st.info("No data for the selected period")
    else:
        ret_data = an.returns_analysis(df)

        if ret_data.get("empty"):
            st.info("No returns found for the selected period")
        else:
            # ── metrics ──
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Returned (UAH)",
                      fmt_uah(ret_data["return_revenue"]),
                      f"−{ret_data['return_rate']:.1f}% of sales",
                      delta_color="inverse")
            c2.metric("Returned (pcs)",
                      fmt_qty(ret_data["return_qty"]),
                      f"−{ret_data['return_qty_pct']:.1f}% of quantity",
                      delta_color="inverse")
            c3.metric("Gross sales", fmt_uah(ret_data["gross_revenue"]))
            c4.metric("Net sales",
                      fmt_uah(ret_data["gross_revenue"] - ret_data["return_revenue"]))

            # ── daily returns trend ──
            by_day = ret_data["by_day"]
            if not by_day.empty:
                fig_day = px.bar(
                    by_day, x="sale_date", y="returns_uah",
                    title="Returns by day (UAH)",
                    template=TEMPLATE,
                    color_discrete_sequence=["#e74c3c"],
                    labels={"sale_date": "Date", "returns_uah": "Returns amount (UAH)"},
                )
                fig_day.update_traces(
                    hovertemplate="<b>%{x|%d.%m.%Y}</b><br>%{y:,.0f} UAH<extra></extra>"
                )
                fig_day.update_layout(xaxis_title="", yaxis_title="UAH",
                                      yaxis_tickformat=",.0f")
                st.plotly_chart(fig_day, width="stretch")

            st.divider()
            col_l, col_r = st.columns(2)

            # ── by shop ──
            with col_l:
                st.markdown("#### By shop")
                by_shop_r = ret_data["by_shop"]
                if not by_shop_r.empty:
                    fig_shop = px.bar(
                        by_shop_r.sort_values("returns_uah"),
                        x="returns_uah", y="shop_name", orientation="h",
                        color="pct_uah",
                        color_continuous_scale="Reds",
                        title="Returns amount and % of sales",
                        template=TEMPLATE,
                        labels={
                            "returns_uah": "Returns (UAH)",
                            "shop_name": "",
                            "pct_uah": "% of sales",
                        },
                    )
                    fig_shop.update_traces(
                        hovertemplate="<b>%{y}</b><br>%{x:,.0f} UAH<extra></extra>"
                    )
                    fig_shop.update_layout(xaxis_tickformat=",.0f", yaxis_title="")
                    st.plotly_chart(fig_shop, width="stretch")

                    disp_shop = by_shop_r.copy()
                    disp_shop.columns = ["Shop", "Pcs", "UAH", "Items", "Sales UAH", "% of sales"]
                    st.dataframe(
                        disp_shop.style.format({
                            "Pcs": "{:.0f}", "UAH": "{:,.0f}",
                            "Sales UAH": "{:,.0f}", "% of sales": "{:.1f}%",
                        }),
                        width="stretch", hide_index=True,
                    )

            # ── by category ──
            with col_r:
                st.markdown("#### By category")
                by_cat_r = ret_data["by_category"]
                if not by_cat_r.empty:
                    fig_cat = px.bar(
                        by_cat_r.head(12).sort_values("returns_uah"),
                        x="returns_uah", y="category", orientation="h",
                        color="pct_uah",
                        color_continuous_scale="Reds",
                        title="Returns by category",
                        template=TEMPLATE,
                        labels={
                            "returns_uah": "Returns (UAH)",
                            "category": "",
                            "pct_uah": "% of sales",
                        },
                    )
                    fig_cat.update_layout(xaxis_tickformat=",.0f", yaxis_title="")
                    st.plotly_chart(fig_cat, width="stretch")

                    disp_cat = by_cat_r.copy()
                    disp_cat.columns = ["Category", "Pcs", "UAH", "Sales UAH", "% of sales"]
                    st.dataframe(
                        disp_cat.style.format({
                            "Pcs": "{:.0f}", "UAH": "{:,.0f}",
                            "Sales UAH": "{:,.0f}", "% of sales": "{:.1f}%",
                        }),
                        width="stretch", hide_index=True,
                    )

            # ── by product ──
            st.divider()
            st.markdown("#### Top products by returns")
            by_prod_r = ret_data["by_product"]
            if not by_prod_r.empty:
                top_n_ret = st.slider("Top N products", 10, 50, 20, key="ret_top_n")
                show_prod = by_prod_r.head(top_n_ret).copy()

                fig_prod = px.bar(
                    show_prod.sort_values("returns_uah"),
                    x="returns_uah", y="product_name", orientation="h",
                    color="pct_pcs",
                    color_continuous_scale="Reds",
                    title=f"Top {top_n_ret} products by returns amount",
                    template=TEMPLATE,
                    labels={
                        "returns_uah": "Returns (UAH)",
                        "product_name": "",
                        "pct_pcs": "% of sales (units)",
                    },
                    hover_data={"returns_pcs": ":,.0f", "pct_pcs": ":.1f"},
                )
                fig_prod.update_layout(
                    xaxis_tickformat=",.0f", yaxis_title="",
                    height=max(400, top_n_ret * 22),
                )
                st.plotly_chart(fig_prod, width="stretch")

                disp_prod = show_prod[[
                    "product_code", "product_name", "category",
                    "returns_pcs", "returns_uah", "sales_pcs", "pct_pcs",
                ]].copy()
                disp_prod.columns = ["Code", "Name", "Category",
                                     "Returned (pcs)", "Returned (UAH)",
                                     "Sold (pcs)", "% returns"]
                st.dataframe(
                    disp_prod.style.format({
                        "Returned (pcs)": "{:.0f}",
                        "Returned (UAH)": "{:,.0f}",
                        "Sold (pcs)": "{:.0f}",
                        "% returns": "{:.1f}%",
                    }),
                    width="stretch", hide_index=True,
                )
                export_btns(disp_prod, f"returns_{date_from}_{date_to}", key="ret")


    # ═══════════════════════════════════════════════════════════════════════════════
