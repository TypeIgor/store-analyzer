# -*- coding: utf-8 -*-
"""Top/bottom products in a shop."""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import analytics as an
from views._shared import get_ctx, ACCENT, TEMPLATE, export_btns, provisional_note


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    date_from, date_to = ctx.date_from, ctx.date_to
    provisional_note(df)

    st.header("Top / Bottom by shop")

    if df.empty:
        st.info("No data for the selected period")
    else:
        all_shops_list = sorted(df["shop_name"].dropna().unique().tolist())
        all_cats_list  = sorted(df["category"].dropna().unique().tolist())

        tc1, tc2, tc3, tc4 = st.columns(4)
        t_shop    = tc1.selectbox("Shop", ["All"] + all_shops_list, key="tt_shop")
        t_metric  = tc2.radio("Metric", ["Revenue (UAH)", "Quantity (pcs)", "Profit (UAH)"],
                              key="tt_metric")
        t_n       = tc3.slider("Top N", 10, 50, 20, key="tt_n")
        t_cats    = tc4.multiselect("Category", all_cats_list, default=[], key="tt_cats",
                                    placeholder="All categories")

        metric_col = {"Revenue (UAH)": "revenue", "Quantity (pcs)": "quantity",
                      "Profit (UAH)": "profit"}[t_metric]

        def _render_top_bottom(shop_label: str, top_df: pd.DataFrame, bot_df: pd.DataFrame):
            cl, cr = st.columns(2)
            for col, data, icon, title, ascending in [
                (cl, top_df, "🏆", f"Top {t_n}", True),
                (cr, bot_df, "⚠", f"Bottom {t_n}", False),
            ]:
                with col:
                    st.subheader(f"{icon} {title} — {shop_label}")
                    if data.empty:
                        st.caption("No data")
                        continue
                    data_plot = data.copy()
                    data_plot["label"] = data_plot["name"].str[:35]
                    data_plot = data_plot.sort_values(metric_col, ascending=ascending)
                    bar_color = [ACCENT] * len(data_plot) if icon == "🏆" else ["#4a5568"] * len(data_plot)
                    fig = go.Figure(go.Bar(
                        x=data_plot[metric_col], y=data_plot["label"],
                        orientation="h", marker_color=bar_color,
                        hovertemplate="<b>%{y}</b><br>%{x:,.0f}<extra></extra>",
                    ))
                    fig.update_layout(template=TEMPLATE, xaxis_tickformat=",.0f",
                                      xaxis_title=t_metric, yaxis_title="",
                                      height=max(350, t_n * 26), margin=dict(l=0, r=0, t=10, b=0))
                    st.plotly_chart(fig, width="stretch")
                    if icon == "⚠":
                        st.caption("Bottom — products with the lowest sales among those sold at least once")
                    tbl = data[["product_code", "name", "category", "revenue", "quantity", "margin"]].copy()
                    tbl.columns = ["Code", "Name", "Category", "Revenue", "Quantity", "Margin %"]
                    st.dataframe(tbl.style.format({"Revenue": "{:,.0f}", "Quantity": "{:,.0f}", "Margin %": "{:.1f}"}),
                                 width="stretch", hide_index=True)

        if t_shop != "All":
            top_d, bot_d = an.shop_top_bottom(df, t_shop, t_n, t_metric, t_cats)
            _render_top_bottom(t_shop, top_d, bot_d)
            combined = pd.concat([top_d.assign(type="Top"), bot_d.assign(type="Bottom")])
            export_btns(combined, f"top_bottom_{t_shop}_{date_from}_{date_to}", key="tt")
        else:
            for shop_n in all_shops_list:
                top_d, bot_d = an.shop_top_bottom(df, shop_n, t_n, t_metric, t_cats)
                with st.expander(f"📍 {shop_n}", expanded=False):
                    _render_top_bottom(shop_n, top_d, bot_d)
            all_top = pd.concat([
                an.shop_top_bottom(df, s, t_n, t_metric, t_cats)[0].assign(shop=s, type="Top")
                for s in all_shops_list
            ])
            export_btns(all_top, f"top_all_shops_{date_from}_{date_to}", key="tt_all")
