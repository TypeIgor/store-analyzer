# -*- coding: utf-8 -*-
"""Basket statistics and cross-sell pairs."""
import streamlit as st
import pandas as pd
import plotly.express as px
import db
import analytics as an
from views._shared import get_ctx, ACCENT, TEMPLATE, export_btns


def render() -> None:
    ctx = get_ctx()

    tab_basket, tab_crosssell = st.tabs(["🛒 Basket", "🔗 Bought together"])

    # ── Basket ──
    with tab_basket:
        st.header("🛒 Basket statistics")

        basket_days = st.slider("Period (days)", 14, 180, 90, step=7, key="basket_days")

        basket_df = pd.DataFrame()
        try:
            with st.spinner("Loading basket data..."):
                basket_df = db.load_basket_stats(basket_days)
        except Exception as e:
            st.error(f"Could not load basket data: {e}")

        if basket_df.empty:
            st.info("No data for the selected period.")
        else:
            stats = an.basket_stats(basket_df)

            if not stats:
                st.info("Not enough data.")
            else:
                m1, m2 = st.columns(2)
                m1.metric("Avg. items per check (all shops)", f"{stats['avg_overall']:.2f}")
                m2.metric("Checks analysed", f"{stats['n_checks']:,}")

                st.divider()

                col_l, col_r = st.columns(2)
                with col_l:
                    st.subheader("By shop")
                    fig_shop = px.bar(
                        stats["by_shop"].sort_values("Avg. items per check"),
                        x="Avg. items per check", y="Shop", orientation="h",
                        title="Avg. items per check by shop",
                        template=TEMPLATE, color_discrete_sequence=[ACCENT],
                    )
                    fig_shop.update_traces(
                        hovertemplate="<b>%{y}</b><br>%{x:.2f} items<extra></extra>"
                    )
                    fig_shop.update_layout(yaxis_title="", margin=dict(l=0, r=0, t=40, b=0))
                    st.plotly_chart(fig_shop, width="stretch")
                    st.dataframe(stats["by_shop"], width="stretch", hide_index=True)

                with col_r:
                    st.subheader("By weekday")
                    fig_wd = px.bar(
                        stats["by_weekday"], x="Weekday", y="Avg. items per check",
                        title="Avg. items per check by weekday",
                        template=TEMPLATE, color_discrete_sequence=[ACCENT],
                    )
                    fig_wd.update_traces(
                        hovertemplate="<b>%{x}</b><br>%{y:.2f} items<extra></extra>"
                    )
                    fig_wd.update_layout(xaxis_title="", margin=dict(l=0, r=0, t=40, b=0))
                    st.plotly_chart(fig_wd, width="stretch")
                    st.dataframe(stats["by_weekday"], width="stretch", hide_index=True)

                st.divider()
                st.subheader("Distribution: items per check")
                fig_dist = px.bar(
                    stats["distribution"], x="Items per check", y="Share %",
                    title="Distribution of checks by number of items",
                    template=TEMPLATE, color_discrete_sequence=[ACCENT],
                    text=stats["distribution"]["Share %"].map(lambda v: f"{v:.1f}%"),
                )
                fig_dist.update_traces(textposition="outside")
                fig_dist.update_layout(yaxis_title="Share %", margin=dict(l=0, r=0, t=40, b=0))
                st.plotly_chart(fig_dist, width="stretch")

    # ── Cross-sell ──
    with tab_crosssell:
        st.header("🔗 Bought together (Cross-sell)")
        st.caption(
            "lift > 1 means the categories are bought together more often than if the choice of products "
            "in a check were random. This is the basis for bundles, in-store display, "
            "recommendations in online channels."
        )

        xc1, xc2 = st.columns(2)
        xsell_days = xc1.slider("Period (days)", 30, 365, 180, step=30, key="xsell_days")
        xsell_min = xc2.number_input(
            "Min. number of shared checks", min_value=5, value=20, step=5, key="xsell_min",
        )

        basket_cat_df = pd.DataFrame()
        try:
            with st.spinner("Loading baskets..."):
                basket_cat_df = db.load_basket_categories(xsell_days)
        except Exception as e:
            st.error(f"Could not load basket data: {e}")

        if basket_cat_df.empty:
            st.info("No data for the selected period.")
        else:
            pairs = an.cross_sell_pairs(basket_cat_df, min_together=int(xsell_min))

            if pairs.empty:
                st.info(
                    "No category pairs with enough shared checks — "
                    "try lowering the threshold or widening the period."
                )
            else:
                n_baskets = basket_cat_df["oid"].nunique()
                st.metric("Checks analysed", f"{n_baskets:,}")

                col_l, col_r = st.columns(2)

                with col_l:
                    st.subheader("Top pairs by lift")
                    top_lift = pairs.sort_values("Lift", ascending=False).head(15)
                    fig_lift = px.bar(
                        top_lift.assign(pair=top_lift["Category A"] + " + " + top_lift["Category B"])
                                .sort_values("Lift"),
                        x="Lift", y="pair", orientation="h",
                        title="Top 15 pairs by lift", template=TEMPLATE,
                        color_discrete_sequence=[ACCENT],
                        labels={"pair": "", "Lift": "Lift"},
                    )
                    fig_lift.update_layout(yaxis_title="", margin=dict(l=0, r=0, t=40, b=0))
                    st.plotly_chart(fig_lift, width="stretch")
                    st.dataframe(top_lift, width="stretch", hide_index=True)

                with col_r:
                    st.subheader("Top pairs by absolute frequency")
                    top_freq = pairs.sort_values("Combined", ascending=False).head(15)
                    fig_freq = px.bar(
                        top_freq.assign(pair=top_freq["Category A"] + " + " + top_freq["Category B"])
                                .sort_values("Combined"),
                        x="Combined", y="pair", orientation="h",
                        title="Top 15 pairs by number of shared checks", template=TEMPLATE,
                        color_discrete_sequence=["#4a5568"],
                        labels={"pair": "", "Combined": "Shared checks"},
                    )
                    fig_freq.update_layout(yaxis_title="", margin=dict(l=0, r=0, t=40, b=0))
                    st.plotly_chart(fig_freq, width="stretch")
                    st.dataframe(top_freq, width="stretch", hide_index=True)

                st.divider()
                export_btns(pairs, f"cross_sell_{xsell_days}d", key="xsell")
