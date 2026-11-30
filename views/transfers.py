# -*- coding: utf-8 -*-
"""Recommendations for transferring products between shops."""
import streamlit as st
import plotly.graph_objects as go
import analytics as an
import db
from views._shared import ACCENT, TEMPLATE, export_btns, get_ctx


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    date_from, date_to = ctx.date_from, ctx.date_to
    st.header("Transfer recommendations")

    if df.empty:
        st.info("No data for the selected period")
    else:
        df_physical = df[~df["shop_name"].isin(db.ONLINE_SHOP_NAMES)].copy()
        if db.ONLINE_SHOP_NAMES:
            st.info("ℹ️ Online channels are excluded from transfer recommendations — "
                    "online sales cannot be compared with physical shops.")

        rc1, rc2, rc3, rc4 = st.columns(4)
        r_ratio  = rc1.slider("Minimum difference (times)", 1.5, 10.0, 2.0,
                              step=0.5, key="rec_ratio")
        r_only_a = rc2.checkbox("Group A only", value=True, key="rec_only_a")
        r_cats   = rc3.multiselect("Category", sorted(df_physical["category"].dropna().unique()),
                                   default=[], key="rec_cats", placeholder="All")
        r_from   = rc4.selectbox("Source shop",
                                 ["All"] + sorted(df_physical["shop_name"].dropna().unique()),
                                 key="rec_from")

        abc_rec = an.abc_analysis(df_physical)
        recs = an.transfer_recommendations(df_physical, abc_rec, r_ratio, r_only_a)

        if not recs.empty:
            if r_cats:
                recs = recs[recs["Category"].isin(r_cats)]
            if r_from != "All":
                recs = recs[recs["From shop"] == r_from]

        st.metric("Recommendations found", len(recs))

        if recs.empty:
            st.info("No recommendations for the current filters — try lowering the minimum difference")
        else:
            def _ratio_fmt(v):
                if v >= 10:  return f"🔴 {v:.1f}x"
                elif v >= 5: return f"🟡 {v:.1f}x"
                return f"🟢 {v:.1f}x"

            recs_disp = recs.copy()
            recs_disp["Difference (x)"] = recs_disp["Difference (x)"].apply(_ratio_fmt)
            recs_disp["Route"] = recs_disp["From shop"] + " → " + recs_disp["To shop"]

            display_cols = [
                "ABC", "Name", "Category", "Route",
                "Pcs (from)", "Pcs (to)",
                "Pcs/day (from)", "Pcs/day (to)",
                "Difference (x)",
            ]
            st.dataframe(
                recs_disp[display_cols],
                width="stretch", height=500, hide_index=True,
            )

            # expanders for top-5 rows
            st.subheader("Details — top 5")
            for i, row in recs.head(5).iterrows():
                ratio_icon = "🔴" if row["Difference (x)"] >= 10 else ("🟡" if row["Difference (x)"] >= 5 else "🟢")
                with st.expander(f"{ratio_icon} {row['Name'][:50]} — difference {row['Difference (x)']:.1f}x"):
                    st.markdown(f"""
    **Category:** {row['Category']} | **ABC:** {row['ABC']}

    | | From shop ({row['From shop']}) | To shop ({row['To shop']}) |
    |---|---|---|
    | **Total pcs** | {row['Pcs (from)']} | {row['Pcs (to)']} |
    | **Pcs/day** | {row['Pcs/day (from)']:.2f} | {row['Pcs/day (to)']:.2f} |
    | **Days with sales** | {row['Days (from)']} | {row['Days (to)']} |
    | **Revenue (UAH)** | {row['Revenue (from)']:,.0f} | {row['Revenue (to)']:,.0f} |

    > The product sells **{row['Difference (x)']:.1f}x** more actively in **{row['To shop']}** than in **{row['From shop']}**.
    """)

            # grouped bar chart of top 15 by pcs/day
            top15 = recs.head(15).copy()
            top15["label"] = top15["Name"].str[:25]
            fig_rec = go.Figure()
            fig_rec.add_trace(go.Bar(
                name="To shop (to)",
                x=top15["label"], y=top15["Pcs/day (to)"],
                marker_color=ACCENT,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Shop: " + top15["To shop"] + "<br>"
                    "Pcs/day: %{y:.2f}<extra></extra>"
                ),
            ))
            fig_rec.add_trace(go.Bar(
                name="From shop (from)",
                x=top15["label"], y=top15["Pcs/day (from)"],
                marker_color="#7f8c8d",
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Shop: " + top15["From shop"] + "<br>"
                    "Pcs/day: %{y:.2f}<extra></extra>"
                ),
            ))
            fig_rec.update_layout(
                barmode="group", template=TEMPLATE,
                xaxis_title="", yaxis_title="Pcs/day",
                title="Top 15 recommendations — units/day comparison between shops",
                xaxis_tickangle=-35,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_rec, width="stretch")

            st.info(
                "The algorithm compares average daily sales (pcs/day) of the same product across shops. "
                "Where pcs/day is much lower — there may be surplus stock to move. "
                "⚠ Check stock in the shipping system before moving goods."
            )
            export_btns(recs, f"transfers_{date_from}_{date_to}", key="rec")


    # ═══════════════════════════════════════════════════════════════════════════════
