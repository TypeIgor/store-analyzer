# -*- coding: utf-8 -*-
"""ABC analysis of products: classification, Pareto curve, distribution by category."""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import analytics as an
from views._shared import get_ctx, ACCENT, TEMPLATE, fmt_uah, provisional_note


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    date_from, date_to = ctx.date_from, ctx.date_to
    provisional_note(df)

    st.header("🔤 ABC analysis")
    st.subheader("ABC analysis of products")
    st.caption(
        f"ABC calculated for: {date_from} — {date_to}. "
        f"When the date range changes, groups A/B/C are recalculated automatically."
    )

    if df.empty:
        st.info("No data for the selected period")
        return

    st.caption(
        "ABC is calculated strictly by product code (SKU) — all colours and sizes "
        "of one code are merged into one row. Narrow the selection below if needed."
    )
    fcol1, fcol2 = st.columns(2)
    color_options = sorted(
        {c for c in df["product_name"].apply(an.extract_color) if c != "—"}
    )
    size_options = sorted(df["size"].dropna().unique().tolist())
    sel_colors = fcol1.multiselect(
        "Colour (optional)", options=color_options, default=[], key="abc_color_filter"
    )
    sel_sizes = fcol2.multiselect(
        "Size (optional)", options=size_options, default=[], key="abc_size_filter"
    )

    abc_scope_df = df
    if sel_colors:
        abc_scope_df = abc_scope_df[
            abc_scope_df["product_name"].apply(an.extract_color).isin(sel_colors)
        ]
    if sel_sizes:
        abc_scope_df = abc_scope_df[abc_scope_df["size"].isin(sel_sizes)]

    if (sel_colors or sel_sizes) and abc_scope_df.empty:
        st.warning("No data for the selected filters — shown without filter.")
        abc_scope_df = df

    abc_df = an.abc_analysis(abc_scope_df)

    a_df = abc_df[abc_df["abc"] == "A"]
    b_df = abc_df[abc_df["abc"] == "B"]
    c_df = abc_df[abc_df["abc"] == "C"]
    total_rev = abc_df["revenue"].sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Group A", f"{len(a_df)} items",
              f"{a_df['revenue'].sum() / total_rev * 100:.0f}% of revenue")
    c2.metric("Group B", f"{len(b_df)} items",
              f"{b_df['revenue'].sum() / total_rev * 100:.0f}% of revenue")
    c3.metric("Group C", f"{len(c_df)} items",
              f"{c_df['revenue'].sum() / total_rev * 100:.0f}% of revenue")

    top_n_abc = min(50, len(abc_df))
    abc_top = abc_df.head(top_n_abc).sort_values("revenue")
    color_map = {"A": "#2ecc71", "B": "#f1c40f", "C": "#95a5a6"}
    fig_abc = px.bar(
        abc_top, x="revenue", y="product_code", orientation="h",
        color="abc", color_discrete_map=color_map,
        title=f"ABC analysis (top {top_n_abc} items by revenue)",
        template=TEMPLATE,
        labels={
            "revenue": "Revenue (UAH)", "product_code": "Code",
            "abc": "Group", "category": "Category", "margin": "Margin %",
        },
        hover_data={"category": True, "quantity": ":,.0f", "margin": ":.1f"},
    )
    fig_abc.update_layout(
        yaxis_title="", xaxis_title="Revenue (UAH)",
        xaxis_tickformat=",.0f",
        height=max(500, top_n_abc * 18),
    )
    st.plotly_chart(fig_abc, width="stretch")

    fig_pareto = go.Figure()
    fig_pareto.add_trace(go.Scatter(
        x=abc_df["rank"],
        y=abc_df["cum_pct"],
        mode="lines",
        line=dict(color=ACCENT, width=2),
        fill="tozeroy",
        fillcolor="rgba(200,16,46,0.15)",
        hovertemplate="Rank: %{x}<br>Cum. share: %{y:.1f}%<extra></extra>",
        name="Cum. share",
    ))

    rank_80 = abc_df[abc_df["cum_pct"] <= 80]["rank"].max()
    rank_95 = abc_df[abc_df["cum_pct"] <= 95]["rank"].max()
    if pd.notna(rank_80):
        fig_pareto.add_vline(x=rank_80, line_dash="dash", line_color="#2ecc71",
                             annotation_text=f"A/B (item {rank_80})",
                             annotation_position="top right")
    if pd.notna(rank_95):
        fig_pareto.add_vline(x=rank_95, line_dash="dash", line_color="#f1c40f",
                             annotation_text=f"B/C (item {rank_95})",
                             annotation_position="top right")
    fig_pareto.add_hline(y=80, line_dash="dot", line_color="#2ecc71", line_width=1)
    fig_pareto.add_hline(y=95, line_dash="dot", line_color="#f1c40f", line_width=1)

    fig_pareto.update_layout(
        title="Pareto curve — cumulative revenue share",
        template=TEMPLATE,
        xaxis_title="Product rank",
        yaxis_title="Cum. revenue share (%)",
        yaxis=dict(range=[0, 102]),
        showlegend=False,
    )
    st.plotly_chart(fig_pareto, width="stretch")

    st.info(
        f"The top **{len(a_df)}** items (group A) bring "
        f"**{a_df['revenue'].sum() / total_rev * 100:.0f}%** of all revenue. "
        f"Recommendation: keep the full size range for group A, "
        f"do not let them run out in the warehouse. "
        f"Detailed product list — the **🏆 Top products** tab."
    )

    # ── ABC by category ──
    st.divider()
    st.subheader("📊 Revenue by product category")
    cat_pivot = an.abc_by_category(abc_scope_df, abc_df)
    if not cat_pivot.empty:
        st.dataframe(
            cat_pivot.style.format({
                c: "{:,.0f}" for c in cat_pivot.columns if c not in ("category", "Share %")
            } | {"Share %": "{:.1f}"}),
            width="stretch", hide_index=True,
        )

        fig_cat = go.Figure()
        color_abc = {"A": "#27ae60", "B": "#f39c12", "C": "#7f8c8d"}
        for grp_label in ["A", "B", "C"]:
            if grp_label in cat_pivot.columns:
                fig_cat.add_trace(go.Bar(
                    name=f"Group {grp_label}",
                    y=cat_pivot["category"],
                    x=cat_pivot[grp_label],
                    orientation="h",
                    marker_color=color_abc[grp_label],
                    hovertemplate=f"<b>%{{y}}</b><br>Group {grp_label}: %{{x:,.0f}} UAH<extra></extra>",
                ))
        fig_cat.update_layout(
            barmode="stack", template=TEMPLATE,
            xaxis_title="Revenue (UAH)", yaxis_title="",
            xaxis_tickformat=",.0f",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            height=max(400, len(cat_pivot) * 30),
        )
        st.plotly_chart(fig_cat, width="stretch")

        if "A" in cat_pivot.columns:
            top_by_rev = cat_pivot.sort_values("Total", ascending=False).iloc[0]
            top_cat_name    = top_by_rev["category"]
            top_cat_revenue = top_by_rev["Total"]
            total_all_cats  = cat_pivot["Total"].sum()
            top_cat_share   = top_cat_revenue / total_all_cats * 100 if total_all_cats else 0
            top_cat_a_pct   = top_by_rev["A"] / top_cat_revenue * 100 if top_cat_revenue else 0

            pivot_copy = cat_pivot.copy()
            pivot_copy["a_pct"] = pivot_copy["A"] / pivot_copy["Total"].replace(0, np.nan) * 100
            most_a_row  = pivot_copy.sort_values("a_pct", ascending=False).iloc[0]
            most_a_name = most_a_row["category"]
            most_a_pct  = most_a_row["a_pct"]

            st.info(
                f"**Revenue leader:** {top_cat_name} — "
                f"{top_cat_revenue:,.0f} UAH ({top_cat_share:.1f}% of total). "
                f"{top_cat_a_pct:.0f}% of the category's revenue comes from group A products.\n\n"
                f"**Highest group A concentration:** {most_a_name} — "
                f"{most_a_pct:.0f}% of the category's revenue from top items. "
                f"Recommended to always keep them in stock."
            )

    # ── overall A/B/C split ──
    st.divider()
    st.subheader("Overall A / B / C revenue split")
    abc_totals = abc_df.groupby("abc")["revenue"].sum().reindex(["A", "B", "C"]).fillna(0)
    total_abc = abc_totals.sum()
    if total_abc > 0:
        abc_colors = {"A": "#27ae60", "B": "#f39c12", "C": "#7f8c8d"}
        fig_dist = go.Figure()
        for grp_label in ["A", "B", "C"]:
            val = abc_totals.get(grp_label, 0)
            fig_dist.add_trace(go.Bar(
                x=[val], y=[f"Group {grp_label}"],
                orientation="h",
                marker_color=abc_colors[grp_label],
                name=f"Group {grp_label}",
                text=f"{val:,.0f} UAH  ({val / total_abc * 100:.0f}%)",
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate=f"<b>Group {grp_label}</b><br>%{{x:,.0f}} UAH<extra></extra>",
            ))
        fig_dist.update_layout(
            template=TEMPLATE, showlegend=False, height=160,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="Revenue (UAH)", xaxis_tickformat=",.0f", bargap=0.3,
        )
        st.plotly_chart(fig_dist, width="stretch")

        dm1, dm2, dm3 = st.columns(3)
        for col, grp_label in [(dm1, "A"), (dm2, "B"), (dm3, "C")]:
            val = abc_totals.get(grp_label, 0)
            col.metric(f"Group {grp_label}", fmt_uah(val),
                       f"{val / total_abc * 100:.0f}% of revenue")
