# -*- coding: utf-8 -*-
"""What to mark down: clearance recommendations for groups B/C and optimal-discount simulation."""
import streamlit as st
import plotly.graph_objects as go
import db
import analytics as an
from views._shared import get_ctx, ACCENT, TEMPLATE, export_btns


def render() -> None:
    ctx = get_ctx()
    df = ctx.df

    st.header("🔻 What to mark down")

    if df.empty:
        st.info("No data for the selected period")
        return

    abc_df_full = an.abc_analysis(df)
    stock_capital_liq = db.load_warehouse_stock_with_cost()

    # ── what to sell at a discount ──
    st.subheader("🏷 What to sell at a discount")
    st.caption(
        "Group B and C products currently in the warehouse — candidates for clearance. "
        "Products that 'did not sell' are excluded — they may be seasonal."
    )

    liq_df = an.liquidation_recommendations(stock_capital_liq, abc_df_full)

    if liq_df.empty:
        st.info("No B/C products in the warehouse or data unavailable.")
    else:
        lf1, lf2, lf3 = st.columns(3)
        filter_group = lf1.multiselect(
            "Group", options=["B", "C"], default=["C"], key="liq_group"
        )
        filter_cat = lf2.multiselect(
            "Category",
            options=sorted(liq_df["Category"].dropna().unique()),
            default=[], key="liq_cat", placeholder="All",
        )
        min_cap = lf3.number_input(
            "Min. frozen (UAH)", min_value=0, value=0,
            step=500, key="liq_min_cap",
        )

        filtered_liq = liq_df.copy()
        if filter_group:
            filtered_liq = filtered_liq[filtered_liq["Group"].isin(filter_group)]
        if filter_cat:
            filtered_liq = filtered_liq[filtered_liq["Category"].isin(filter_cat)]
        if min_cap > 0:
            filtered_liq = filtered_liq[filtered_liq["Frozen (UAH)"] >= min_cap]

        total_frozen = filtered_liq["Frozen (UAH)"].sum()
        expected_rev = (
            filtered_liq["Frozen (UAH)"]
            / (1 - filtered_liq["Margin %"] / 100).clip(lower=0.01)
            * (1 - filtered_liq["Rec. discount %"] / 100)
        ).sum()
        expected_profit = expected_rev - total_frozen
        expected_margin = expected_profit / expected_rev * 100 if expected_rev else 0

        lm1, lm2, lm3, lm4, lm5 = st.columns(5)
        lm1.metric("Items to clear", f"{len(filtered_liq)}")
        lm2.metric("Frozen total", f"{total_frozen:,.0f} UAH")
        lm3.metric("Revenue after discounts", f"{expected_rev:,.0f} UAH",
                   help="retail_price × (1 − discount%) for each product")
        lm4.metric("Profit after discounts", f"{expected_profit:,.0f} UAH")
        lm5.metric("Margin after discounts", f"{expected_margin:.1f}%")

        liq_disp = filtered_liq.copy()
        liq_disp["Group"]            = liq_disp["Group"].map({"C": "🔴 C", "B": "🟡 B"})
        liq_disp["Frozen (UAH)"] = liq_disp["Frozen (UAH)"].map("{:,.0f}".format)
        liq_disp["Cost"]     = liq_disp["Cost"].map("{:,.0f}".format)
        liq_disp["Margin %"]          = liq_disp["Margin %"].map("{:.1f}%".format)
        liq_disp["Rec. discount %"]    = liq_disp["Rec. discount %"].map("{:.0f}%".format)
        st.dataframe(
            liq_disp,
            width="stretch",
            hide_index=True,
            column_config={
                "Name":          st.column_config.TextColumn("Name", width="large"),
                "Rec. discount %":  st.column_config.TextColumn("Rec. discount", width="small"),
                "In warehouse (pcs)": st.column_config.NumberColumn("In warehouse", format="%.0f pcs"),
            },
        )

        export_btns(filtered_liq, "liquidation_list", key="liq")

        with st.expander("ℹ How the recommended discount is calculated"):
            st.markdown("""
**Group C** (laggards): recommended discount **15–25%**
**Group B**: recommended discount **5–10%**

Within a group, the higher the product's margin, the more room
for a discount without a loss. For example, a product with a 70% margin
can take a 25% discount and remain profitable.

⚠ These are recommendations based on sales statistics.
The final decision is made by the manager.
            """)

    # ── optimal discount simulation ──
    st.divider()
    st.subheader("📈 Optimal discount simulation")
    st.warning(
        "⚠️ **Important:** this is a mathematical model based on historical correlation, "
        "not an experiment. Most discount changes in the data are the result of low sales "
        "(reverse causality), so the recommendations have limited reliability. "
        "**Before rolling out to the chain:** an A/B test in 2-3 shops against a control, "
        "2-4 weeks of measurement."
    )

    try:
        if not df.empty:
            discount_sim, sim_diag = an.discount_elasticity_simulation(df)
            if not discount_sim.empty:
                disp = discount_sim[[
                    "category", "current_discount_pct", "elasticity", "r_squared",
                    "quality", "recommended_additional_discount",
                    "predicted_delta_profit_pct"
                ]].copy()
                disp.columns = [
                    "Category", "Current discount %", "Elasticity", "R²",
                    "Model quality", "Rec. extra discount %", "Forecast Δ profit %"
                ]
                st.dataframe(
                    disp.style.format({
                        "Current discount %": "{:.1f}",
                        "Elasticity": "{:.2f}",
                        "R²": "{:.3f}",
                        "Forecast Δ profit %": "{:.1f}",
                    }),
                    width="stretch", hide_index=True,
                )

                categories = discount_sim["category"].tolist()
                if categories:
                    sel_cat_sim = st.selectbox("Category breakdown", options=categories, key="discount_sim_cat")
                    cat_row = discount_sim[discount_sim["category"] == sel_cat_sim].iloc[0]

                    st.info(
                        f"**{sel_cat_sim}**: Elasticity = {cat_row['elasticity']:.2f} | "
                        f"Recommended extra discount: **{int(cat_row['recommended_additional_discount'])}%** | "
                        f"Forecast Δ profit: **{cat_row['predicted_delta_profit_pct']:+.1f}%**"
                    )

                    grid = an.discount_simulation_grid(df, sel_cat_sim)
                    if not grid.empty:
                        max_idx = grid["predicted_profit"].idxmax()
                        max_point = grid.loc[max_idx]

                        fig_sim = go.Figure()
                        fig_sim.add_trace(go.Scatter(
                            x=grid["additional_discount"], y=grid["predicted_revenue"],
                            mode="lines+markers", name="Revenue (UAH)",
                            line=dict(color="#4a90d9"),
                        ))
                        fig_sim.add_trace(go.Scatter(
                            x=grid["additional_discount"], y=grid["predicted_profit"],
                            mode="lines+markers", name="Profit (UAH)",
                            line=dict(color=ACCENT),
                        ))
                        fig_sim.add_trace(go.Scatter(
                            x=[max_point["additional_discount"]], y=[max_point["predicted_profit"]],
                            mode="markers", name="Profit maximum",
                            marker=dict(color="gold", size=14, symbol="star"),
                        ))
                        fig_sim.update_layout(
                            template=TEMPLATE,
                            title=f"Discount simulation — {sel_cat_sim}",
                            xaxis_title="Extra discount (%)",
                            yaxis_title="UAH (forecast for the period)",
                            yaxis_tickformat=",.0f",
                        )
                        st.plotly_chart(fig_sim, width="stretch")
            else:
                st.info(
                    "No category met the data sufficiency criteria for "
                    "a reliable elasticity estimate. This is not a calculation error — "
                    "the function checked all categories, details below."
                )
                if sim_diag["total_categories"] > 0:
                    st.caption(
                        f"Categories checked: {sim_diag['total_categories']}. "
                        f"Filtered out: {sim_diag['failed_min_days']} — fewer than 30 days with sales; "
                        f"{sim_diag['failed_min_discounts']} — fewer than 3 distinct discount levels; "
                        f"{sim_diag['failed_r_squared']} — R² below 0.15 (discount and demand "
                        f"are statistically unrelated). Passed: {sim_diag['passed']}."
                    )
        else:
            st.info("No data for the selected period")
    except Exception as e:
        st.error(f"Discount simulation error: {e}")
