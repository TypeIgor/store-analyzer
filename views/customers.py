# -*- coding: utf-8 -*-
"""Customer profile (target audience) based on loyalty cards."""
import streamlit as st
import pandas as pd
import plotly.express as px
import db
import analytics as an
from views._shared import ACCENT, TEMPLATE, export_btns, get_ctx


def render() -> None:
    ctx = get_ctx()
    st.header("👤 Customer profile (target audience)")
    st.caption(
        "Calculated over a one-year window (365 days) of loyalty cards, "
        "regardless of the sidebar date filter — a customer profile only makes sense over a long period."
    )

    card_df = pd.DataFrame()
    try:
        with st.spinner("Loading card data..."):
            card_df = db.load_card_purchases(365)
    except Exception as e:
        st.error(f"Could not load card data: {e}")

    if card_df.empty:
        st.info("No loyalty card data for the last year.")
    else:
        recency_n = st.number_input(
            "\"Has not returned\" threshold (days) for the action list",
            min_value=7, max_value=365, value=60, step=1, key="ca_recency",
        )
        portrait = an.customer_portrait(card_df, recency_days=int(recency_n))

        if not portrait:
            st.info("Not enough data to build a profile.")
        else:
            # ── 1. Core audience by spend ──
            st.subheader("Core audience by spend")
            core_row = portrait["by_age"][portrait["by_age"]["Age group"] == "25-34"]
            core_pct = core_row["Share %"].iloc[0] if not core_row.empty else 0

            cc1, cc2, cc3 = st.columns(3)
            cc1.metric("Card customers (year)", f"{portrait['n_cards']:,}")
            cc2.metric("Median age",
                       f"{portrait['median_age']:.0f} years" if portrait["median_age"] else "—")
            cc3.metric("Core 25-34 in spend", f"{core_pct:.0f}%")

            fig_age = px.bar(
                portrait["by_age"], x="Age group", y="Spend",
                title="Spend by age group", template=TEMPLATE,
                color_discrete_sequence=[ACCENT],
                labels={"Spend": "Spend (UAH)"},
            )
            fig_age.update_traces(
                hovertemplate="<b>%{x}</b><br>%{y:,.0f} UAH<extra></extra>"
            )
            fig_age.update_layout(yaxis_tickformat=",.0f", yaxis_title="Spend (UAH)")
            st.plotly_chart(fig_age, width="stretch")

            st.divider()

            # ── 2. Breakdown by shop (geo) ──
            st.subheader("By shop — where the core is over/under-represented")
            shop_age_pct = portrait["by_shop_age_pct"].rename(columns={"shop_name": "Shop"})
            pct_cols = [c for c in shop_age_pct.columns if c != "Shop"]
            st.dataframe(
                shop_age_pct.style.format({c: "{:.0f}%" for c in pct_cols}),
                width="stretch", hide_index=True,
            )

            by_shop_age_long = portrait["by_shop_age"].melt(
                id_vars="shop_name", var_name="Age group", value_name="Spend"
            )
            fig_shop_age = px.bar(
                by_shop_age_long, x="shop_name", y="Spend", color="Age group",
                barmode="stack", title="Spend by shop and age group (UAH)",
                template=TEMPLATE,
                labels={"shop_name": "Shop", "Spend": "Spend (UAH)"},
            )
            fig_shop_age.update_layout(yaxis_tickformat=",.0f", xaxis_title="")
            st.plotly_chart(fig_shop_age, width="stretch")

            st.divider()

            # ── 3. Behaviour ──
            st.subheader("Customer behaviour")
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Top 10% of customers bring", f"{portrait['top10_share']:.0f}% of spend")
            b2.metric("Bought only once", f"{portrait['one_time_pct']:.0f}%")
            b3.metric("Bought 2+ times", f"{portrait['multi_pct']:.0f}%")
            b4.metric("New in the last 90 days", f"{portrait['new_customers_pct']:.0f}%",
                      f"{portrait['new_customers_spend_share']:.0f}% of spend")

            st.divider()

            # ── 4. Action list ──
            st.subheader("📞 Action list")
            st.caption(
                f"Core (25-34) who bought only once in a year and have not come back for "
                f"{int(recency_n)}+ days — candidates for a mailing."
            )
            action = portrait["action_list"]
            if action.empty:
                st.info("No customers match the criteria.")
            else:
                action_disp = action.copy()
                action_disp["Last purchase"] = pd.to_datetime(
                    action_disp["Last purchase"]
                ).dt.strftime("%Y-%m-%d")
                st.dataframe(
                    action_disp.style.format({"Spent": "{:,.0f}"}),
                    width="stretch", hide_index=True,
                )
                export_btns(action_disp, "ca_action_list", key="ca_action")


    # ═══════════════════════════════════════════════════════════════════════════════
