# -*- coding: utf-8 -*-
"""Sizes and colours (two sub-tabs)."""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import re
from datetime import date, timedelta
import db
import analytics as an
from views._shared import get_ctx, ACCENT, RECEIPTS_LOOKBACK_DAYS, TEMPLATE


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    date_to = ctx.date_to

    tab_rozmiry, tab_kolory = st.tabs(["📦 Sizes", "🎨 Colours"])

    # ── Sizes ──
    with tab_rozmiry:
        st.header("Size analysis")

        if df.empty:
            st.info("No data for the selected period")
        else:
            cats = ["All"] + sorted(df["category"].dropna().unique().tolist())
            sel_cat = st.selectbox("Category", cats, key="size_cat")
            cat_filter = None if sel_cat == "All" else sel_cat

            size_dist = an.size_distribution(df, cat_filter)
            if not size_dist.empty:
                fig_bar = px.bar(
                    size_dist, x="size", y="quantity",
                    title="Sales distribution by size",
                    template=TEMPLATE,
                    color_discrete_sequence=[ACCENT],
                    labels={"size": "Size", "quantity": "Quantity (pcs)"},
                )
                fig_bar.update_traces(
                    hovertemplate="<b>%{x}</b><br>%{y:,.0f} pcs<extra></extra>"
                )
                fig_bar.update_layout(xaxis_title="Size", yaxis_title="Quantity (pcs)",
                                      yaxis_tickformat=",.0f")
                st.plotly_chart(fig_bar, width="stretch")

            size_hm = an.size_shop_heatmap(
                df if cat_filter is None else df[df["category"] == cat_filter]
            )
            if not size_hm.empty:
                fig_shm = go.Figure(go.Heatmap(
                    z=size_hm.values,
                    x=size_hm.columns.tolist(),
                    y=size_hm.index.tolist(),
                    colorscale="Blues",
                    hovertemplate="Shop: %{y}<br>Size: %{x}<br>%{z:,.0f} pcs<extra></extra>",
                ))
                fig_shm.update_layout(
                    title="Size × shop (units sold)",
                    template=TEMPLATE,
                    xaxis_title="Size",
                    yaxis_title="",
                )
                st.plotly_chart(fig_shm, width="stretch")

            st.divider()
            st.subheader("⚠️ Size gaps (group A/B)")
            st.caption("Sizes missing from stock, based on the latest receipt of the product")

            with st.expander("ℹ️ How this is calculated"):
                st.markdown("""
For every group A/B product:
- **Expected size run** = all sizes from the **latest receipt** of this product
  (the whole delivery of the latest date, not all time — a model's size run may change)
- **In stock** = sizes currently in stock anywhere in the chain
  (warehouse + shops)
- **Missing** = expected sizes that are not in stock anywhere

Sorting: missing **middle** sizes (S/M/L) first — they hurt sales more
than edge sizes (XXS/XXL).

The expanders below show in which shops a size is missing: if a size is
in 2 shops but missing in 5 others — that's a signal for a transfer;
if it's missing everywhere — order from the supplier.
                """)

            try:
                stock_all = db.load_stock()
                stock_by_shop_sizes = db.load_stock_by_shop()
                receipts_all = db.load_receipts(str(date.today() - timedelta(days=RECEIPTS_LOOKBACK_DAYS)), str(date_to))
                abc_all = an.abc_analysis(df)

                if not stock_all.empty and not receipts_all.empty and not abc_all.empty:
                    gap_df = an.size_gap_analysis(stock_all, receipts_all, abc_all)

                    if gap_df.empty:
                        st.success("✅ All group A/B sizes are in stock — no imbalance found")
                    else:
                        gap_display = gap_df[[
                            "product_code", "product_name", "abc", "expected_sizes",
                            "available_sizes", "missing_sizes"
                        ]].copy()
                        gap_display.columns = [
                            "Code", "Name", "ABC", "Expected size run", "In stock", "Missing"
                        ]

                        st.dataframe(
                            gap_display.style.format({}),
                            width="stretch", hide_index=True,
                        )

                        st.subheader("Where exactly sizes are missing")
                        for _, row in gap_df.iterrows():
                            code = row["product_code"]
                            missing = row["missing_sizes"].split(", ")
                            with st.expander(f"📍 {row['product_name']} ({code})"):
                                code_stock = stock_by_shop_sizes[stock_by_shop_sizes["product_code"] == code]
                                all_shops = code_stock["shop_name"].unique().tolist()

                                if not all_shops:
                                    st.error(
                                        "❌ The product is not in any shop of the chain — "
                                        "replenishment from the supplier is needed."
                                    )
                                    continue

                                for size_missing in missing:
                                    size_norm = size_missing.strip().upper()
                                    stock_with_size = code_stock[
                                        code_stock["product_name"].str.contains(
                                            re.escape(f"({size_norm})"), case=False, na=False, regex=True
                                        )
                                    ]
                                    shops_with = stock_with_size["shop_name"].unique().tolist() if not stock_with_size.empty else []
                                    shops_without = [s for s in all_shops if s not in shops_with]

                                    st.write(f"**Size {size_norm}:**")
                                    if shops_with:
                                        st.success(f"✅ In stock: {', '.join(shops_with)}")
                                    if shops_without:
                                        st.error(f"❌ Missing: {', '.join(shops_without)}")
                else:
                    st.info("Not enough data for size-gap analysis")
            except Exception as e:
                st.error(f"Size analysis error: {e}")

    # ── Colours ──
    with tab_kolory:
        st.header("Colour analysis")

        if df.empty:
            st.info("No data for the selected period")
        else:
            try:
                use_base = st.toggle("Group by base colour", value=True,
                                     key="color_base_toggle")
                st.caption(
                    "On: 'black gold' and 'black silver' → 'black'. Off: each variant separately."
                )

                color_df = an.color_analysis(df, use_base_color=use_base)

                if color_df.empty:
                    st.info("Could not extract colours from product names.")
                else:
                    cm1, cm2 = st.columns(2)
                    cm1.metric("Unique colours", len(color_df))
                    top_color = color_df.iloc[0]["colour"]
                    top_color_pct = color_df.iloc[0]["share_pct"]
                    cm2.metric("Leader", f"{top_color} ({top_color_pct:.1f}%)")

                    top20 = color_df.head(20).sort_values("revenue", ascending=True)
                    fig_col = px.bar(
                        top20, x="revenue", y="colour", orientation="h",
                        title="Top 20 colours by revenue",
                        color="margin", color_continuous_scale="RdYlGn",
                        labels={"revenue": "Revenue (UAH)", "colour": "", "margin": "Margin %"},
                        template=TEMPLATE,
                    )
                    fig_col.update_layout(xaxis_tickformat=",.0f",
                                          margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_col, width="stretch")

                    col_disp = color_df.copy()
                    col_disp["revenue"]    = col_disp["revenue"].map("{:,.0f}".format)
                    col_disp["margin"]      = col_disp["margin"].map(lambda x: f"{x:.1f}%" if pd.notna(x) else "—")
                    col_disp["share_pct"] = col_disp["share_pct"].map("{:.1f}%".format)
                    col_disp = col_disp.rename(columns={
                        "colour":      "Colour",
                        "revenue":    "Revenue (UAH)",
                        "quantity":  "Quantity",
                        "margin":      "Margin %",
                        "share_pct": "Share %",
                        "items":    "Items",
                    })
                    st.dataframe(
                        col_disp[["Colour", "Revenue (UAH)", "Quantity",
                                   "Margin %", "Share %", "Items"]],
                        hide_index=True, width="stretch", height=400,
                    )

                    pie_data = color_df.head(15)
                    fig_pie = px.pie(
                        pie_data, values="revenue", names="colour",
                        title="Colour shares of revenue (top 15)",
                        template=TEMPLATE,
                        hole=0.35,
                    )
                    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
                    st.plotly_chart(fig_pie, width="stretch")

            except Exception as _tb_color:
                import traceback
                st.error(f"Error: {_tb_color}")
                st.code(traceback.format_exc())
