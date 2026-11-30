# -*- coding: utf-8 -*-
"""Stock forecast: days until stock runs out, shortages and surpluses, transfer or purchase."""
import streamlit as st
import pandas as pd
import plotly.express as px
import db
import analytics as an
from views._shared import ACCENT, TEMPLATE, export_btns, get_ctx


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    date_from, date_to = ctx.date_from, ctx.date_to
    st.subheader("Stock forecast")
    st.caption(
        "Calculated over stock **across the whole chain** (central warehouse + all shops), "
        "not only by the central warehouse."
    )

    c1, c2, c3 = st.columns(3)
    basis_days_map = {"30 days": 30, "60 days": 60, "90 days": 90}
    basis_label = c1.radio("Sales base", list(basis_days_map), key="stock_basis")
    basis_days = basis_days_map[basis_label]
    threshold = c2.slider("Threshold (days)", 7, 60, 14, key="stock_threshold")
    stock_filter = c3.radio("Show",
                            ["All", "Critical (< threshold)", "ABC group A only"],
                            key="stock_filter")

    stock_df = pd.DataFrame()
    try:
        with st.spinner("Loading stock..."):
            stock_df = db.load_stock()
    except Exception as e:
        st.error(f"Error loading stock: {e}")

    if stock_df.empty:
        st.info("No stock data")
    else:
        # 1. Calculate ABC (now guaranteed unique per product_code)
        abc_for_stock = an.abc_analysis(df) if not df.empty else pd.DataFrame()

        # 2. Map tovar_id -> abc via product_code (safe, no duplicates)
        if not abc_for_stock.empty and not df.empty:
            # Take unique tovar_id / product_code pairs from the main sales
            code_map = df[["tovar_id", "product_code"]].drop_duplicates()
            abc_map = code_map.merge(
                abc_for_stock[["product_code", "abc"]],
                on="product_code",
                how="left"
            ).drop_duplicates(subset=["tovar_id"])  # Guard against duplicate tovar_id
        else:
            abc_map = pd.DataFrame(columns=["tovar_id", "abc"])

        # 3. Call the function with basis_days (if set)
        forecast_df = an.forecast_stock(stock_df, df, abc_map, threshold, basis_days)

        # Warning if the global filter is shorter than the selected basis
        if not df.empty:
            actual_days = (df["sale_date"].max() - df["sale_date"].min()).days + 1
            if actual_days < basis_days:
                st.caption(
                    f"⚠️ Basis of {basis_days} days trimmed to {actual_days} days of available data"
                )

        if forecast_df.empty:
            st.info("No sales in the selected window — stock forecast unavailable")
        else:
            if stock_filter == "Critical (< threshold)":
                forecast_df = forecast_df[
                    forecast_df["days_left"].notna() & (forecast_df["days_left"] < threshold)
                    ]
            elif stock_filter == "ABC group A only" and "abc" in forecast_df.columns:
                forecast_df = forecast_df[forecast_df["abc"] == "A"]

            critical = forecast_df[forecast_df["status"].str.startswith("🔴")] if not forecast_df.empty else pd.DataFrame()
            soon = forecast_df[forecast_df["status"].str.startswith("🟡")] if not forecast_df.empty else pd.DataFrame()
            c1m, c2m = st.columns(2)
            c1m.metric("🔴 Order now", len(critical))
            c2m.metric("🟡 Order soon", len(soon))

            chart_df = (
                forecast_df.dropna(subset=["days_left"]).sort_values("days_left").head(20)
                if not forecast_df.empty else pd.DataFrame()
            )
            if not chart_df.empty:
                fig_stock = px.bar(
                    chart_df, x="days_left", y="product_name", orientation="h",
                    color="status",
                    title="Top 20 critical items (days of stock left)",
                    template=TEMPLATE,
                    color_discrete_map={
                        "🔴 ORDER NOW": "#e74c3c",
                        "🟡 ORDER SOON": "#f1c40f",
                        "🟢 ENOUGH": "#2ecc71",
                    },
                    labels={"days_left": "Days of stock left", "product_name": "Product name",
                            "status": "Status"},
                )
                fig_stock.add_vline(x=threshold, line_dash="dash", line_color="white",
                                    annotation_text=f"Threshold ({threshold} days)")
                fig_stock.update_layout(
                    yaxis_title="", xaxis_title="Days of stock left",
                    height=max(400, len(chart_df) * 22),
                )
                st.plotly_chart(fig_stock, width="stretch")

            if not critical.empty and not abc_for_stock.empty and "abc" in critical.columns:
                n_a_critical = len(critical[critical["abc"] == "A"])
                st.warning(
                    f"{n_a_critical} group A items need replenishment "
                    f"within {threshold} days"
                )

            disp_cols = ["product_name", "stock", "daily_sales", "days_left", "status"]
            if "abc" in forecast_df.columns:
                disp_cols.append("abc")
            disp_stock = forecast_df[disp_cols].copy()
            disp_stock.columns = (
                ["Name", "Chain-wide", "Sales/day", "Days of stock left", "Status"]
                + (["ABC"] if "abc" in forecast_df.columns else [])
            )
            st.dataframe(
                disp_stock.style.format(
                    {"Chain-wide": "{:,.0f}", "Sales/day": "{:.2f}", "Days of stock left": "{:.0f}"},
                    na_rep="—",
                ),
                width="stretch", hide_index=True,
            )
            export_btns(disp_stock, f"stock_{date_from}_{date_to}", key="stock")

        # ── shortages and surpluses by shop ──
        st.divider()
        st.subheader("📉 Shortages and surpluses by shop")

        GAP_RATE_WINDOW_DAYS = 30  # same rate window as in the stockout history

        with st.expander("ℹ️ How this is calculated and what the statuses mean"):
            st.markdown(f"""
    For every **(shop, group A/B product)** pair, current stock is compared
    with the sales rate (pcs/day):

    - If the product **IS** in this shop — the rate **of this particular
      shop** is taken from its own sales, calculated ONLY over days when the product
      was actually in stock (a window of up to the {GAP_RATE_WINDOW_DAYS} most recent such
      days — the same principle as in "Stockout history" below). If the product has just
      arrived and the in-stock window is still too short — its own rate is unreliable, and the
      chain rate (below) is used instead, as when the product is missing completely.
    - If the product is **missing** (stock 0) — its own rate is impossible (nothing to
      sell), so the **average chain rate** for this product is used as a reference,
      calculated the same way — only over days when the product was in
      stock in at least one physical shop.
    - **Days of supply** = stock / rate (by the rule above)

    **Statuses:**
    - 🔴 **Shortage** — stock 0 although the product sells (it is simply not in this shop)
    - 🟡 **Low** — less than 7 days of supply
    - 🟢 **Normal** — 7–45 days of supply
    - ⚪ **Surplus** — more than 45 days of supply
    - ⚪ **Not selling** — a product without sales in the period (a shortage of it is not a loss)

    **⚠️ Chain imbalance** — the same product is 🔴/🟡 in one shop and
    ⚪ Surplus in another at the same time. A direct signal for a transfer: the product is in
    the chain but lies where it does not sell.

    📌 **Online channels are not included** — they are not physical locations with their own
    stock; the analysis covers only shops where goods can physically be transferred.
            """)

        try:
            stock_by_shop_gap = db.load_stock_by_shop()
            abc_for_gap = an.abc_analysis(df)
            # .date() is required: without it we get '2026-01-02 00:00:00', and
            # the loaders expect a plain date (load_sales fails on it with
            # "unconverted data remains: 00:00:00").
            gap_extended_from = str((pd.Timestamp(date_from) - pd.Timedelta(days=GAP_RATE_WINDOW_DAYS)).date())
            movements_for_gap = db.load_stock_movements(gap_extended_from)

            if not stock_by_shop_gap.empty and not abc_for_gap.empty and not movements_for_gap.empty:
                gap_analysis_df = an.shop_stock_gap_analysis(
                    stock_by_shop_gap, movements_for_gap, df, abc_for_gap,
                    date_from=date_from, date_to=date_to,
                    rate_window_days=GAP_RATE_WINDOW_DAYS,
                )

                if gap_analysis_df.empty:
                    st.info("Not enough data for imbalance analysis")
                else:
                    gc1, gc2 = st.columns([3, 1])
                    status_default = gc1.multiselect(
                        "Filter by status",
                        options=["🔴 Shortage", "🟡 Low", "🟢 Normal", "⚪ Surplus", "⚪ Not selling"],
                        default=["🔴 Shortage", "🟡 Low"],
                        key="gap_status_filter",
                    )
                    show_all_gap = gc2.checkbox("Show all", key="gap_show_all")

                    gap_disp = gap_analysis_df if show_all_gap else gap_analysis_df[
                        gap_analysis_df["status"].isin(status_default)
                        | gap_analysis_df["network_imbalance"]
                    ]

                    gm1, gm2, gm3 = st.columns(3)
                    gm1.metric("🔴 Shortage", int((gap_analysis_df["status"] == "🔴 Shortage").sum()))
                    gm2.metric("🟡 Low", int((gap_analysis_df["status"] == "🟡 Low").sum()))
                    gm3.metric("⚠️ Chain imbalance", int(gap_analysis_df["network_imbalance"].sum()),
                               help="The same product is 🔴/🟡 in one shop and ⚪ Surplus in another — a signal for a transfer")

                    # Chart: number of 🔴/🟡 items by shop (current snapshot)
                    shop_shortage_counts = (
                        gap_analysis_df[gap_analysis_df["status"].isin(["🔴 Shortage", "🟡 Low"])]
                        .groupby("shop_name").size().reset_index(name="quantity")
                        .sort_values("quantity", ascending=True)
                    )
                    if not shop_shortage_counts.empty:
                        fig_gap = px.bar(
                            shop_shortage_counts, x="quantity", y="shop_name", orientation="h",
                            title="🔴/🟡 items by shop (current snapshot)",
                            template=TEMPLATE, color_discrete_sequence=[ACCENT],
                            labels={"quantity": "Items", "shop_name": ""},
                        )
                        fig_gap.update_layout(height=max(300, len(shop_shortage_counts) * 32))
                        st.plotly_chart(fig_gap, width="stretch")

                    gap_disp_show = gap_disp[[
                        "shop_name", "product_code", "stock", "daily_rate", "days_supply", "status"
                    ]].copy()
                    gap_disp_show.columns = ["Shop", "Code", "Stock", "Pcs/day", "Days of supply", "Status"]
                    st.dataframe(
                        gap_disp_show.style.format(
                            {"Stock": "{:,.0f}", "Pcs/day": "{:.2f}", "Days of supply": "{:.0f}"},
                            na_rep="—",
                        ),
                        width="stretch", hide_index=True,
                    )
                    st.caption(
                        "📌 Source: **current snapshot of actual stock** by shop "
                        "(not history over the period)."
                    )
            else:
                st.info("Not enough data for imbalance analysis")
        except Exception as e:
            st.error(f"Imbalance analysis error: {e}")

        # ── stockout history and lost revenue (reconstruction over the period) ──
        st.divider()
        st.subheader("📊 Stockout history and lost revenue")

        RATE_WINDOW_DAYS = 30  # always a fixed window for pcs/day — trends change over time

        with st.expander("ℹ️ How this is calculated"):
            st.markdown(f"""
    **Method:** for every (shop, group A/B product) pair the daily stock is
    reconstructed: starting from today's actual stock, all movements are subtracted
    backwards (sales, receipts, transfers, returns, write-offs). The reconstruction
    has been checked against actual stock snapshots.

    **Stockout period = the date range selected in the sidebar** ({date_from} — {date_to}),
    the same as for the other tabs.

    **Stockout product-days** — the sum of days without the product over ALL products of the shop.
    If 20 different products are missing in a shop on one day — that is 20 product-days,
    so the number can exceed the number of calendar days in the period.

    **Pcs/day (rate) is calculated SEPARATELY from the stockout period** — over a window of up to
    {RATE_WINDOW_DAYS} most recent days when the product WAS in stock. This window
    may look EARLIER than the start of the selected period: if within the period itself the
    product was in stock only for a few days (too few for a reliable rate), but
    before the period it sold for longer — those days are loaded automatically.
    The rate window never exceeds {RATE_WINDOW_DAYS} days, even if the
    database has a longer history — demand trends change over time, so the "average
    sales rate" should not be averaged over outdated data.

    **Lost revenue** = rate × (stockout days, limited by the extrapolation
    factor, and in any case not more than {RATE_WINDOW_DAYS} days —
    an absolute cap regardless of the factor slider) × average price over the same
    rate window. Always rounded down — a conservative estimate.

    **Days without the product are counted only** for products that sold
    somewhere in the chain during the selected period — fully sold-out and
    discontinued models are not counted as a loss.
            """)

        st.warning(
            "⚠️ **Methodological limitation:** the pcs/day rate is calculated over days "
            "when the product WAS in stock — and that is often the \"hot\" period right "
            "after delivery with the highest sales rate. So that a short \"tail\" "
            "of sales is not extrapolated over dozens of stockout days, the extrapolation "
            "limited by the observation-period multiple (slider below). "
            "**Read the numbers as an upper bound / directional signal, not an exact amount** — "
            "primarily for comparing shops with each other."
        )

        try:
            min_days = st.slider(
                "Min. days in stock to trust the rate", 5, RATE_WINDOW_DAYS, 14,
                key="stockout_hist_min_days",
                help="Below this — the product is skipped (denominator too small for a reliable estimate)",
            )
            max_extrap = st.slider(
                "Max extrapolation factor", 1.0, 10.0, 3.0, step=0.5,
                key="stockout_hist_max_extrap",
                help="Do not trust extrapolation of the rate more than X times longer than "
                     "the rate window — otherwise a short \"tail\" of clearance sales "
                     f"of a model gets extrapolated over the whole long stockout period. Regardless "
                     f"of this factor, extrapolation never exceeds "
                     f"{RATE_WINDOW_DAYS} days (absolute cap).",
            )

            # Extended window for the rate: may load data EARLIER than
            # the start of the selected period (up to RATE_WINDOW_DAYS days of margin).
            # .date() — see the comment in the breakdown section above: without it
            # load_sales fails on '2026-01-02 00:00:00'.
            extended_from = str((pd.Timestamp(date_from) - pd.Timedelta(days=RATE_WINDOW_DAYS)).date())
            sales_extended = db.load_sales(extended_from, str(date_to))
            movements_df = db.load_stock_movements(extended_from)
            stock_by_shop_hist = db.load_stock_by_shop()
            abc_for_hist = an.abc_analysis(df)

            if not movements_df.empty and not sales_extended.empty and not stock_by_shop_hist.empty and not abc_for_hist.empty:
                # Section 0.2: prepare seasonality for sections 4 and 5
                seasonality_df, seasonality_insufficient = an.category_seasonality_index(sales_extended)

                # Section 4.1: category_map for seasonal adjustment
                # groupby().first() guarantees exactly one record per product_code
                category_map = sales_extended.groupby("product_code")["category"].first()

                # ════ Sections 4 & 5: Seasonality controls & end-of-season discount ════
                col_seasonal, col_eos = st.columns(2)
                use_seasonal = col_seasonal.checkbox(
                    "Apply seasonal adjustment",
                    value=True,
                    key="stockout_hist_seasonal",
                    help="Adjusts the pcs/day rate by month across the rate window and the stockout period",
                )
                eos_margin_factor = col_eos.slider(
                    "End-of-season margin factor",
                    min_value=0.3, max_value=1.0, value=0.6, step=0.05,
                    key="stockout_hist_eos_margin",
                    help="Margin is reduced in the last 2 months of the category's season (lowest seasonality indices)",
                    disabled=not use_seasonal,
                )

                # Compute the results from the selected parameters
                hist_df, excluded_eol_df, excluded_insufficient_df = an.stockout_history(
                    stock_by_shop_hist, movements_df, sales_extended, abc_for_hist,
                    date_from=date_from, date_to=date_to,
                    min_days_in_stock=min_days, max_extrapolation_ratio=max_extrap,
                    rate_window_days=RATE_WINDOW_DAYS,
                    receipts_df=None,  # Section 3.2: optional, receipts are not loaded yet
                    seasonality_df=seasonality_df if use_seasonal else None,
                    category_map=category_map if use_seasonal else None,
                    end_of_season_margin_factor=eos_margin_factor if use_seasonal else 0.6,
                )

                if hist_df.empty:
                    st.info("No stockouts meeting the data sufficiency criteria")
                else:
                    hist_physical = hist_df[~hist_df["shop_name"].isin(an.NON_PHYSICAL_SHOPS)]

                    by_shop = (
                        hist_physical.groupby("shop_name")
                        .agg(
                            stockout_days=("days_out_of_stock", "sum"),
                            lost_revenue=("lost_revenue", "sum"),
                            lost_profit=("lost_profit", "sum"),
                        )
                        .reset_index()
                        .sort_values("lost_revenue", ascending=False)
                    )

                    hm1, hm2 = st.columns(2)
                    hm1.metric("Lost revenue (physical shops)",
                               f"{by_shop['lost_revenue'].sum():,.0f} UAH")
                    hm2.metric("Lost profit (physical shops)",
                               f"{by_shop['lost_profit'].sum():,.0f} UAH")
                    if not db.BRANCH_ONLY:
                        st.caption(
                            f"Online channels are excluded from the totals — they are not physical shops, "
                            f"the stock availability model is different for them. All physical shops "
                            f"are counted on equal terms."
                        )

                    fig_loss = px.bar(
                        by_shop.sort_values("lost_revenue"),
                        x="lost_revenue", y="shop_name", orientation="h",
                        title="Lost revenue by shop (UAH)",
                        template=TEMPLATE, color_discrete_sequence=[ACCENT],
                        labels={"lost_revenue": "Lost revenue (UAH)", "shop_name": ""},
                    )
                    fig_loss.update_layout(height=max(300, len(by_shop) * 32))
                    st.plotly_chart(fig_loss, width="stretch")

                    by_shop_disp = by_shop.copy()
                    by_shop_disp.columns = ["Shop", "Stockout product-days", "Lost revenue", "Lost profit"]
                    st.dataframe(
                        by_shop_disp.style.format({
                            "Stockout product-days": "{:,.0f}",
                            "Lost revenue": "{:,.0f}",
                            "Lost profit": "{:,.0f}",
                        }),
                        width="stretch", hide_index=True,
                    )
                    period_days = (pd.Timestamp(date_to) - pd.Timestamp(date_from)).days + 1
                    st.caption(
                        f"Product-days = sum over all products: 1 day × 1 missing product. "
                        f"For {period_days} days of the selected period, {period_days} product-days = "
                        f"one product was missing for the whole period; larger numbers — several products at once."
                    )

                    # ════ Section 1: Transfer / purchase breakdown ════
                    st.subheader("🔀 Breakdown: transfer or purchase")
                    by_shop_breakdown = (
                        hist_physical.groupby("shop_name")
                        .agg(
                            transfer_uah=("lost_revenue_transferable", "sum"),
                            purchase_uah=("lost_revenue_needs_supply", "sum"),
                        )
                        .reset_index()
                        .sort_values("transfer_uah", ascending=False)
                    )

                    col1, col2 = st.columns(2)
                    col1.metric("Can be covered by transfer (UAH)",
                               f"{by_shop_breakdown['transfer_uah'].sum():,.0f}")
                    col2.metric("Purchase needed (UAH)",
                               f"{by_shop_breakdown['purchase_uah'].sum():,.0f}")

                    fig_breakdown = px.bar(
                        by_shop_breakdown.sort_values("purchase_uah"),
                        x=["transfer_uah", "purchase_uah"], y="shop_name",
                        orientation="h",
                        title="Loss breakdown: transfer vs purchase (UAH)",
                        template=TEMPLATE, barmode="stack",
                        labels={"value": "Lost revenue (UAH)", "shop_name": ""},
                        color_discrete_map={"transfer_uah": "#1f77b4", "purchase_uah": ACCENT},
                    )
                    fig_breakdown.update_layout(height=max(300, len(by_shop_breakdown) * 32))
                    st.plotly_chart(fig_breakdown, width="stretch")
                    st.caption(
                        "A transfer means the product was physically in another shop of the chain on the same day. "
                        "It does not guarantee it could have been transferred and sold in time, it only shows that the purchase shortfall "
                        "was not the only reason."
                    )

                    # ════ Section 2: Confidence level per row ════
                    st.divider()
                    with st.expander("📋 Product details (with confidence level)"):
                        confidence_filter_opts = sorted(hist_physical["confidence"].unique().tolist())
                        confidence_filter = st.multiselect(
                            "Filter by confidence level",
                            confidence_filter_opts,
                            default=[c for c in confidence_filter_opts if c != "🔴 Low"],
                        )
                        detail_df = hist_physical[hist_physical["confidence"].isin(confidence_filter)][
                            ["shop_name", "product_code", "days_out_of_stock", "daily_rate",
                             "lost_revenue", "confidence"]
                        ].rename(columns={
                            "shop_name": "Shop",
                            "product_code": "Product code",
                            "days_out_of_stock": "Stockout days",
                            "daily_rate": "Pcs/day",
                            "lost_revenue": "Lost revenue (UAH)",
                            "confidence": "Confidence level",
                        })
                        st.dataframe(
                            detail_df.style.format({
                                "Stockout days": "{:,.0f}",
                                "Pcs/day": "{:.2f}",
                                "Lost revenue (UAH)": "{:,.0f}",
                            }),
                            width="stretch", hide_index=True,
                        )

                    # ════ Section 3: Lists of excluded items ════
                    if not excluded_eol_df.empty:
                        with st.expander("👀 Potentially under-ordered hits (no amounts — check manually)"):
                            excl_eol_disp = excluded_eol_df[
                                ["shop_name", "product_code", "days_out_of_stock"]
                            ].rename(columns={
                                "shop_name": "Shop",
                                "product_code": "Product code",
                                "days_out_of_stock": "Stockout days",
                            })
                            st.dataframe(excl_eol_disp, width="stretch", hide_index=True)

                    if not excluded_insufficient_df.empty:
                        with st.expander("📉 Too little history to estimate"):
                            excl_insuff_disp = excluded_insufficient_df[
                                ["shop_name", "product_code", "days_used_for_rate", "days_out_of_stock"]
                            ].rename(columns={
                                "shop_name": "Shop",
                                "product_code": "Product code",
                                "days_used_for_rate": "Days of history",
                                "days_out_of_stock": "Stockout days",
                            })
                            st.dataframe(excl_insuff_disp, width="stretch", hide_index=True)

                    with st.expander("ℹ️ How this is calculated — seasonal adjustment"):
                        st.markdown("""
    **Seasonal index:** built per calendar month (1–12) from the category's full
    available history, cyclically over the year. The index shows how much the
    category's sales in this month are above/below the annual average level.

    **Sufficiency guard:** if fewer than 6 distinct calendar months are present
    in the data for a category (e.g. summer only) — the index is not calculated,
    1.0 (no adjustment) is returned for all months.

    **Rate adjustment:** factor = index(stockout_month) / index(rate_window_month).
    Clamped to [0.5×, 2.0×] — seasonality is not allowed to multiply/divide the estimate
    by more than two, to avoid extreme adjustments on a small sample.

    **End-of-season discount:** if the calendar month of the stockout period falls into the
    2 months with the lowest seasonality indices for the category — the margin is reduced
    by the slider above (40% by default, leaving 60% of the normal margin).
                            """)
                        if seasonality_insufficient:
                            st.info(
                                f"❌ Not enough data for seasonal adjustment in "
                                f"{len(seasonality_insufficient)} categories (< 6 distinct "
                                f"months in the sample): {', '.join(seasonality_insufficient[:5])}…"
                            )

            else:
                st.info("Not enough data to reconstruct stockout history")
        except Exception as e:
            st.error(f"Stockout history analysis error: {e}")


    # ═══════════════════════════════════════════════════════════════════════════════
