# -*- coding: utf-8 -*-
"""Product search by code/name, or analysis by category."""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import db
import analytics as an
from views._shared import (ACCENT, RECEIPTS_LOOKBACK_DAYS, TEMPLATE, fmt_pct, fmt_qty,
                           fmt_uah,
                           get_ctx)


from datetime import date, timedelta

# How far back we offer to look when the product had no sales in the
# selected period.
_WIDEN_OPTIONS = {
    "Do not show": None,
    "3 months": 90,
    "6 months": 180,
    "12 months": 365,
}


def _match(frame, q, code_col="product_code", name_col="product_name"):
    """Rows where the query appears in the SKU or in the name.

    regex=False on purpose: the user types a piece of a name, not a regular
    expression, and real names contain brackets and asterisks ("Trousers 1745 blue - 42 ( S )").
    With regex=True such a query failed with a pattern compilation error.
    """
    if frame is None or frame.empty:
        return pd.DataFrame()
    return frame[
        frame[code_col].astype(str).str.contains(q, case=False, na=False, regex=False) |
        frame[name_col].astype(str).str.contains(q, case=False, na=False, regex=False)
    ]


def _pick_code(results, key):
    """SKU for the card; if the query matched several — a selector."""
    codes = [c for c in results["product_code"].unique() if str(c) != ""]
    if not codes:
        codes = results["product_name"].unique().tolist()
    if len(codes) == 1:
        return codes[0]

    def _label(c):
        row = results[results["product_code"] == c]
        if row.empty:
            return c
        return f"{c} — {row['product_name'].iloc[0].split(' - ')[0]}"

    return st.selectbox(
        f"Found {len(codes)} SKUs — choose one:",
        options=codes, format_func=_label, key=key,
    )


def _stock_by_location(code):
    """Stock of an SKU by shop and warehouse, one row per location."""
    parts = []
    try:
        shops = db.load_stock_by_shop()
        shops = shops[shops["product_code"] == code]
        if not shops.empty:
            parts.append(shops.groupby("shop_name")["stock"].sum())
    except Exception:
        pass
    try:
        wh = db.load_warehouse_stock()
        wh = wh[wh["product_code"] == code]
        if not wh.empty:
            parts.append(wh.groupby("location_name")["stock"].sum())
    except Exception:
        pass
    if not parts:
        return pd.Series(dtype=float)
    return pd.concat(parts).sort_values(ascending=False)


def _render_catalog_fallback(q, date_from, date_to, ctx) -> None:
    """No matches in the period's sales — look the product up in the catalogue.

    Any SKU without sales in the selected dates would otherwise look as if it
    did not exist in the database. In reality there are many such products:
    seasonal, newly added, or simply sitting on the shelf. A typical case is
    the default "this month" period at the start of a month.
    """
    try:
        catalog = db.load_product_catalog()
    except Exception as e:
        st.warning("Nothing found among sales for the selected period.")
        st.caption(f"◽ Product catalogue unavailable: {e}")
        return

    hits = _match(catalog, q)
    if hits.empty:
        st.warning("Nothing found — neither in the period's sales nor in the product catalogue. "
                   "Try another query.")
        return

    # The catalogue has thousands of items, and a broad query ("black") would give a
    # selector with hundreds of SKUs. Show the first 100 and ask to refine.
    all_codes = sorted(hits["product_code"].astype(str).unique())
    if len(all_codes) > 100:
        st.caption(f"◽ The query matched {len(all_codes)} catalogue SKUs — "
                   f"showing the first 100. Refine the query if the one you need is missing.")
        hits = hits[hits["product_code"].astype(str).isin(all_codes[:100])]

    code = _pick_code(hits, key="search_catalog_code_select")
    rows = hits[hits["product_code"] == code]
    if rows.empty:
        rows = hits
    # Name up to and including the SKU: "Shorts 14301 light blue  - 40(XS)" → "Shorts 14301".
    # Cutting at " - " is not enough: the colour of an arbitrary item would remain,
    # although the SKU has several.
    _name0 = str(rows["product_name"].iloc[0])
    _at = _name0.find(str(code))
    title = (_name0[:_at + len(str(code))].strip() if _at >= 0
             else _name0.split(" - ")[0].strip())

    # Count items of the SKU over the WHOLE catalogue, not over query matches:
    # the query "14301 black" would match 4 rows out of 12 and the number would mislead.
    n_pos = int((catalog["product_code"].astype(str) == str(code)).sum())
    st.info(
        f"**{title}** — SKU `{code}` EXISTS in the database "
        f"(catalogue items — {n_pos}: sizes and colours), but in the period "
        f"{date_from:%d.%m.%Y}–{date_to:%d.%m.%Y} it has no sales at all."
    )

    by_loc = _stock_by_location(code)
    try:
        hist = db.load_product_sales_history(code)
    except Exception as e:
        hist = pd.DataFrame()
        st.caption(f"◽ Sales history unavailable: {e}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Chain stock", fmt_qty(by_loc.sum()) if not by_loc.empty else "0 pcs")
    c2.metric("Locations with stock", f"{int((by_loc > 0).sum())}" if not by_loc.empty else "0")
    if hist.empty:
        c3.metric("Last sale", "none")
        c4.metric("Sold over all time", "0 pcs")
    else:
        last = hist["sale_date"].max()
        c3.metric("Last sale", f"{last:%d.%m.%Y}",
                  help=f"{(date_to - last.date()).days} days ago")
        c4.metric("Sold over all time", fmt_qty(hist["quantity"].sum()))

    if not by_loc.empty:
        st.markdown("#### Stock by location")
        # The index is built from two Series (shops + warehouses) with different names,
        # so the column is built explicitly rather than via reset_index().
        loc_df = pd.DataFrame({"Location": by_loc.index.astype(str),
                               "Stock, pcs": by_loc.values})
        st.dataframe(
            loc_df.style.format({"Stock, pcs": "{:,.0f}"}),
            width="stretch", hide_index=True,
        )
    else:
        st.caption("No stock for this SKU at any location.")

    if not hist.empty:
        st.markdown("#### Sales by month (full history)")
        monthly = (hist.assign(month=hist["sale_date"].dt.to_period("M").astype(str))
                       .groupby("month")
                       .agg(quantity=("quantity", "sum"), revenue=("revenue", "sum"))
                       .reset_index())
        fig = px.bar(monthly, x="month", y="revenue", template=TEMPLATE,
                     color_discrete_sequence=[ACCENT],
                     labels={"month": "Month", "revenue": "Revenue (UAH)"},
                     hover_data={"quantity": True})
        fig.update_layout(xaxis_title="", yaxis_title="Revenue (UAH)",
                          yaxis_tickformat=",.0f", height=300)
        st.plotly_chart(fig, width="stretch")

    st.divider()
    choice = st.radio(
        "Show the full product card for a wider period:",
        list(_WIDEN_OPTIONS), horizontal=True, key="search_widen_period",
    )
    days = _WIDEN_OPTIONS[choice]
    if not days:
        return

    wide_from = date_to - timedelta(days=days)
    with st.spinner(f"Loading sales since {wide_from:%d.%m.%Y}…"):
        wide = db.load_sales(str(wide_from), str(date_to))
    if not wide.empty and ctx.selected_shops:
        wide = wide[wide["shop_name"].isin(ctx.selected_shops)]
    sub = wide[wide["product_code"] == code] if not wide.empty else wide
    if sub is None or sub.empty:
        st.warning(f"No sales for {choice.lower()} either — since {wide_from:%d.%m.%Y}.")
        return

    st.caption(f"⚠️ Below — data for {wide_from:%d.%m.%Y}–{date_to:%d.%m.%Y}, "
               f"not for the period selected in the sidebar.")
    _render_product_card(wide, code, date_to)


def _render_product_card(df, selected_code, date_to) -> None:
    card = an.product_card_data(df, selected_code)
    if card:

        # ── header ──
        st.subheader(f"SKU {selected_code} — {card['category']}")

        # ── ABC badge ──
        abc_df_search = an.abc_analysis(df)
        abc_row = abc_df_search[abc_df_search["product_code"] == selected_code]
        if not abc_row.empty:
            abc_group = abc_row["abc"].iloc[0]
            if abc_group == "A":
                st.success("🏆 Group A — top product")
            elif abc_group == "B":
                st.warning("📊 Group B")
            else:
                st.info("📦 Group C")
        else:
            st.info("ABC group not determined — widen the date range for a more accurate analysis")

        # ── metrics ──
        # stock for this SKU: across the chain and separately by warehouse
        try:
            stock_all = db.load_stock()
            stock_qty = stock_all[
                stock_all["product_code"] == selected_code
            ]["stock"].sum()
        except Exception:
            stock_qty = None
        try:
            stock_wh = db.load_warehouse_stock()
            stock_wh_code = stock_wh[stock_wh["product_code"] == selected_code]
            stock_wh_by_loc = stock_wh_code.groupby("location_name")["stock"].sum()
            stock_wh_qty = stock_wh_code["stock"].sum()
        except Exception:
            stock_wh_qty = None
            stock_wh_by_loc = pd.Series(dtype=float)

        cm1, cm2, cm3, cm4, cm5, cm6, cm7, cm8 = st.columns(8)
        cm1.metric("Revenue", fmt_uah(card["total_revenue"]))
        cm2.metric("Sold", fmt_qty(card["total_qty"]))
        cm3.metric("Margin", fmt_pct(card["margin"]))
        cm4.metric("Average price", fmt_uah(card["avg_price"]))
        cm5.metric("Shops", f"{card['n_shops']}")
        cm6.metric("Chain-wide", f"{stock_qty:,.0f} pcs" if stock_qty is not None else "—",
                   help="Stock across the chain: warehouses + all shops")
        _whn = list(db.WAREHOUSE_NAMES.values()) + ["", ""]
        cm7.metric(_whn[0] or "Warehouse", f"{stock_wh_by_loc.get(_whn[0], 0):,.0f} pcs" if stock_wh_qty is not None else "—")
        cm8.metric(_whn[1] or "Warehouse 2", f"{stock_wh_by_loc.get(_whn[1], 0):,.0f} pcs" if stock_wh_qty is not None else "—")

        st.divider()

        # ── missing sizes check (light path: this product only) ──
        try:
            abc_search = an.abc_analysis(df)
            abc_row = abc_search[abc_search["product_code"] == selected_code]
            if not abc_row.empty and abc_row.iloc[0]["abc"] in ["A", "B"]:
                receipts_all = db.load_receipts(str(date.today() - timedelta(days=RECEIPTS_LOOKBACK_DAYS)), date_to)
                stock_all = db.load_stock()
                if not receipts_all.empty and not stock_all.empty:
                    missing = an.missing_sizes_for_product(
                        stock_all, receipts_all, selected_code
                    )
                    if missing:
                        st.warning(f"⚠️ Missing sizes: {', '.join(missing)}")
        except Exception as _e:
            # The size check is informational and must not crash the product
            # card; but failing silently would hide a breakage.
            st.caption(f"◽ Size-run check unavailable: {_e}")

        # ── breakdown by item ──
        st.subheader("Items (sizes / colours)")
        by_name = card["by_name"].copy()
        by_name_disp = by_name[["product_name", "revenue", "quantity", "margin", "shops"]].copy()
        by_name_disp.columns = ["Name", "Revenue", "Quantity", "Margin %", "Shops"]
        max_rev_idx = by_name_disp["Revenue"].idxmax()

        def _highlight_top(row):
            return ["background-color: rgba(39,174,96,0.2)" if row.name == max_rev_idx
                    else "" for _ in row]

        st.dataframe(
            by_name_disp.style
            .apply(_highlight_top, axis=1)
            .format({"Revenue": "{:,.0f}", "Quantity": "{:,.0f}", "Margin %": "{:.1f}"}),
            width="stretch", hide_index=True,
        )

        st.divider()

        # ── receipt history ──
        st.subheader("📦 Receipt history")
        try:
            receipts_all = db.load_receipts(str(date.today() - timedelta(days=RECEIPTS_LOOKBACK_DAYS)), date_to)
            receipt_hist = an.receipt_history(receipts_all, product_code=selected_code)

            if receipt_hist.empty:
                st.info("No receipt information for this product in the period.")
            else:
                _rh_tot = receipt_hist[["Units (pcs)", "Total (cost)",
                                        "Total (retail)"]].sum()
                r1, r2, r3 = st.columns(3)
                r1.metric("Total received", fmt_qty(_rh_tot["Units (pcs)"]))
                r2.metric("Amount (cost)",
                          fmt_uah(_rh_tot["Total (cost)"]))
                r3.metric("Amount (retail)", fmt_uah(_rh_tot["Total (retail)"]))

                # Helper column — only to show the difference between the
                # historical price and today's; not needed in the table.
                _rh_today = float(receipt_hist.get(
                    "_cost_sum_today", pd.Series(dtype=float)).sum())
                _rh_show = receipt_hist.drop(
                    columns=["_cost_sum_today"], errors="ignore")
                st.dataframe(
                    _rh_show.style.format(
                        {"Units (pcs)": "{:,.0f}",
                         "Purchase price/pc": "{:,.0f}",
                         "Cost/pc": "{:,.0f}",
                         "Total (cost)": "{:,.0f}",
                         "Total (retail)": "{:,.0f}",
                         "Markup %": "{:.0f}%"},
                        na_rep="—",
                    ),
                    width="stretch", hide_index=True,
                )
                _cap = (
                    "\"To\" — the delivery location (direct receipts into shops are normal). "
                    "**\"Purchase price/pc\"** — the retail price with which the product entered this "
                    "document. **\"Cost/pc\"** is **historical**: the purchase price "
                    "at the time of receipt, not today's catalogue one. "
                    "Both unit prices are quantity-weighted."
                )
                _diff = _rh_tot["Total (cost)"] - _rh_today
                if _rh_today and abs(_diff) >= 1:
                    _cap += (f" At today's catalogue prices the same delivery "
                             f"would cost {fmt_uah(_rh_today)} — "
                             f"a difference of {fmt_uah(abs(_diff))}.")
                st.caption(_cap)
        except Exception as e:
            st.error(f"Error loading receipts: {e}")

        st.divider()

        # ── price history ──
        st.subheader("💹 Retail price history")
        try:
            reprices_card = db.load_reprices("2024-01-01")
            if reprices_card.empty:
                st.caption("No repricing data for 2024+.")
            else:
                waves_card = an.reprice_waves(reprices_card)
                price_hist_card = an.price_history(waves_card, selected_code)

                if price_hist_card.empty:
                    st.caption("No repricing — the price has been stable since the product was added.")
                else:
                    fig_price = go.Figure()
                    x_vals = [price_hist_card["date"].iloc[0]] + price_hist_card["date"].tolist()
                    y_vals = [price_hist_card["old_price"].iloc[0]] + price_hist_card["new_price"].tolist()
                    fig_price.add_trace(go.Scatter(
                        x=x_vals, y=y_vals, mode="lines+markers", line_shape="hv",
                        line=dict(color=ACCENT, width=2), marker=dict(size=7),
                        name="Price",
                        hovertemplate="%{x|%d.%m.%Y}<br>Price: %{y:.0f} UAH<extra></extra>",
                    ))

                    receipts_card_sub = receipts_all[receipts_all["product_code"] == selected_code]
                    if not receipts_card_sub.empty:
                        receipts_by_date = (
                            receipts_card_sub.groupby(receipts_card_sub["receipt_date"].dt.date)
                            ["qty_received"].sum()
                        )
                        # Thin lines without text labels (so they don't overlap
                        # with dozens of receipts) + a separate marker trace with
                        # details on hover.
                        y_min = min(y_vals)
                        y_span = max(y_vals) - y_min if max(y_vals) > y_min else max(y_vals) * 0.1
                        marker_y = y_min - y_span * 0.08
                        for receipt_date in receipts_by_date.index:
                            fig_price.add_vline(
                                x=pd.Timestamp(receipt_date),
                                line_dash="dot", line_color="gray", opacity=0.35,
                            )
                        fig_price.add_trace(go.Scatter(
                            x=[pd.Timestamp(d) for d in receipts_by_date.index],
                            y=[marker_y] * len(receipts_by_date),
                            mode="markers", marker=dict(symbol="triangle-up", size=8, color="gray"),
                            name="Receipts",
                            customdata=receipts_by_date.values,
                            hovertemplate="%{x|%d.%m.%Y}<br>Received: %{customdata:.0f} pcs<extra></extra>",
                        ))

                    fig_price.update_layout(
                        template=TEMPLATE,
                        xaxis_title="Date", yaxis_title="Retail price, UAH",
                        height=350, hovermode="closest",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02),
                    )
                    st.plotly_chart(fig_price, width="stretch")
                    st.caption("Triangles at the bottom of the chart are receipt dates (hover for details).")

                    st.dataframe(
                        price_hist_card.style.format({
                            "old_price": "{:.0f}", "new_price": "{:.0f}", "change_%": "{:.1f}%",
                        }, na_rep="—"),
                        width="stretch", hide_index=True,
                    )
        except Exception as e:
            st.warning(f"Error loading price history: {e}")

        st.divider()

        # ── by colour ──
        st.subheader("🎨 By colour")

        prod_df = df[df["product_code"] == selected_code].copy()
        prod_df["color"] = prod_df["product_name"].apply(an.extract_color)

        by_color = (
            prod_df[prod_df["quantity"] > 0]
            .groupby("color")
            .agg(
                revenue=("revenue", "sum"),
                quantity=("quantity", "sum"),
                gross_profit=("gross_profit", "sum"),
            )
            .reset_index()
        )
        by_color["margin"] = (
            by_color["gross_profit"]
            / by_color["revenue"].replace(0, float("nan")) * 100
        )
        by_color = by_color.sort_values("revenue", ascending=False).reset_index(drop=True)

        if not by_color.empty:
            best_color = by_color.iloc[0]["color"]
            best_rev   = by_color.iloc[0]["revenue"]
            st.success(f"🏆 Best seller: **{best_color}** — {best_rev:,.0f} UAH")

            cc1, cc2 = st.columns([3, 2])
            with cc1:
                fig_color = px.bar(
                    by_color.sort_values("revenue"),
                    x="revenue", y="color", orientation="h",
                    color="margin",
                    color_continuous_scale="RdYlGn",
                    range_color=[30, 80],
                    title="Revenue by colour (UAH)",
                    template=TEMPLATE,
                    labels={"revenue": "Revenue (UAH)", "color": "Colour", "margin": "Margin %"},
                )
                fig_color.update_traces(
                    hovertemplate="<b>%{y}</b><br>%{x:,.0f} UAH<extra></extra>"
                )
                fig_color.update_layout(
                    xaxis_tickformat=",.0f", yaxis_title="",
                    height=max(300, len(by_color) * 32 + 80),
                )
                st.plotly_chart(fig_color, width="stretch")

            with cc2:
                color_disp = by_color[["color", "revenue", "quantity", "margin"]].copy()
                color_disp.columns = ["Colour", "Revenue (UAH)", "Quantity", "Margin %"]
                best_idx = color_disp["Revenue (UAH)"].idxmax()

                def _hl_color(row):
                    return ["background-color: rgba(39,174,96,0.25)" if row.name == best_idx
                            else "" for _ in row]

                st.dataframe(
                    color_disp.style
                    .apply(_hl_color, axis=1)
                    .format({
                        "Revenue (UAH)": "{:,.0f}",
                        "Quantity": "{:,.0f}",
                        "Margin %": "{:.1f}",
                    }),
                    width="stretch", hide_index=True,
                )
        else:
            st.caption("No colour data")

        st.divider()

        # ── by shop ──
        st.subheader("By shop")
        sc1, sc2 = st.columns(2)

        with sc1:
            by_shop = card["by_shop"]
            fig_shop = px.bar(
                by_shop.sort_values("revenue"),
                x="revenue", y="shop_name", orientation="h",
                template=TEMPLATE,
                color_discrete_sequence=[ACCENT],
                labels={"revenue": "Revenue (UAH)", "shop_name": "Shop"},
            )
            fig_shop.update_traces(
                hovertemplate="<b>%{y}</b><br>%{x:,.0f} UAH<extra></extra>"
            )
            fig_shop.update_layout(
                xaxis_title="Revenue (UAH)", yaxis_title="",
                xaxis_tickformat=",.0f", margin=dict(l=0, r=0, t=10, b=0),
            )
            st.plotly_chart(fig_shop, width="stretch")

        with sc2:
            shop_disp = by_shop[["shop_name", "revenue", "quantity", "margin"]].copy()
            shop_disp.columns = ["Shop", "Revenue", "Quantity", "Margin %"]
            totals_row = pd.DataFrame([{
                "Shop": "TOTAL",
                "Revenue": shop_disp["Revenue"].sum(),
                "Quantity": shop_disp["Quantity"].sum(),
                "Margin %": card["margin"],
            }])
            st.dataframe(
                pd.concat([shop_disp, totals_row], ignore_index=True)
                .style.format({"Revenue": "{:,.0f}", "Quantity": "{:,.0f}", "Margin %": "{:.1f}"}),
                width="stretch", hide_index=True,
            )

        st.divider()

        # ── monthly trend ──
        st.subheader("Monthly revenue trend")
        trend = card["trend"]
        if not trend.empty:
            fig_trend = px.line(
                trend, x="period", y="revenue",
                template=TEMPLATE,
                color_discrete_sequence=[ACCENT],
                labels={"period": "Month", "revenue": "Revenue (UAH)"},
                markers=True,
            )
            fig_trend.update_traces(
                hovertemplate="<b>%{x|%b %Y}</b><br>%{y:,.0f} UAH<extra></extra>"
            )
            fig_trend.update_layout(
                xaxis_title="", yaxis_title="Revenue (UAH)",
                yaxis_tickformat=",.0f",
            )
            st.plotly_chart(fig_trend, width="stretch")

        st.divider()

        # ── similar products ──
        st.subheader("Other products in this category (top by revenue)")
        cat_name = card["category"]
        similar = abc_df_search[
            (abc_df_search["category"] == cat_name) &
            (abc_df_search["product_code"] != selected_code)
        ].head(5)[["product_code", "product_name", "revenue", "abc"]].copy()
        if not similar.empty:
            similar["product_name"] = similar["product_name"].str[:60]
            similar.columns = ["Code", "Name", "Revenue", "Group"]
            st.dataframe(
                similar.style.format({"Revenue": "{:,.0f}"}),
                width="stretch", hide_index=True,
            )
        else:
            st.caption("No other products in this category in the selected period")

    else:
        st.warning("No data for this product.")


def _render_category_search(df, date_to) -> None:
    all_categories = sorted(df["category"].dropna().unique().tolist())
    selected_category = st.selectbox("Select a category", options=all_categories, key="category_select")

    card = an.category_card_data(df, selected_category)
    if card:

        st.subheader(f"Category: {selected_category}")

        category_codes = card["by_product"]["product_code"].tolist()
        try:
            stock_all = db.load_stock()
            stock_qty = stock_all[stock_all["product_code"].isin(category_codes)]["stock"].sum()
        except Exception:
            stock_qty = None
        try:
            stock_wh = db.load_warehouse_stock()
            stock_wh_cat = stock_wh[stock_wh["product_code"].isin(category_codes)]
            stock_wh_by_loc = stock_wh_cat.groupby("location_name")["stock"].sum()
            stock_wh_qty = stock_wh_cat["stock"].sum()
        except Exception:
            stock_wh_qty = None
            stock_wh_by_loc = pd.Series(dtype=float)

        cm1, cm2, cm3, cm4, cm5, cm6, cm7, cm8 = st.columns(8)
        cm1.metric("Revenue", fmt_uah(card["total_revenue"]))
        cm2.metric("Sold", fmt_qty(card["total_qty"]))
        cm3.metric("Margin", fmt_pct(card["margin"]))
        cm4.metric("Average price", fmt_uah(card["avg_price"]))
        cm5.metric("SKUs", f"{card['n_products']}")
        cm6.metric("Chain-wide", f"{stock_qty:,.0f} pcs" if stock_qty is not None else "—",
                   help="Stock across the chain: warehouses + all shops")
        _whn = list(db.WAREHOUSE_NAMES.values()) + ["", ""]
        cm7.metric(_whn[0] or "Warehouse", f"{stock_wh_by_loc.get(_whn[0], 0):,.0f} pcs" if stock_wh_qty is not None else "—")
        cm8.metric(_whn[1] or "Warehouse 2", f"{stock_wh_by_loc.get(_whn[1], 0):,.0f} pcs" if stock_wh_qty is not None else "—")

        st.markdown("#### ABC distribution")
        if not card["abc_breakdown"].empty:
            abc_disp = card["abc_breakdown"].copy()
            abc_disp.columns = ["Group", "Items", "Revenue", "Revenue share %"]
            st.dataframe(
                abc_disp.style.format({"Revenue": "{:,.0f}", "Revenue share %": "{:.1f}"}),
                width="stretch", hide_index=True,
            )
        else:
            st.info("Not enough data for ABC distribution")

        st.markdown("#### Distribution by colour")
        if not card["color_breakdown"].empty:
            color_disp = card["color_breakdown"][["colour", "revenue", "quantity", "margin", "share_pct"]].head(15).copy()
            color_disp.columns = ["Colour", "Revenue", "Quantity", "Margin %", "Share %"]
            st.dataframe(
                color_disp.style.format({"Revenue": "{:,.0f}", "Margin %": "{:.1f}", "Share %": "{:.1f}"}),
                width="stretch", hide_index=True,
            )
        else:
            st.info("Colours could not be identified for products in this category")

        st.markdown("#### Top products in category")
        top_disp = card["by_product"].head(20).copy()
        st.dataframe(
            top_disp.style.format({"revenue": "{:,.0f}", "quantity": "{:,.0f}", "profit": "{:,.0f}", "margin": "{:.1f}"}),
            width="stretch", hide_index=True,
        )

        st.markdown("#### By shop")
        shop_disp = card["by_shop"].copy()
        st.dataframe(
            shop_disp.style.format({"revenue": "{:,.0f}", "quantity": "{:,.0f}", "profit": "{:,.0f}", "margin": "{:.1f}"}),
            width="stretch", hide_index=True,
        )

        st.markdown("#### 📦 Receipt history")
        try:
            receipts_all = db.load_receipts(str(date.today() - timedelta(days=RECEIPTS_LOOKBACK_DAYS)), date_to)
            if not receipts_all.empty:
                # Group receipts by category (same regex + aliases as in load_sales)
                receipts_all["receipt_category"] = (
                    receipts_all["product_name"].str.strip().str.lower()
                    .str.extract(r"^([^\d\s]+)", expand=False)
                    .str.strip()
                )
                receipts_all["receipt_category"] = receipts_all["receipt_category"].map(
                    lambda c: db.CATEGORY_ALIASES.get(c, c)
                )
                cat_receipts = receipts_all[
                    receipts_all["receipt_category"] == selected_category.lower()
                ]

                if not cat_receipts.empty:
                    # Monthly aggregation
                    cat_receipts["month"] = pd.to_datetime(cat_receipts["receipt_date"]).dt.to_period("M")
                    monthly = cat_receipts.groupby("month")["qty_received"].sum().reset_index()
                    monthly["month"] = monthly["month"].astype(str)

                    if not monthly.empty:
                        fig_receipts = px.bar(
                            monthly, x="month", y="qty_received",
                            title=f"Receipts of category '{selected_category}' by month",
                            template=TEMPLATE, color_discrete_sequence=[ACCENT],
                            labels={"qty_received": "Units (pcs)", "month": "Month"},
                        )
                        fig_receipts.update_layout(xaxis_title="Period", yaxis_title="Units received")
                        st.plotly_chart(fig_receipts, width="stretch")
                    else:
                        st.info("No receipt data for this category")
                else:
                    st.info("No receipt information for this category in the period")
            else:
                st.info("No receipt data")
        except Exception as e:
            st.error(f"Error loading receipts: {e}")

        st.markdown("#### Monthly trend")
        if not card["trend"].empty:
            fig_trend = px.line(
                card["trend"], x="period", y="revenue",
                template=TEMPLATE, color_discrete_sequence=[ACCENT],
            )
            st.plotly_chart(fig_trend, width="stretch")
    else:
        st.warning("No data for this category in the selected period.")


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    date_from, date_to = ctx.date_from, ctx.date_to
    st.header("Product search")

    search_mode = st.radio("Search mode", ["Product", "Category"], horizontal=True,
                           key="search_mode")

    if search_mode == "Product":
        # Product search deliberately works with an empty df too: if there are no
        # sales in the period, the product catalogue answers (_render_catalog_fallback).
        query = st.text_input(
            "Enter a product code or part of the name",
            placeholder="E.g.: 1606  or  Coat  or  black",
            key="search_query",
        )
        if not query.strip():
            if df.empty:
                st.info("No sales in the selected period — "
                        "search will look for the product in the catalogue.")
            return

        q = query.strip()
        results = _match(df, q)
        if results.empty:
            _render_catalog_fallback(q, date_from, date_to, ctx)
            return

        selected_code = _pick_code(results, key="search_code_select")
        _render_product_card(df, selected_code, date_to)

    elif search_mode == "Category":
        if df.empty:
            st.info("No data for the selected period")
        else:
            _render_category_search(df, date_to)
