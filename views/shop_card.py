# -*- coding: utf-8 -*-
"""Shop card: own period and granularity per shop, GMROI, conversion, repeat customers."""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import db
import analytics as an
from views._shared import ACCENT, TEMPLATE, fmt_pct, fmt_qty, fmt_uah, get_ctx


import numpy as np
from datetime import timedelta
import counters
# Version of the saved result structure. Bump it whenever the set of fields
# in st.session_state[...] changes — otherwise after a code update the page
# would try to read an old result and fail with a KeyError.
SM_RESULT_VERSION = 3


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    date_from, date_to = ctx.date_from, ctx.date_to
    st.header("🎯 Shop indicators")
    st.caption(
        "Each shop opens as a separate card with its own period and its own "
        "dynamics granularity — independent of the sidebar period. Revenue and "
        "profit come from the ERP document layer (as on the \"Overview\" tab), traffic and "
        "conversion from the POS-check layer and visitor counters (as on the \"Conversions\" tab), "
        "GMROI and turnover — a snapshot of current stock against profit for the selected period."
    )

    _sm_branch_stale = db.branch_snapshot_fallback_date()
    if _sm_branch_stale:
        _sm_branch_names = ", ".join(db.SHOP_NAMES[i] for i in db.BRANCH_AGENT_IDS
                                   if i in db.SHOP_NAMES and i in db.SHOP_IDS)
        st.warning(
            f"⚠️ The separate branch database (`{db.BRANCH_DB}`) is not available on the server. Data for "
            f"{_sm_branch_names} is taken from the main database and is frozen as of "
            f"**{pd.to_datetime(_sm_branch_stale):%d.%m.%Y}** — a snapshot at the moment of the "
            "database split, not the current state. The other shops are up to date."
        )

    _sm_shop_names = [db.SHOP_NAMES[i] for i in db.SHOP_IDS]
    _sm_shops_with_counters = {db.SHOP_NAMES[i] for i in counters.SHOPS_WITH_COUNTERS
                               if i in db.SHOP_NAMES}
    _sm_gran_map = {"Month": "M", "Week": "W"}
    _sm_default_from = date_from.replace(day=1) - timedelta(days=178)
    _sm_default_from = _sm_default_from.replace(day=1)

    for _sm_shop in _sm_shop_names:
        with st.expander(f"📍 {_sm_shop}", expanded=False):
            pc1, pc2, pc3, pc4 = st.columns([1.1, 1.1, 1, 1])
            _sm_from = pc1.date_input("From", value=_sm_default_from, key=f"sm_from_{_sm_shop}")
            _sm_to = pc2.date_input("To", value=date_to, key=f"sm_to_{_sm_shop}")
            _sm_gran_label = pc3.selectbox("Dynamics by", list(_sm_gran_map.keys()),
                                           key=f"sm_gran_{_sm_shop}")
            _sm_go = pc4.button("🔎 Calculate", key=f"sm_go_{_sm_shop}", width="stretch")

            _sm_state_key = f"sm_result_{_sm_shop}"
            if _sm_go:
                if _sm_from > _sm_to:
                    st.error('"From" is later than "To".')
                else:
                    with st.spinner(f"Calculating indicators for \"{_sm_shop}\"..."):
                        try:
                            _sm_freq = _sm_gran_map[_sm_gran_label]
                            _sm_n_days = (_sm_to - _sm_from).days + 1
                            _sm_sales_net = db.load_sales(str(_sm_from), str(_sm_to))
                            # Cards are loaded with a one-year "warm-up" before the period start:
                            # without it the first sub-periods would show an understated share of
                            # repeat customers — earlier purchases simply wouldn't be loaded.
                            _sm_cards = db.load_checks_cards(
                                str(_sm_from - timedelta(days=an.REPEAT_LOOKBACK_DAYS)), str(_sm_to))
                            _sm_reprices = db.load_reprices("2024-01-01")
                            _sm_marked = an.marked_down_tovar_ids(_sm_reprices)
                            # Reference price (before markdowns) for "price discipline" —
                            # we compare the same basket at two prices.
                            _sm_refprice = an.reference_price_map(_sm_reprices)
                            _sm_stock = db.load_stock_by_shop()

                            _sm_sales_shop = (_sm_sales_net[_sm_sales_net["shop_name"] == _sm_shop]
                                              if not _sm_sales_net.empty else pd.DataFrame())

                            _sm_rev_profit = an.shop_revenue_profit_series(
                                _sm_sales_net, _sm_shop, _sm_freq) if not _sm_sales_net.empty else pd.DataFrame()
                            _sm_coverage = an.assortment_coverage_series(_sm_sales_net, _sm_freq)
                            _sm_coverage = _sm_coverage[_sm_coverage["shop_name"] == _sm_shop] \
                                if not _sm_coverage.empty else _sm_coverage
                            _sm_discipline = an.price_discipline_series(
                                _sm_sales_net, _sm_refprice, _sm_freq)
                            _sm_discipline = _sm_discipline[_sm_discipline["shop_name"] == _sm_shop] \
                                if not _sm_discipline.empty else _sm_discipline
                            _sm_repeat = an.repeat_customers_series(
                                _sm_cards, _sm_freq, period_from=_sm_from)
                            _sm_repeat = _sm_repeat[_sm_repeat["shop_name"] == _sm_shop] \
                                if not _sm_repeat.empty else _sm_repeat
                            _sm_stock_eff = an.shop_stock_efficiency(
                                _sm_sales_shop, _sm_stock, _sm_shop, _sm_n_days,
                                sales_all_df=_sm_sales_net)
                            # Why exactly it could not be calculated — otherwise "no data"
                            # looks like a breakage, although the reason can be meaningful
                            # (e.g. there is stock, but no sales in the available database).
                            _sm_eff_reason = None
                            if _sm_stock_eff is None:
                                _has_stock = not _sm_stock[
                                    _sm_stock["shop_name"] == _sm_shop].empty
                                if _has_stock and _sm_sales_shop.empty:
                                    _sm_eff_reason = (
                                        "there is stock on the shelf, but not a single sale for this "
                                        "no such period in the available data")
                                elif not _has_stock:
                                    _sm_eff_reason = "no stock at this location"
                                else:
                                    _sm_eff_reason = "could not estimate stock value"

                            _sm_conv = pd.DataFrame()
                            if _sm_shop in _sm_shops_with_counters:
                                _sm_visitors = counters.load_visitors(str(_sm_from), str(_sm_to))
                                _sm_checks_h = db.load_checks_hourly(str(_sm_from), str(_sm_to))
                                _sm_merged = an.merge_traffic_checks(_sm_visitors, _sm_checks_h)
                                _sm_health = an.counter_health(_sm_visitors, _sm_checks_h)
                                if not _sm_merged.empty:
                                    _sm_merged = _sm_merged[_sm_merged["shop_name"] == _sm_shop]
                                    _sm_health = _sm_health[_sm_health["shop_name"] == _sm_shop]
                                    _sm_conv = an.conversion_table(_sm_merged, _sm_health, freq=_sm_freq)

                            # UPT and average check come from the SAME POS-check layer
                            # and do not need the counter — only checks and items.
                            # So they are always calculated: otherwise a shop without a
                            # (working) counter would have no UPT at all, although the data exists.
                            _sm_basket = pd.DataFrame()
                            _sm_checks_d = db.load_checks_daily(str(_sm_from), str(_sm_to))
                            if not _sm_checks_d.empty:
                                _b = _sm_checks_d[_sm_checks_d["shop_name"] == _sm_shop].copy()
                                if not _b.empty:
                                    _b["period"] = pd.to_datetime(_b["date"]).dt.to_period(
                                        _sm_freq).dt.to_timestamp()
                                    _sm_basket = _b.groupby("period", as_index=False).agg(
                                        checks=("checks", "sum"), items=("items", "sum"),
                                        items_socks=("items_socks", "sum"),
                                        revenue=("revenue", "sum"))
                                    _sm_basket["upv"] = _sm_basket["items"] / _sm_basket["checks"]
                                    _sm_basket["upv_no_socks"] = (
                                        (_sm_basket["items"] - _sm_basket["items_socks"])
                                        / _sm_basket["checks"])
                                    _sm_basket["atv"] = _sm_basket["revenue"] / _sm_basket["checks"]

                            # Coverage for the whole period is calculated here (not an average of
                            # monthly values): we need the SKU sets themselves, not their percentages.
                            _sm_pos = _sm_sales_net[_sm_sales_net["quantity"] > 0] \
                                if not _sm_sales_net.empty else pd.DataFrame()
                            _sm_pos_shop = _sm_pos[_sm_pos["shop_name"] == _sm_shop] \
                                if not _sm_pos.empty else pd.DataFrame()

                            # Summary markups are calculated HERE while everything is at hand:
                            # otherwise the page would depend on a helper column in the
                            # saved DataFrame, and after a code change an old result in
                            # session_state would crash the page (KeyError).
                            _d_mi = _d_ma = None
                            if not _sm_pos_shop.empty:
                                _lp = _sm_pos_shop["revenue"] / _sm_pos_shop["quantity"].replace(0, np.nan)
                                _rf = np.maximum(_sm_pos_shop["tovar_id"].map(_sm_refprice).fillna(_lp), _lp)
                                _ca = (_sm_pos_shop["cost_price"] * _sm_pos_shop["quantity"]).sum()
                                if _ca > 0:
                                    _d_mi = ((_rf * _sm_pos_shop["quantity"]).sum() / _ca - 1) * 100
                                    _d_ma = (_sm_pos_shop["revenue"].sum() / _ca - 1) * 100

                            st.session_state[_sm_state_key] = dict(
                                _v=SM_RESULT_VERSION,
                                markup_ref=_d_mi, markup_act=_d_ma,
                                freq=_sm_freq, has_counter=_sm_shop in _sm_shops_with_counters,
                                rev_profit=_sm_rev_profit, coverage=_sm_coverage,
                                discipline=_sm_discipline, repeat=_sm_repeat,
                                stock_eff=_sm_stock_eff, conv=_sm_conv, basket=_sm_basket,
                                eff_reason=_sm_eff_reason,
                                from_=_sm_from, to_=_sm_to,
                                net_codes=set(_sm_pos["product_code"].dropna())
                                    if not _sm_pos.empty else set(),
                                shop_codes=set(_sm_pos_shop["product_code"].dropna())
                                    if not _sm_pos_shop.empty else set(),
                                shop_qty=_sm_pos_shop["quantity"].sum()
                                    if not _sm_pos_shop.empty else 0,
                                sales_shop_pos=_sm_pos_shop.assign(
                                    marked_down=_sm_pos_shop["tovar_id"].isin(_sm_marked),
                                    _ref=_sm_pos_shop["tovar_id"].map(_sm_refprice))
                                    if not _sm_pos_shop.empty else pd.DataFrame(),
                            )
                        except Exception as e:
                            st.error(f"Calculation error: {e}")

            _sm_result = st.session_state.get(_sm_state_key)
            if _sm_result is not None and _sm_result.get("_v") != SM_RESULT_VERSION:
                # The result was calculated by an older version of the code — showing it
                # is unsafe (the set of fields may have changed).
                _sm_result = None
            if _sm_result is None:
                st.caption("Press \"🔎 Calculate\" to build the indicators for the selected period.")
            else:
                st.caption(f"Period: {_sm_result['from_']:%d.%m.%Y} – {_sm_result['to_']:%d.%m.%Y}")

                # ── Revenue and profit ──────────────────────────────────
                rp = _sm_result["rev_profit"]
                if rp.empty:
                    st.info("No document sales for the selected period.")
                else:
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Revenue for the period", fmt_uah(rp["revenue"].sum()))
                    m2.metric("Gross profit", fmt_uah(rp["profit"].sum()))
                    m3.metric("Sold, pcs", fmt_qty(rp["quantity"].sum()))
                    _marg = rp["profit"].sum() / rp["revenue"].sum() * 100 if rp["revenue"].sum() else 0
                    m4.metric("Margin", fmt_pct(_marg))

                    fig_rp = go.Figure()
                    fig_rp.add_bar(x=rp["period"], y=rp["revenue"], name="Revenue",
                                   marker_color=ACCENT, opacity=0.6)
                    fig_rp.add_scatter(x=rp["period"], y=rp["profit"], name="Profit",
                                       mode="lines+markers", line=dict(color="#f0f0f0"))
                    fig_rp.update_layout(template=TEMPLATE, title="Revenue and profit",
                                         margin=dict(l=0, r=0, t=40, b=0), height=320)
                    st.plotly_chart(fig_rp, width="stretch", key=f"sm_fig_rp_{_sm_shop}")

                st.divider()

                # ── Basket: UPT and average check (counter NOT needed) ───
                basket = _sm_result.get("basket")
                conv = _sm_result["conv"]
                _has_conv = conv is not None and not conv.empty
                if basket is not None and not basket.empty:
                    basket = basket.sort_values("period")
                    b_c = basket["checks"].sum()
                    b_i = basket["items"].sum()
                    b_sk = basket["items_socks"].sum()
                    b_rev = basket["revenue"].sum()
                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("Checks", f"{b_c:,.0f}")
                    b2.metric("UPT with socks", f"{(b_i / b_c if b_c else 0):.2f}")
                    b3.metric("UPT without socks", f"{((b_i - b_sk) / b_c if b_c else 0):.2f}")
                    b4.metric("Average check", fmt_uah(b_rev / b_c if b_c else 0))

                    if not _has_conv:
                        # Without a counter, draw at least the UPT dynamics — that is
                        # what the POS-check layer provides on its own.
                        fig_b = go.Figure()
                        fig_b.add_bar(x=basket["period"], y=basket["checks"], name="Checks",
                                      marker_color=ACCENT, opacity=0.5)
                        fig_b.add_scatter(x=basket["period"], y=basket["upv"],
                                          name="UPT with socks", yaxis="y2",
                                          mode="lines+markers", line=dict(color="#4a90d9", dash="dot"))
                        fig_b.add_scatter(x=basket["period"], y=basket["upv_no_socks"],
                                          name="UPT without socks", yaxis="y2",
                                          mode="lines+markers", line=dict(color="#2e9e5b", dash="dot"))
                        fig_b.update_layout(
                            template=TEMPLATE, title="Checks and UPT",
                            xaxis=dict(type="category"), yaxis=dict(title="Checks"),
                            yaxis2=dict(title="Items per check", overlaying="y", side="right"),
                            margin=dict(l=0, r=0, t=40, b=0), height=320,
                        )
                        st.plotly_chart(fig_b, width="stretch", key=f"sm_fig_basket_{_sm_shop}")

                # ── Traffic and conversion (counter needed) ─────────────
                if not _sm_result["has_counter"]:
                    st.caption("◽ This shop has no visitor counter — "
                              "traffic and conversion are unavailable. UPT and average check "
                              "above are calculated from checks and do not need the counter.")
                elif not _has_conv:
                    st.info("No usable counter data for the selected period — "
                            "only checks and UPT above are shown.")
                else:
                    if True:
                        conv = conv.sort_values("period_start")
                        tot_v, tot_c = conv["visitors"].sum(), conv["checks"].sum()
                        c1, c2 = st.columns(2)
                        c1.metric("Visitors", f"{tot_v:,.0f}")
                        c2.metric("Conversion", fmt_pct(tot_c / tot_v * 100 if tot_v else 0))
                        st.caption(
                            f"Conversion is calculated only over days with a usable counter "
                            f"({tot_c:,.0f} checks of them), so the number of checks here may be "
                            "smaller than the overall one above."
                        )

                        fig_conv = go.Figure()
                        fig_conv.add_bar(x=conv["period"], y=conv["visitors"], name="Visitors",
                                        marker_color=ACCENT, opacity=0.5)
                        fig_conv.add_scatter(x=conv["period"], y=conv["conversion_pct"], name="Conversion %",
                                            yaxis="y2", mode="lines+markers", line=dict(color="#f0f0f0"))
                        fig_conv.add_scatter(x=conv["period"], y=conv["upv"], name="UPT with socks",
                                            yaxis="y3", mode="lines+markers", line=dict(color="#4a90d9", dash="dot"))
                        if "upv_no_socks" in conv.columns:
                            fig_conv.add_scatter(x=conv["period"], y=conv["upv_no_socks"],
                                                name="UPT without socks", yaxis="y3",
                                                mode="lines+markers",
                                                line=dict(color="#2e9e5b", dash="dot"))
                        fig_conv.update_layout(
                            template=TEMPLATE, title="Traffic, conversion and UPT",
                            xaxis=dict(type="category"),
                            yaxis=dict(title="Visitors"),
                            yaxis2=dict(title="Conversion %", overlaying="y", side="right"),
                            yaxis3=dict(overlaying="y", side="right", visible=False),
                            margin=dict(l=0, r=0, t=40, b=0), height=320,
                        )
                        st.plotly_chart(fig_conv, width="stretch", key=f"sm_fig_conv_{_sm_shop}")

                st.divider()

                # ── Repeat customers ─────────────────────────────────────
                rep = _sm_result["repeat"]
                if rep.empty:
                    st.caption("◽ No loyalty card data for the selected period.")
                else:
                    rep = rep.sort_values("period")
                    # Weighted totals, not an average of monthly percentages: a month
                    # with 40 checks would otherwise weigh as much as a month with 300.
                    _rep_checks = rep["checks"].sum()
                    _rep_ident = (rep["identified_%"] / 100 * rep["checks"]).sum()
                    _rep_repeat = (rep["repeat_%"].fillna(0) / 100
                                   * (rep["identified_%"] / 100 * rep["checks"])).sum()
                    r1, r2 = st.columns(2)
                    r1.metric("Identified by card",
                              fmt_pct(_rep_ident / _rep_checks * 100 if _rep_checks else 0))
                    # Without any card the share of repeat customers is not "0%" but undefined —
                    # otherwise an online channel that records no cards at all would look
                    # like a shop where nobody comes back.
                    r2.metric("Checks from repeat customers",
                              fmt_pct(_rep_repeat / _rep_ident * 100) if _rep_ident else "—")
                    if not _rep_ident:
                        st.caption(
                            "◽ This location's checks do not record a loyalty card "
                            f"({_rep_checks:,.0f} checks, 0 with a card) — repeat customers "
                            "cannot be measured here."
                        )
                    else:
                        fig_rep = px.line(rep, x="period", y="repeat_%", markers=True,
                                          template=TEMPLATE, title="Share of checks from repeat customers, %",
                                          color_discrete_sequence=[ACCENT])
                        fig_rep.update_layout(margin=dict(l=0, r=0, t=40, b=0), height=280)
                        st.plotly_chart(fig_rep, width="stretch", key=f"sm_fig_rep_{_sm_shop}")
                        st.caption(
                            f"\"Repeat check\" — this card had a previous purchase in the same "
                            f"shop within the last {an.REPEAT_LOOKBACK_DAYS} days. History "
                            "is also loaded from before the period start, so the first months are not understated."
                        )

                st.divider()

                # ── Chain assortment coverage ──────────────────────────
                cov = _sm_result["coverage"]
                if cov.empty:
                    st.caption("◽ Not enough data for assortment coverage.")
                else:
                    cov = cov.sort_values("period")
                    # Coverage for the WHOLE period is a separate calculation, not an average
                    # of monthly values: over a longer window a shop accumulates more SKUs,
                    # and the number for the period is what is comparable across analyses.
                    _cov_shop_codes = set(_sm_result["shop_codes"])
                    _cov_net_codes = set(_sm_result["net_codes"])
                    cv1, cv2 = st.columns(2)
                    cv1.metric("Chain assortment coverage",
                               fmt_pct(len(_cov_shop_codes) / len(_cov_net_codes) * 100
                                       if _cov_net_codes else 0))
                    cv2.metric("Units per SKU",
                               f"{_sm_result['shop_qty'] / len(_cov_shop_codes):.1f}"
                               if _cov_shop_codes else "—")
                    st.caption(f"Cards above are for the whole period ({len(_cov_shop_codes)} SKUs "
                              f"of {len(_cov_net_codes)} in the chain); the chart shows each "
                              "sub-period where both the shop and the chain have a narrower assortment.")
                    fig_cov = px.line(cov, x="period", y="chain_coverage_%", markers=True,
                                      template=TEMPLATE, title="Chain assortment coverage, %",
                                      color_discrete_sequence=[ACCENT])
                    fig_cov.update_layout(margin=dict(l=0, r=0, t=40, b=0), height=280)
                    st.plotly_chart(fig_cov, width="stretch", key=f"sm_fig_cov_{_sm_shop}")

                st.divider()

                # ── Price discipline ───────────────────────────────────────
                disc = _sm_result["discipline"]
                if disc.empty:
                    st.caption("◽ Too little sold in the selected period to calculate price discipline.")
                else:
                    disc = disc.sort_values("period")
                    # Markup for the whole period — from revenue and cost totals,
                    # not an average of monthly percentages (months differ in volume).
                    _d_mi = _sm_result.get("markup_ref")
                    _d_ma = _sm_result.get("markup_act")
                    _d_mi = np.nan if _d_mi is None else _d_mi
                    _d_ma = np.nan if _d_ma is None else _d_ma
                    d1, d2, d3 = st.columns(3)
                    d1.metric("Markup before markdowns", fmt_pct(_d_mi) if pd.notna(_d_mi) else "—")
                    d2.metric("Actual markup", fmt_pct(_d_ma) if pd.notna(_d_ma) else "—")
                    d3.metric("Lost to discounts",
                              f"{_d_mi - _d_ma:.1f} pp" if pd.notna(_d_mi) and pd.notna(_d_ma) else "—")
                    st.caption(
                        "Both markups are calculated over THE SAME units sold: "
                        "\"before markdowns\" — at the starting price, \"actual\" — at the one "
                        "actually charged. So the difference cannot be negative."
                    )
                    fig_disc = go.Figure()
                    fig_disc.add_scatter(x=disc["period"], y=disc["markup_before_markdowns_%"],
                                        name="Markup before markdowns", mode="lines+markers",
                                        line=dict(color="#f0f0f0"))
                    fig_disc.add_scatter(x=disc["period"], y=disc["markup_actual_%"],
                                        name="Actual markup", mode="lines+markers",
                                        line=dict(color=ACCENT))
                    fig_disc.update_layout(template=TEMPLATE, title="Price discipline: initial vs actual markup",
                                           margin=dict(l=0, r=0, t=40, b=0), height=280)
                    st.plotly_chart(fig_disc, width="stretch", key=f"sm_fig_disc_{_sm_shop}")

                st.divider()

                # ── GMROI and stock turnover (snapshot) ──────────────────
                se = _sm_result["stock_eff"]
                if se is None:
                    st.caption("◽ GMROI cannot be calculated: "
                               + (_sm_result.get("eff_reason") or "not enough data")
                               + ".")
                elif pd.notna(se["days_of_supply"]) and se["days_of_supply"] < 7:
                    # Online channels hold only a few units on the balance,
                    # so the GMROI denominator is tiny and gives hundreds instead of units —
                    # formally correct, but not comparable with shops.
                    st.caption(
                        f"◽ GMROI is not shown: only {se['stock_pcs']:,.0f} pcs on the balance "
                        f"({se['days_of_supply']:.1f} days of supply). This is an online channel or a location without "
                        "its own shelf — return on stock here is not comparable with shops."
                    )
                else:
                    st.markdown("##### 📦 GMROI and stock turnover — as of now")
                    st.caption(
                        "This is not a trend but a one-off card: stock is taken as of TODAY "
                        "(there is no stock history by date), while profit is for the selected "
                        "the period above."
                    )
                    g1, g2, g3, g4 = st.columns(4)
                    g1.metric("Stock value, UAH", fmt_uah(se["stock_value_uah"]))
                    g2.metric("Days of supply", f"{se['days_of_supply']:.0f}" if pd.notna(se["days_of_supply"]) else "—")
                    g3.metric("Turns/year", f"{se['turns_per_year']:.2f}" if pd.notna(se["turns_per_year"]) else "—")
                    g4.metric("GMROI", f"{se['GMROI']:.2f}")
                    _cov_cost = se.get("cost_coverage_%")
                    if pd.notna(_cov_cost) and _cov_cost < 99:
                        st.caption(f"⚠️ Cost is known for {_cov_cost:.1f}% of units on the shelf — "
                                  "the rest did not get into capital, so GMROI is slightly overstated.")
                    # Locations whose data ends early (e.g. after a database split):
                    # normalise by the actual window, not by the calendar period.
                    if se.get("window_days") and se["window_days"] < se.get("period_days", 0) - 3:
                        st.caption(
                            f"⚠️ Data for this location ends on {se['last_sale']:%d.%m.%Y}, "
                            f"not at the end of the period. GMROI and turnover are calculated over the "
                            f"actual window ({se['window_days']} days instead of "
                            f"{se['period_days']}), otherwise they would be understated."
                        )

    with st.expander("ℹ️ How this is calculated and why these indicators", expanded=False):
        st.markdown("""
    - **Revenue / profit** — the ERP document layer (as on "Overview"), for the period
      selected for the shop.
    - **Traffic / conversion / UPT** — POS-check layer + visitor counter (as on
      "Conversions"); shown only for shops with a working counter.
    - **Repeat customers** — share of checks belonging to customers with ≥2 paid
      checks in this shop within the same sub-period (the definition is local
      to the selected window, no history outside it is pulled in).
    - **Chain assortment coverage** — what share of all unique SKUs sold by the
      chain in the sub-period was sold by this shop.
    - **Price discipline** — the difference between the markup on NON-marked-down products
      (what is built into the price list) and the actual markup on all sales (what was
      really earned) — how much is given away in discounts/markdowns.
    - **GMROI and stock turnover** — profit for the selected period relative to
      the capital frozen in the shop's CURRENT stock (not historical — there is
      no such history in the database, so this is a snapshot, not dynamics).

    Each shop has its own "From"/"To" and its own dynamics granularity —
    independent of the period selected in the left sidebar.
        """)
