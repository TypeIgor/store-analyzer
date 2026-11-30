# -*- coding: utf-8 -*-
"""Conversions: traffic (visitor counters) × checks, six analysis sub-tabs."""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import db
import analytics as an
from views._shared import (ACCENT, TEMPLATE, _period_label, _shift_years, delta_pct,
                           export_btns, fmt_pct, fmt_uah, get_ctx,
                           prev_period)


import numpy as np
from datetime import timedelta
import counters

def render() -> None:
    ctx = get_ctx()
    date_from, date_to = ctx.date_from, ctx.date_to
    selected_shops = ctx.selected_shops
    st.header("📈 Conversions")
    st.caption(
        "The visitor counter counts all traffic (staff, couriers, repeat entries), "
        "so absolute conversion is always understated relative to the \"true\" one. Look at "
        "dynamics and comparisons between shops, not at absolute percentages."
    )

    _shops_with_counters_names = [db.SHOP_NAMES[i] for i in counters.SHOPS_WITH_COUNTERS
                                  if i in db.SHOP_NAMES]
    _conv_shops = [s for s in selected_shops if s in _shops_with_counters_names]
    _conv_excluded = [s for s in selected_shops if s not in _shops_with_counters_names]

    if _conv_excluded:
        st.info(
            "No visitor counter (not shown on this tab): "
            + ", ".join(_conv_excluded)
        )

    if not _conv_shops:
        st.warning("None of the shops selected in the sidebar has a visitor counter.")
    else:
        cc1, cc2 = st.columns([1, 5])
        with cc1:
            if st.button("🔄 Refresh counters", key="conv_refresh"):
                counters.clear_cache()
                st.cache_data.clear()
                st.rerun()

        conv_visitors = pd.DataFrame()
        conv_checks_h = pd.DataFrame()
        conv_error = None
        try:
            with st.spinner("Loading counter data..."):
                conv_visitors = counters.load_visitors(str(date_from), str(date_to))
        except counters.CountersAPIError as e:
            conv_error = str(e)
            st.error(f"Could not get counter data: {e}")

        try:
            with st.spinner("Loading checks..."):
                conv_checks_h = db.load_checks_hourly(str(date_from), str(date_to))
        except Exception as e:
            st.error(f"Could not load checks: {e}")

        if conv_visitors.empty and conv_error is None:
            st.info("No counter data for the selected period.")

        conv_merged_all = an.merge_traffic_checks(conv_visitors, conv_checks_h)
        conv_health_all = an.counter_health(conv_visitors, conv_checks_h)

        conv_merged = conv_merged_all[conv_merged_all["shop_name"].isin(_conv_shops)].copy() \
            if not conv_merged_all.empty else conv_merged_all
        conv_health = conv_health_all[conv_health_all["shop_name"].isin(_conv_shops)].copy() \
            if not conv_health_all.empty else conv_health_all

        if not conv_health.empty:
            bad = conv_health[~conv_health["status"].isin(["ok", "no_data"])]
            if not bad.empty:
                bad_summary = (
                    bad.groupby(["shop_name", "status"])["date"].agg(["min", "max", "count"])
                    .reset_index()
                )
                with st.expander(
                    f"⚠️ {len(bad)} days excluded from conversion because of counter anomalies",
                    expanded=False,
                ):
                    st.caption(
                        "dead — 0 visitors with paid checks; suspicious_low/high — traffic "
                        "is abnormally low/high relative to the shop's median for that weekday. "
                        "An entry/exit mismatch NO LONGER excludes a day: visitors are counted "
                        "by entries, so an exit-sensor failure does not affect the number."
                    )
                    st.dataframe(bad_summary, width="stretch", hide_index=True)

            # Distinguish "there is no counter at all" from "a few days dropped" —
            # otherwise a shop with 4 missing days out of 75 would look just as
            # alarming as a shop whose counter does not work at all.
            if not conv_health.empty:
                per_shop = conv_health.groupby("shop_name")["status"].agg(
                    total="count", missing=lambda s: (s == "no_data").sum()
                )
                fully_missing = per_shop[per_shop["missing"] == per_shop["total"]]
                partly_missing = per_shop[(per_shop["missing"] > 0)
                                          & (per_shop["missing"] < per_shop["total"])]
                if not fully_missing.empty:
                    st.caption(
                        "🚫 The counter returns no data for the whole period: "
                        + ", ".join(sorted(fully_missing.index))
                    )
                if not partly_missing.empty:
                    details = ", ".join(
                        f"{name} ({int(r['missing'])} of {int(r['total'])} days)"
                        for name, r in partly_missing.iterrows()
                    )
                    st.caption(f"◽ Individual days without a counter response: {details}")

        # Shops with at least one usable day. These are offered in the selection
        # widgets: otherwise the tab could open on a shop with a dead counter
        # and look empty, as if broken.
        _shops_with_data = (
            sorted(conv_health.loc[conv_health["status"] == "ok", "shop_name"].unique())
            if not conv_health.empty else []
        )

        if conv_merged.empty:
            st.info("No data to build conversion for the selected period and shops.")
        else:
            (sub_oglyad, sub_dynamics, sub_compare, sub_seasonality, sub_basket,
             sub_yoy) = st.tabs([
                "Overview", "Dynamics", "Shop comparison", "Seasonality", "Basket and traffic",
                "Year over year & forecast",
            ])

            # ── Overview ────────────────────────────────────────────────────────
            with sub_oglyad:
                by_shop = an.conversion_by_shop(conv_merged, conv_health)
                if by_shop.empty:
                    st.info("Not enough data (all days excluded by counter diagnostics).")
                else:
                    total_visitors = by_shop["visitors"].sum()
                    total_checks = by_shop["checks"].sum()
                    total_revenue = by_shop["revenue"].sum()
                    total_conv = total_checks / total_visitors * 100 if total_visitors else 0
                    total_atv = total_revenue / total_checks if total_checks else 0
                    total_rpv = total_revenue / total_visitors if total_visitors else 0
                    # items are taken from by_shop ('ok' days only). A fallback to
                    # conv_merged used to count items over ALL days, including shops
                    # without a counter whose checks did not enter the denominator,
                    # and overstated items per check.
                    total_items = by_shop["items"].sum()
                    total_upv = total_items / total_checks if total_checks else 0
                    # UPT is calculated TWICE: with and without socks. Socks are cheap
                    # compared to the rest of the assortment, so they raise
                    # "items per check" while adding almost no revenue.
                    total_socks = by_shop["items_socks"].sum() if "items_socks" in by_shop.columns else 0
                    total_upv_ns = (total_items - total_socks) / total_checks if total_checks else 0

                    pf, pt = prev_period(date_from, date_to)
                    prev_bridge = None
                    try:
                        prev_visitors = counters.load_visitors(str(pf), str(pt))
                        prev_checks = db.load_checks_hourly(str(pf), str(pt))
                        prev_merged = an.merge_traffic_checks(prev_visitors, prev_checks)
                        prev_health = an.counter_health(prev_visitors, prev_checks)
                        if not prev_merged.empty:
                            prev_merged = prev_merged[prev_merged["shop_name"].isin(_conv_shops)]
                            prev_health = prev_health[prev_health["shop_name"].isin(_conv_shops)]
                            prev_by_shop = an.conversion_by_shop(prev_merged, prev_health)
                            if not prev_by_shop.empty:
                                prev_bridge = {
                                    "visitors": prev_by_shop["visitors"].sum(),
                                    "checks": prev_by_shop["checks"].sum(),
                                    "revenue": prev_by_shop["revenue"].sum(),
                                    "items": prev_by_shop["items"].sum(),
                                    "items_socks": (prev_by_shop["items_socks"].sum()
                                                    if "items_socks" in prev_by_shop.columns else 0),
                                }
                    except Exception as _e:
                        # Don't crash the tab because of the previous period, but don't
                        # hide the fact that the comparison could not be calculated.
                        st.caption(f"◽ Comparison with the previous period is unavailable: {_e}")

                    def _conv_delta(curr, prev_val):
                        return delta_pct(curr, prev_val) if prev_val else None

                    def _prev(key):
                        return prev_bridge[key] if prev_bridge else None

                    # Derived metrics of the previous period — so that conversion/check/RPV
                    # also have a delta, not just raw traffic and checks.
                    if prev_bridge:
                        _pv, _pc = prev_bridge["visitors"], prev_bridge["checks"]
                        _pr, _pi = prev_bridge["revenue"], prev_bridge["items"]
                        prev_conv = _pc / _pv * 100 if _pv else None
                        prev_atv = _pr / _pc if _pc else None
                        prev_rpv = _pr / _pv if _pv else None
                        prev_upv = _pi / _pc if _pc else None
                        prev_upv_ns = ((_pi - prev_bridge.get("items_socks", 0)) / _pc
                                       if _pc else None)
                    else:
                        prev_conv = prev_atv = prev_rpv = prev_upv = prev_upv_ns = None

                    m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
                    m1.metric("Visitors", f"{total_visitors:,.0f}",
                              _conv_delta(total_visitors, _prev("visitors")))
                    m2.metric("Checks", f"{total_checks:,.0f}",
                              _conv_delta(total_checks, _prev("checks")))
                    m3.metric("Conversion", fmt_pct(total_conv), _conv_delta(total_conv, prev_conv))
                    m4.metric("Average check", fmt_uah(total_atv), _conv_delta(total_atv, prev_atv))
                    m5.metric("Revenue/visitor", fmt_uah(total_rpv), _conv_delta(total_rpv, prev_rpv))
                    m6.metric("UPT with socks", f"{total_upv:.2f}",
                              _conv_delta(total_upv, prev_upv))
                    m7.metric("UPT without socks", f"{total_upv_ns:.2f}",
                              _conv_delta(total_upv_ns, prev_upv_ns))
                    st.caption(
                        f"Socks in checks: {total_socks:,.0f} items of {total_items:,.0f} "
                        f"({total_socks / total_items * 100 if total_items else 0:.1f}%). "
                        "They are much cheaper on average than the rest of the assortment, "
                        "so they raise UPT while adding almost no revenue — that is why both numbers are shown."
                    )

                    # Without this line the numbers here do not match the "Overview" tab,
                    # and it is unclear why: there the whole chain from the document layer,
                    # here only shops with a counter and only usable days.
                    _ok_days = conv_health[conv_health["status"] == "ok"]
                    st.caption(
                        f"Calculation base: **{len(by_shop)} shop(s) with a working counter** "
                        f"({', '.join(by_shop['shop_name'])}) × "
                        f"**{_ok_days['date'].nunique()} usable days**. "
                        "Revenue and checks come from the cash layer (paid checks), not from "
                        "ERP documents — so the total here is smaller than on the \"Overview\" tab, where "
                        "the whole chain is shown."
                    )

                    # ── Automatic findings ─────────────────────────────────────
                    # The main answer to "so what?": the rule engine
                    # (analytics.conversion_insights) finds what would otherwise
                    # have to be spotted by eye across all sub-tabs.
                    _bridge_for_insights = an.revenue_bridge(
                        {"visitors": total_visitors, "checks": total_checks,
                         "revenue": total_revenue},
                        prev_bridge,
                    ) if prev_bridge else None

                    insights = an.conversion_insights(
                        conv_merged, conv_health, _bridge_for_insights,
                        _period_label(date_from, date_to),
                    )
                    if insights:
                        st.markdown("#### 🔎 What the data shows")
                        _style = {
                            "critical":    ("🔴", "#c8102e"),
                            "warning":     ("🟠", "#d98324"),
                            "opportunity": ("🟢", "#2e9e5b"),
                            "info":        ("🔵", "#4a90d9"),
                        }
                        _main = [i for i in insights if i["severity"] != "info"]
                        _extra = [i for i in insights if i["severity"] == "info"]

                        def _render_insight(item):
                            icon, color = _style[item["severity"]]
                            money = (f" &nbsp;·&nbsp; <b>~{item['value']:,.0f} UAH</b>"
                                     if item["value"] else "")
                            st.markdown(
                                f"<div style='border-left:3px solid {color};"
                                f"padding:.35rem .75rem;margin:.35rem 0;"
                                f"background:rgba(255,255,255,.03);'>"
                                f"{icon} <b>{item['title']}</b>{money}<br>"
                                f"<span style='opacity:.85'>{item['detail']}</span><br>"
                                f"<span style='opacity:.6'>→ {item['action']}</span>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )

                        for item in _main:
                            _render_insight(item)
                        if _extra:
                            with st.expander(f"{len(_extra)} more informational observations"):
                                for item in _extra:
                                    _render_insight(item)

                        _ins_df = pd.DataFrame(insights)[
                            ["severity", "title", "detail", "action", "value"]
                        ].rename(columns={"severity": "Importance", "title": "Conclusion",
                                          "detail": "Facts", "action": "What to do",
                                          "value": "Estimate, UAH"})
                        export_btns(_ins_df, "conversion_findings", key="conv_insights")
                        st.divider()

                    if prev_bridge:
                        bridge = _bridge_for_insights or an.revenue_bridge(
                            {"visitors": total_visitors, "checks": total_checks, "revenue": total_revenue},
                            prev_bridge,
                        )
                        pf_lbl, pt_lbl = _period_label(pf, pt), _period_label(date_from, date_to)
                        st.markdown("##### Why revenue changed")

                        # Text conclusion above the chart: a waterfall by itself does not
                        # say WHAT to do about it, and that is the owner's main question.
                        _factors = {
                            "of traffic": bridge["delta_traffic"],
                            "conversions": bridge["delta_conversion"],
                            "average check": bridge["delta_atv"],
                        }
                        _worst = min(_factors, key=_factors.get)
                        _best = max(_factors, key=_factors.get)
                        _dir = "grew" if bridge["delta_total"] >= 0 else "fell"

                        def _signed(v):
                            return f"{'+' if v >= 0 else '−'}{fmt_uah(abs(v))}"

                        st.markdown(
                            f"Revenue **{_dir} by {fmt_uah(abs(bridge['delta_total']))}** "
                            f"({pf_lbl} → {pt_lbl}). "
                            f"The factor that took away the most is **{_worst}** ({_signed(_factors[_worst])}), "
                            f"the factor that added the most is **{_best}** ({_signed(_factors[_best])})."
                        )

                        _deltas = [bridge["delta_traffic"], bridge["delta_conversion"], bridge["delta_atv"]]
                        fig_bridge = go.Figure(go.Waterfall(
                            orientation="v",
                            measure=["absolute", "relative", "relative", "relative", "total"],
                            x=[f"Before<br>{pf_lbl}", "Traffic", "Conversion", "Average check",
                               f"After<br>{pt_lbl}"],
                            y=[bridge["revenue_prev"], *_deltas, bridge["revenue_curr"]],
                            # Labels right on the chart — without them the waterfall shows
                            # only "something changed" without any magnitude.
                            text=[fmt_uah(bridge["revenue_prev"]),
                                  *[f"{'+' if d >= 0 else '−'}{fmt_uah(abs(d))}" for d in _deltas],
                                  fmt_uah(bridge["revenue_curr"])],
                            textposition="outside",
                            connector={"line": {"color": "rgba(200,200,200,0.35)"}},
                            # Growth is green, decline is red.
                            increasing={"marker": {"color": "#2e9e5b"}},
                            decreasing={"marker": {"color": ACCENT}},
                            totals={"marker": {"color": "#6b7785"}},
                        ))
                        fig_bridge.update_layout(
                            template=TEMPLATE, showlegend=False,
                            margin=dict(l=0, r=0, t=30, b=0),
                            yaxis=dict(title="UAH", tickformat=",.0f"),
                        )
                        st.plotly_chart(fig_bridge, width="stretch")
                        st.caption(
                            "Multiplicative decomposition `Revenue = Traffic × Conversion × Average check` "
                            "by the chain-substitution method: the sum of the three factors exactly equals "
                            "the overall revenue change."
                        )

                    st.divider()
                    # The "Traffic and conversion by day" chart lives in
                    # "Dynamics → Daily"; this tab keeps the "who converts how right now" slice.
                    fig_shop_conv = px.bar(
                        by_shop.sort_values("conversion_pct"),
                        x="conversion_pct", y="shop_name", orientation="h",
                        title="Conversion by shop", template=TEMPLATE,
                        color_discrete_sequence=[ACCENT],
                    )
                    fig_shop_conv.update_traces(hovertemplate="<b>%{y}</b><br>%{x:.1f}%<extra></extra>")
                    fig_shop_conv.update_layout(xaxis_title="Conversion %", yaxis_title="",
                                                margin=dict(l=0, r=0, t=40, b=0))
                    st.plotly_chart(fig_shop_conv, width="stretch")

                    disp = by_shop.copy()
                    disp = disp.rename(columns={
                        "shop_name": "Shop", "visitors": "Visitors", "checks": "Checks",
                        "conversion_pct": "Conversion %", "atv": "Average check",
                        "upv": "UPT with socks", "upv_no_socks": "UPT without socks",
                        "rpv": "Revenue/visitor", "revenue": "Revenue",
                    }).drop(columns=["shop_id", "items_socks"], errors="ignore")
                    st.dataframe(
                        disp.style.format({
                            "Visitors": "{:,.0f}", "Checks": "{:,.0f}", "Conversion %": "{:.1f}",
                            "Average check": "{:,.0f}", "UPT with socks": "{:.2f}",
                            "UPT without socks": "{:.2f}",
                            "Revenue/visitor": "{:,.0f}", "Revenue": "{:,.0f}",
                        }),
                        width="stretch", hide_index=True,
                    )
                    export_btns(disp, "conversion_by_shop", key="conv_by_shop")

            # ── Dynamics ─────────────────────────────────────────────────────
            with sub_dynamics:
                gran = st.radio("Granularity",
                                ["Day profile (by hour)", "Daily", "Weekly", "Monthly"],
                                horizontal=True, key="conv_granularity")
                freq_map = {"Day profile (by hour)": "H", "Daily": "D",
                            "Weekly": "W", "Monthly": "M"}
                freq = freq_map[gran]
                if freq == "H":
                    st.caption(
                        "Total traffic and conversion by hour of day over the whole selected period "
                        "(not every hour of every day — that would give hundreds of points on the axis). "
                        "Hours when the shop is closed are hidden. Watch the edge hours: "
                        "traffic before opening with zero conversion is staff coming in "
                        "for the change, and it drags the shop's average conversion down."
                    )

                dyn = an.conversion_table(conv_merged, conv_health, freq=freq)
                if dyn.empty:
                    st.info("No data for the selected granularity.")
                else:
                    # Sort by period_start (machine value), not by the text label:
                    # pandas parses '01.06.2026' as January 6, and '06.2026' not at all,
                    # which made the weekly and monthly charts go out of order.
                    net = dyn.groupby(["period", "period_start"], as_index=False).agg(
                        visitors=("visitors", "sum"), checks=("checks", "sum"), revenue=("revenue", "sum"),
                    ).sort_values("period_start")
                    net["conversion_pct"] = np.where(net["visitors"] > 0, net["checks"] / net["visitors"] * 100, np.nan)

                    # In the day profile 00:00-08:00 and late evening — the shop is closed:
                    # empty columns ate a third of the chart width.
                    if freq == "H":
                        net = net[net["visitors"] > 0]

                    if freq == "D" and len(net) >= 7:
                        net["conversion_rolling_7d"] = net["conversion_pct"].rolling(7, min_periods=1).mean()

                    fig_dyn = go.Figure()
                    fig_dyn.add_bar(x=net["period"], y=net["visitors"], name="Visitors",
                                    marker_color=ACCENT, opacity=0.5)
                    fig_dyn.add_scatter(x=net["period"], y=net["conversion_pct"], name="Conversion %",
                                        yaxis="y2", mode="lines+markers", line=dict(color="#f0f0f0"))
                    if "conversion_rolling_7d" in net.columns:
                        fig_dyn.add_scatter(x=net["period"], y=net["conversion_rolling_7d"],
                                            name="Conversion, rolling 7d", yaxis="y2", mode="lines",
                                            line=dict(color="#4a90d9", dash="dash"))
                    fig_dyn.update_layout(
                        template=TEMPLATE, title=f"Traffic and conversion: {gran.lower()}",
                        xaxis=dict(type="category"),  # labels are already sorted — do not reorder
                        yaxis=dict(title="Visitors"),
                        yaxis2=dict(title="Conversion %", overlaying="y", side="right"),
                        margin=dict(l=0, r=0, t=40, b=0),
                    )
                    st.plotly_chart(fig_dyn, width="stretch")
                    export_btns(net.drop(columns=["period_start"]), f"conversion_dynamics_{freq}", key="conv_dyn")

                    st.divider()
                    st.markdown("##### Heatmap: hour × weekday")
                    heat_metric = st.selectbox(
                        "Metric", ["visitors", "conversion_pct", "checks", "revenue"],
                        format_func=lambda v: {"visitors": "Visitors", "conversion_pct": "Conversion %",
                                               "checks": "Checks", "revenue": "Revenue"}[v],
                        key="conv_heat_metric",
                    )
                    hm = an.hour_weekday_heatmap(conv_merged, conv_health, metric=heat_metric)
                    if hm.empty:
                        st.info("No hourly data (check the period).")
                    else:
                        fig_hm = px.imshow(
                            hm, template=TEMPLATE, aspect="auto",
                            color_continuous_scale=[[0, "#1a2535"], [1, ACCENT]],
                            labels=dict(x="Hour", y="", color=""),
                        )
                        fig_hm.update_layout(margin=dict(l=0, r=0, t=10, b=0))
                        st.plotly_chart(fig_hm, width="stretch")

            # ── Shop comparison ─────────────────────────────────────────
            with sub_compare:
                _bench_options = _shops_with_data or _conv_shops
                bench_shops = st.multiselect("Shops to compare", _bench_options,
                                             default=_bench_options, key="conv_bench_shops")
                if not bench_shops:
                    st.info("Select at least one shop.")
                else:
                    bench_merged = conv_merged[conv_merged["shop_name"].isin(bench_shops)]
                    bench_health = conv_health[conv_health["shop_name"].isin(bench_shops)]

                    bench = an.shop_benchmark(bench_merged, bench_health)
                    if bench.empty:
                        st.info("Not enough data.")
                    else:
                        daily_cmp = an.conversion_table(bench_merged, bench_health, freq="D")
                        # X axis — period_start (real date), otherwise the lines
                        # follow the alphabetical order of labels, not chronology.
                        fig_lines = px.line(
                            daily_cmp.sort_values("period_start"), x="period_start", y="conversion_pct",
                            color="shop_name", template=TEMPLATE, markers=True,
                            labels={"period_start": "", "conversion_pct": "Conversion %", "shop_name": "Shop"},
                        )
                        fig_lines.update_traces(connectgaps=False)
                        fig_lines.update_layout(margin=dict(l=0, r=0, t=10, b=0),
                                                title="Conversion by day")
                        st.plotly_chart(fig_lines, width="stretch")

                        fig_scatter = px.scatter(
                            bench, x="visitors", y="conversion_pct", size="revenue",
                            color="shop_name", template=TEMPLATE, text="shop_name",
                            labels={"visitors": "Traffic", "conversion_pct": "Conversion %",
                                   "shop_name": "Shop"},
                        )
                        fig_scatter.update_traces(textposition="top center")
                        fig_scatter.update_layout(margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
                        st.plotly_chart(fig_scatter, width="stretch")

                        bench_disp = bench.rename(columns={
                            "shop_name": "Shop", "visitors": "Visitors", "checks": "Checks",
                            "conversion_pct": "Conversion %", "atv": "Average check",
                            "upv": "Items/check", "rpv": "Revenue/visitor", "revenue": "Revenue",
                            "z_conversion_pct": "Z-conversion", "z_rpv": "Z-RPV",
                            "z_atv": "Z-check", "z_visitors": "Z-traffic",
                        }).drop(columns=["shop_id"])
                        st.dataframe(
                            bench_disp.style.format({
                                "Visitors": "{:,.0f}", "Checks": "{:,.0f}", "Conversion %": "{:.1f}",
                                "Average check": "{:,.0f}", "Items/check": "{:.2f}",
                                "Revenue/visitor": "{:,.0f}", "Revenue": "{:,.0f}",
                                "Z-conversion": "{:+.2f}", "Z-RPV": "{:+.2f}", "Z-check": "{:+.2f}",
                                "Z-traffic": "{:+.2f}",
                            }),
                            width="stretch", hide_index=True,
                        )
                        export_btns(bench_disp, "shop_comparison", key="conv_bench")

                        st.divider()
                        st.markdown("##### Elasticity of checks to traffic")
                        st.caption(
                            "Coefficient ≈1 — the shop converts any inflow of traffic linearly. "
                            "Noticeably <1 — checks grow more slowly than traffic: a sign that the shop "
                            "hits its throughput limit (tills/staff), and extra traffic "
                            "monetises worse."
                        )
                        elas = an.traffic_elasticity(bench_merged, bench_health)
                        st.dataframe(elas.rename(columns={"shop_name": "Shop"}),
                                    width="stretch", hide_index=True)

                        st.divider()
                        st.markdown("##### Elasticity for a specific product category")
                        st.caption(
                            "The same, but for one category: how its sales react to the flow "
                            "of people in the shop. Regression `log(category items) ~ log(visitors)` "
                            "on daily data. Days when the shop was open but the category did not "
                            "sold, count as true zeros."
                        )
                        try:
                            cat_for_elas = db.load_checks_by_category(str(date_from), str(date_to))
                            if not cat_for_elas.empty:
                                cat_for_elas = cat_for_elas[
                                    cat_for_elas["shop_name"].isin(bench_shops)]
                        except Exception as e:
                            cat_for_elas = pd.DataFrame()
                            st.error(f"Could not load sales by category: {e}")

                        if cat_for_elas.empty:
                            st.info("No category data for the selected period.")
                        else:
                            # Categories with the largest volume go to the top: on
                            # them the regression has a chance to be meaningful.
                            cat_volume = (cat_for_elas.groupby("category")["items"].sum()
                                          .sort_values(ascending=False))
                            cat_options = cat_volume.index.tolist()
                            elas_cat = st.selectbox(
                                "Category", cat_options, key="conv_elas_cat",
                                format_func=lambda c: f"{c} ({int(cat_volume[c])} items)",
                            )
                            ce = an.category_traffic_elasticity(
                                cat_for_elas, bench_merged, bench_health, elas_cat)
                            if ce.empty:
                                st.info("Not enough data for this category.")
                            else:
                                st.dataframe(
                                    ce.style.format({"elasticity": "{:.2f}", "R2": "{:.2f}"}),
                                    width="stretch", hide_index=True,
                                )
                                net_row = ce[ce["Shop"] == "Chain (all shops)"]
                                if not net_row.empty and net_row.iloc[0]["reliable"]:
                                    e = net_row.iloc[0]["elasticity"]
                                    if e >= 1.15:
                                        verdict = (f"**{e:.2f}** — sales grow **faster** than "
                                                   "flow: on busy days this category is bought "
                                                   "disproportionately more, looks like an impulse purchase.")
                                    elif e >= 0.8:
                                        verdict = (f"**{e:.2f}** — sales grow almost **proportionally** "
                                                   'flow: the category "rides on traffic".')
                                    else:
                                        verdict = (f"**{e:.2f}** — sales depend weakly on the flow: "
                                                   "people come for this category **on purpose**, "
                                                   "and extra visitors barely add to its sales.")
                                    st.markdown(f"Chain-wide: {verdict}")
                                else:
                                    st.caption(
                                        "No relationship visible in the data (R² below 0.1) — the coefficient for "
                                        "for this category should not be read. Try a category with "
                                        "a larger volume or a wider period."
                                    )
                                st.caption(
                                    'Rows with "reliable = False" are either too few days '
                                    f"(< {an.CATEGORY_ELASTICITY_MIN_DAYS}), or R² < 0.1: "
                                    "the coefficient is formally calculated there, but there is no relationship in the data."
                                )
                                export_btns(ce, f"elasticity_{elas_cat}", key="conv_elas_cat_exp")

            # ── Seasonality ───────────────────────────────────────────────────
            with sub_seasonality:
                # Offer only shops with usable data; if there are none —
                # keep the full list, and the blocks below will say "not enough data".
                _seas_options = _shops_with_data or _conv_shops
                seas_shop = st.selectbox("Shop", _seas_options, key="conv_seas_shop")
                seas_merged = conv_merged[conv_merged["shop_name"] == seas_shop]
                seas_health = conv_health[conv_health["shop_name"] == seas_shop]

                seas = an.traffic_seasonality(seas_merged, seas_health)

                # A monthly index only makes sense when the period has several months.
                # For "this month" all 12 values = 1.0, and the chart is a flat line
                # that is easy to mistake for a real "no seasonality" conclusion.
                n_months_in_period = (
                    pd.to_datetime(seas_merged["date"]).dt.to_period("M").nunique()
                    if not seas_merged.empty else 0
                )
                month_reliable = seas_shop not in seas.get("insufficient_months", [])

                col_m, col_w = st.columns(2)
                with col_m:
                    # Months missing from the period get a placeholder index of 1.0.
                    # If they are the majority, the chart becomes 12 identical
                    # bars that read as "no seasonality", although it really
                    # means "no data". So below 6 months we don't draw it.
                    if not month_reliable:
                        st.info(
                            f"Monthly seasonality unavailable: the period has {n_months_in_period} "
                            "calendar months, while the index needs at least 6. "
                            "Widen the period in the sidebar to include more counter history."
                        )
                    elif not seas["by_month"].empty:
                        months_present = sorted(
                            pd.to_datetime(seas_merged["date"]).dt.month.unique()
                        ) if not seas_merged.empty else []
                        by_month = seas["by_month"]
                        if months_present:
                            by_month = by_month[by_month["month"].isin(months_present)]
                        fig_m = go.Figure()
                        fig_m.add_bar(x=by_month["month"], y=by_month["traffic_index"],
                                     name="Traffic", marker_color=ACCENT)
                        fig_m.add_scatter(x=by_month["month"], y=by_month["conversion_index"],
                                          name="Conversion", mode="lines+markers", line=dict(color="#f0f0f0"))
                        fig_m.add_hline(y=1.0, line_dash="dot", line_color="rgba(240,240,240,0.35)")
                        fig_m.update_layout(template=TEMPLATE, title="Seasonality by month (index=1.0 — normal)",
                                            margin=dict(l=0, r=0, t=40, b=0), xaxis=dict(dtick=1))
                        st.plotly_chart(fig_m, width="stretch")
                with col_w:
                    if not seas["by_weekday"].empty:
                        fig_w = go.Figure()
                        fig_w.add_bar(x=seas["by_weekday"]["weekday"], y=seas["by_weekday"]["traffic_index"],
                                     name="Traffic", marker_color=ACCENT)
                        fig_w.add_scatter(x=seas["by_weekday"]["weekday"], y=seas["by_weekday"]["conversion_index"],
                                          name="Conversion", mode="lines+markers", line=dict(color="#f0f0f0"))
                        fig_w.add_hline(y=1.0, line_dash="dot", line_color="rgba(240,240,240,0.35)")
                        fig_w.update_layout(template=TEMPLATE, title="Seasonality by weekday",
                                            margin=dict(l=0, r=0, t=40, b=0))
                        st.plotly_chart(fig_w, width="stretch")

                # The "Seasonality by hour" chart is not shown here: it would show
                # the same as "Dynamics → Day profile", only in indices instead of
                # absolute numbers.

                st.divider()
                st.markdown("##### Non-trading hours: traffic that drags conversion down")
                st.caption(
                    "Hours when the counter counts people but the shop is not actually selling — "
                    "staff coming in for a shift before opening, cleaning after closing. "
                    "This traffic is in the denominator and drags conversion down."
                )
                nt = an.non_trading_hours(seas_merged, seas_health)
                impact = an.conversion_excluding_non_trading(seas_merged, seas_health)
                if nt.empty:
                    st.info("All hours with traffic are trading hours — no extraneous traffic detected.")
                else:
                    c_nt, c_imp = st.columns([1, 1])
                    with c_nt:
                        st.dataframe(nt.style.format({"traffic": "{:,.0f}"}),
                                     width="stretch", hide_index=True)
                    with c_imp:
                        if not impact.empty:
                            row = impact.iloc[0]
                            st.metric(
                                "Conversion over trading hours only",
                                f"{row['conversion_trading_hours_pct']:.1f}%",
                                f"{row['diff_pp']:+.1f} pp vs raw "
                                f"({row['conversion_raw_pct']:.1f}%)",
                            )
                            st.caption(
                                f"Off-hours: {row['off_hours_traffic']:,.0f} visitors "
                                f"= {row['traffic_share_pct']:.1f}% of the shop's total traffic."
                            )

                st.divider()
                st.markdown("##### Weak hours: where conversion drops significantly")
                st.caption(
                    "Slot = **hour of day** across all days of the period. A \"weekday × hour\" "
                    "breakdown is deliberately not used: such a slot typically has only a handful "
                    "of checks, and the conversion percentage becomes noise — producing spurious "
                    "\"dips\" far below the average. "
                    "Only hours where the shortfall is **not explained by chance** are shown: "
                    f"at least {an.MIN_EXPECTED_CHECKS} checks were expected, and the deviation "
                    "passes a Poisson test with a multiple-comparisons correction."
                )
                lost = an.lost_revenue_by_hour(seas_merged, seas_health)
                if lost.empty:
                    st.info(
                        "No significant dips: no trading hour lags behind the shop's average "
                        "by enough that it can't be explained by chance. "
                        "Widen the period — weak hours show up over a longer history."
                    )
                else:
                    # The "traffic" column is here on purpose: you can see the traffic
                    # right next to it and judge whether a dip falls on a busy hour.
                    lost_disp = lost.rename(columns={
                        "traffic": "Traffic",
                        "revenue_potential": "Potential, UAH",
                        "conversion_slot_pct": "Hour conversion %",
                        "shop_avg_pct": "Shop average %",
                        "checks": "Checks actual", "expected": "Checks expected",
                        "days": "Days",
                    })
                    st.dataframe(
                        lost_disp.style.format({
                            "Traffic": "{:,.0f}",
                            "Potential, UAH": "{:,.0f}",
                            "Hour conversion %": "{:.1f}",
                            "Shop average %": "{:.1f}",
                            "Checks expected": "{:,.0f}",
                        }),
                        width="stretch", hide_index=True,
                    )
                    st.caption(
                        f"Total: {fmt_uah(lost['revenue_potential'].sum())} — an estimate of \"if these "
                        "hours converted at the shop's average level\". This is a pointer to where it is "
                        "worth watching, not a guaranteed amount."
                    )
                    export_btns(lost, "weak_hours", key="conv_lost")

            # ── Basket and traffic ───────────────────────────────────────────────
            with sub_basket:
                corr = an.traffic_vs_basket(conv_merged, conv_health)
                if corr.empty:
                    st.info("Not enough data.")
                else:
                    st.markdown("##### Correlation: daily traffic ↔ average items per check")
                    st.caption(
                        "Significance is a rough estimate (|r| > 2/√n), not a strict statistical test. "
                        "With few days (n<15-20) the correlation is unreliable."
                    )
                    st.dataframe(
                        corr.rename(columns={"shop_name": "Shop", "n": "Days",
                                             "correlation": "Correlation", "significant": "Significant"}),
                        width="stretch", hide_index=True,
                    )

                    scatter_shop = st.selectbox("Shop for details", corr["shop_name"].tolist(),
                                                key="conv_basket_shop")
                    detail = conv_merged[conv_merged["shop_name"] == scatter_shop]
                    ok_dates = conv_health[(conv_health["shop_name"] == scatter_shop)
                                           & (conv_health["status"] == "ok")]["date"]
                    if "hour" in detail.columns:
                        detail = detail.groupby(["date"], as_index=False).agg(
                            visitors=("visitors", "sum"), checks=("checks", "sum"), items=("items", "sum"),
                        )
                    detail = detail[detail["date"].isin(ok_dates)]
                    detail["upv"] = np.where(detail["checks"] > 0, detail["items"] / detail["checks"], np.nan)
                    detail = detail.dropna(subset=["visitors", "upv"])

                    if detail.empty:
                        st.info("Not enough data for details.")
                    else:
                        fig_sc = px.scatter(
                            detail, x="visitors", y="upv",
                            template=TEMPLATE, color_discrete_sequence=[ACCENT],
                            labels={"visitors": "Visitors per day", "upv": "Items per average check"},
                        )
                        if len(detail) >= 3 and detail["visitors"].std() > 0:
                            slope, intercept = np.polyfit(detail["visitors"], detail["upv"], 1)
                            xs = np.linspace(detail["visitors"].min(), detail["visitors"].max(), 20)
                            fig_sc.add_scatter(x=xs, y=slope * xs + intercept, mode="lines",
                                               name="Trend", line=dict(color="#f0f0f0", dash="dash"))
                        fig_sc.update_layout(margin=dict(l=0, r=0, t=10, b=0))
                        st.plotly_chart(fig_sc, width="stretch")

            # ── Year over year & forecast ────────────────────────────────────────
            with sub_yoy:
                st.markdown("##### Traffic vs the same period last year")
                st.caption(
                    "Only days when the counter worked **in both years at the same time** are counted — "
                    "if last year the counter was silent for part of the period, those days are excluded from both "
                    "sides of the comparison, not just one. Otherwise fewer days last year "
                    "would look like a \"traffic decline\", although only data completeness fell."
                )
                yoy_from, yoy_to = _shift_years(date_from, -1), _shift_years(date_to, -1)
                try:
                    with st.spinner("Loading last year's counter data..."):
                        yoy_visitors = counters.load_visitors(str(yoy_from), str(yoy_to))
                    yoy_checks = db.load_checks_hourly(str(yoy_from), str(yoy_to))
                    yoy_merged_prev = an.merge_traffic_checks(yoy_visitors, yoy_checks)
                    yoy_health_prev = an.counter_health(yoy_visitors, yoy_checks)
                except counters.CountersAPIError as e:
                    yoy_merged_prev, yoy_health_prev = pd.DataFrame(), pd.DataFrame()
                    st.error(f"Could not get last year's counter data: {e}")

                yoy = an.traffic_yoy(conv_merged, conv_health, yoy_merged_prev, yoy_health_prev)
                yoy_reliable = yoy[yoy["matched_days"] >= an.YOY_MIN_MATCHED_DAYS]
                yoy_thin = yoy[yoy["matched_days"] < an.YOY_MIN_MATCHED_DAYS]
                _yoy_all_shops = set(_conv_shops)
                _yoy_no_overlap = sorted(_yoy_all_shops - set(yoy["shop_name"]))

                if yoy_reliable.empty:
                    st.info(
                        "No shops with enough shared usable days "
                        f"(≥ {an.YOY_MIN_MATCHED_DAYS} required) in both periods: "
                        f"{str(yoy_from)}–{str(yoy_to)} vs {str(date_from)}–{str(date_to)}."
                    )
                else:
                    total_curr = yoy_reliable["visitors_curr"].sum()
                    total_prev = yoy_reliable["visitors_prev"].sum()
                    total_delta = (total_curr - total_prev) / total_prev * 100 if total_prev else None
                    mt1, mt2, mt3 = st.columns(3)
                    mt1.metric(f"Visitors {_period_label(date_from, date_to)}", f"{total_curr:,.0f}")
                    mt2.metric(f"Visitors {_period_label(yoy_from, yoy_to)}", f"{total_prev:,.0f}")
                    mt3.metric("Year-over-year change",
                              f"{total_delta:+.1f}%" if total_delta is not None else "—")
                    st.caption(
                        f"Sum over {len(yoy_reliable)} shop(s) with a reliable match "
                        f"({', '.join(yoy_reliable['shop_name'])})."
                    )

                    yoy_disp = yoy_reliable.rename(columns={
                        "shop_name": "Shop", "visitors_curr": "Visitors now",
                        "visitors_prev": "Visitors last year", "delta_pct": "Change %",
                        "matched_days": "Shared days", "conversion_curr_pct": "Conversion now %",
                        "conversion_prev_pct": "Conversion last year %",
                    })
                    st.dataframe(
                        yoy_disp.style.format({
                            "Visitors now": "{:,.0f}", "Visitors last year": "{:,.0f}",
                            "Change %": "{:+.1f}", "Conversion now %": "{:.1f}",
                            "Conversion last year %": "{:.1f}",
                        }),
                        width="stretch", hide_index=True,
                    )

                    fig_yoy = go.Figure()
                    fig_yoy.add_bar(x=yoy_reliable["shop_name"], y=yoy_reliable["visitors_prev"],
                                    name=_period_label(yoy_from, yoy_to), marker_color="#6b7785")
                    fig_yoy.add_bar(x=yoy_reliable["shop_name"], y=yoy_reliable["visitors_curr"],
                                    name=_period_label(date_from, date_to), marker_color=ACCENT)
                    fig_yoy.update_layout(template=TEMPLATE, barmode="group",
                                          yaxis_title="Visitors",
                                          margin=dict(l=0, r=0, t=10, b=0))
                    st.plotly_chart(fig_yoy, width="stretch")
                    export_btns(yoy_disp, "traffic_yoy", key="conv_yoy")

                if not yoy_thin.empty or _yoy_no_overlap:
                    names = sorted(set(yoy_thin["shop_name"]) | set(_yoy_no_overlap))
                    st.caption(
                        f"Not enough shared usable days for comparison: {', '.join(names)} "
                        "(the counter may not have been running at that time last year)."
                    )

                st.divider()
                st.markdown("##### Traffic forecast for next week")
                st.caption(
                    "Not a time series and not a model — average traffic for the same weekday "
                    "over the last 8 weeks of usable data. Deliberately simple: a more complex model "
                    "would give false precision where the counter history is shorter than a year. "
                    'Forecast from "n" — the day right after the end of the selected period.'
                )
                fc_shop = st.selectbox("Shop", _shops_with_data or _conv_shops, key="conv_fc_shop")
                fc = an.forecast_traffic_next_week(
                    conv_merged[conv_merged["shop_name"] == fc_shop],
                    conv_health[conv_health["shop_name"] == fc_shop],
                    start_date=date_to + timedelta(days=1),
                )
                if fc.empty or fc["forecast_visitors"].isna().all():
                    st.info("Not enough history to forecast this shop.")
                else:
                    fc_disp = fc.copy()
                    fc_disp["Date"] = fc_disp["date"].dt.strftime("%d.%m (%a)")
                    fig_fc = go.Figure()
                    colors = [ACCENT if r else "#6b7785" for r in fc_disp["reliable"]]
                    fig_fc.add_bar(x=fc_disp["Date"], y=fc_disp["forecast_visitors"],
                                   marker_color=colors,
                                   text=[f"{v:,.0f}" if pd.notna(v) else "—"
                                        for v in fc_disp["forecast_visitors"]],
                                   textposition="outside")
                    fig_fc.update_layout(template=TEMPLATE, showlegend=False,
                                         yaxis_title="Expected visitors",
                                         margin=dict(l=0, r=0, t=10, b=20))
                    st.plotly_chart(fig_fc, width="stretch")
                    if (~fc_disp["reliable"]).any():
                        st.caption(
                            "Grey — days with fewer than 3 observations of that weekday in "
                            "8 weeks: the forecast is approximate."
                        )
                    export_btns(
                        fc_disp[["shop_name", "date", "weekday", "forecast_visitors", "n_obs", "reliable"]],
                        "traffic_forecast", key="conv_forecast",
                    )

                st.divider()
                st.markdown("##### What markdowns bring: new buyers or bigger baskets")
                st.markdown(
                    "Conversion only shows **how many people bought** — but not how much each "
                    "took. So the main quantity here is **items per visitor**: how many "
                    "units of goods fall on one person who entered the shop.\n\n"
                    "> Example: 100 visitors, 5 checks, 10 items sold. "
                    "Conversion = 5%, but **items per visitor = 10 / 100 = 0.10**, "
                    "i.e. one item for every 10 people.\n\n"
                    "The indicator has two parts — "
                    "`items per visitor = conversion × items per check` — and it is these "
                    "the comparison answers the main question:"
                )
                st.markdown(
                    "- conversion **grew** while the basket stayed the same → the discount brought **new buyers**\n"
                    "- conversion **the same** while the basket got deeper → the same people **buy more**\n"
                    "- both grew → the discount produced both effects"
                )
                st.caption(
                    "A day is considered \"in the markdown shadow\" if the shop had a markdown during "
                    "the previous 7 days. This describes a coincidence in time, NOT proof of causality: discounts "
                    "are often applied exactly to goods that were already selling poorly."
                )
                try:
                    reprices_raw = db.load_reprices(str(date_from - timedelta(days=60)))
                except Exception as e:
                    reprices_raw = pd.DataFrame()
                    st.error(f"Could not load repricing: {e}")

                md = an.markdown_basket_effect(reprices_raw, conv_merged, conv_health)
                if md.empty:
                    st.info(
                        "Not enough data: either there are no markdowns in the period, or no days outside "
                        "their shadow. Widen the period in the sidebar."
                    )
                else:
                    md_ok = md[md["enough_data"]]
                    md_thin = md[~md["enough_data"]]

                    if md_ok.empty:
                        st.info(
                            f"Not enough data for any shop: at least "
                            f"{an.MARKDOWN_MIN_ITEMS} items and {an.MARKDOWN_MIN_DAYS} days are needed "
                            "in both groups (in the markdown shadow and outside it)."
                        )
                    else:
                        md_disp = md_ok.rename(columns={
                            "conversion_markdown_pct": "Conversion: markdown %",
                            "conversion_regular_pct": "Conversion: regular %",
                            "conv_diff_pp": "Conv. difference, pp",
                            "conv_significant": "Conv. significant",
                            "items_per_check_markdown": "Items/check: markdown",
                            "items_per_check_regular": "Items/check: regular",
                            "check_diff_pct": "Check difference %",
                            "check_significant": "Check significant",
                            "IPV_markdown": "Items/visitor: markdown",
                            "IPV_regular": "Items/visitor: regular",
                            "IPV_diff_pct": "Items/visitor: difference %",
                            "IPV_significant": "Significant difference",
                            "days_markdown": "Days in shadow", "days_regular": "Reg. days",
                        }).drop(columns=["shadow_days_share_pct", "enough_data"])
                        st.dataframe(
                            md_disp.style.format({
                                "Conversion: markdown %": "{:.1f}", "Conversion: regular %": "{:.1f}",
                                "Conv. difference, pp": "{:+.1f}",
                                "Items/check: markdown": "{:.2f}", "Items/check: regular": "{:.2f}",
                                "Check difference %": "{:+.1f}",
                                "Items/visitor: markdown": "{:.3f}",
                                "Items/visitor: regular": "{:.3f}",
                                "Items/visitor: difference %": "{:+.1f}",
                            }),
                            width="stretch", hide_index=True,
                        )

                        # Automatic reading of the breakdown — the reason the metric
                        # was added: the table alone does not say which factor worked.
                        verdicts = []
                        for _, r in md_ok.iterrows():
                            if not r["IPV_significant"]:
                                continue
                            conv_up = r["conv_significant"] and r["conv_diff_pp"] > 0
                            chk_up = r["check_significant"] and (r["check_diff_pct"] or 0) > 0
                            grew = r["IPV_diff_pct"] > 0
                            if conv_up and chk_up:
                                what = "both factors worked: **more buyers and a deeper basket**"
                            elif conv_up:
                                what = "these are **new buyers** — their basket is no bigger than usual"
                            elif chk_up:
                                what = "it is a **deeper basket** of the same buyers, not an inflow of new ones"
                            else:
                                what = ("neither of the two factors alone gives a significant difference — "
                                        "the effect is spread between them")
                            verdicts.append(
                                f"- **{r['Shop']}**: in the markdown shadow items per visitor are "
                                f"{abs(r['IPV_diff_pct']):.0f}% {'higher' if grew else 'lower'} — "
                                f"{what}."
                            )
                        if verdicts:
                            st.markdown("\n".join(verdicts))

                        # The method's main limitation, and it is not cosmetic: when
                        # markdowns run almost continuously, only a handful of
                        # "regular" days remain, and they may be not a random
                        # sample but a specific chunk of the season.
                        thin_base = md_ok[md_ok["shadow_days_share_pct"] >= 80]
                        if not thin_base.empty:
                            worst = thin_base.sort_values(
                                "shadow_days_share_pct", ascending=False).iloc[0]
                            with st.expander(
                                f"⚠️ How far these numbers can be trusted: in {len(thin_base)} "
                                f"shop(s) markdowns are almost continuous",
                                expanded=True,
                            ):
                                st.markdown(
                                    "You have markdowns almost every day, so most days "
                                    'falls "into the shadow", leaving only a handful as regular days. '
                                    f"Most pronounced — **{worst['Shop']}**: "
                                    f"{worst['shadow_days_share_pct']:.0f}% of days in the shadow, "
                                    f"leaving only "
                                    f"**{int(worst['days_regular'])} regular days** for comparison versus "
                                    f"{int(worst['days_markdown'])} in the shadow.\n\n"
                                    "Why it matters: such a comparison base is thin and may be "
                                    "**systematically different**, not a random sample — "
                                    "for example, if it is only the start of the season, when there is no "
                                    "sales, demand and assortment there are objectively different. "
                                    "Then the difference in the table reflects not the discount effect, "
                                    "but the difference between periods.\n\n"
                                    "**How to read:** a difference marked as significant is more reliable "
                                    "as insignificant, but even then it remains a description of a coincidence in "
                                    "time. To draw a conclusion about the cause, you need a period "
                                    "with a noticeable share of days without markdowns."
                                )
                                st.dataframe(
                                    thin_base[["Shop", "shadow_days_share_pct",
                                               "days_markdown", "days_regular"]].rename(columns={
                                        "shadow_days_share_pct": "Days in shadow, %",
                                        "days_markdown": "Days in shadow", "days_regular": "Regular days",
                                    }).style.format({"Days in shadow, %": "{:.0f}"}),
                                    width="stretch", hide_index=True,
                                )
                        export_btns(md_ok, "markdown_basket", key="conv_md_shop")

                    if not md_thin.empty:
                        st.caption(
                            "Not enough data for: "
                            + ", ".join(md_thin["Shop"])
                            + f" (≥ {an.MARKDOWN_MIN_ITEMS} items and "
                              f"≥ {an.MARKDOWN_MIN_DAYS} days in both groups are required)."
                        )

                # ── Breakdown by category ─────────────────────────────────────
                st.markdown("###### By product category")
                st.caption(
                    "Here the \"markdown shadow\" is specific to each category: a T-shirt markdown puts in the shadow "
                    "only T-shirts of the same shop, not the whole assortment. The denominator is "
                    "the shop's visitors, so the indicator reads as \"this many units of this "
                    'category per visitor".'
                )
                try:
                    cat_checks = db.load_checks_by_category(str(date_from), str(date_to))
                    if not cat_checks.empty:
                        cat_checks = cat_checks[cat_checks["shop_name"].isin(_conv_shops)]
                except Exception as e:
                    cat_checks = pd.DataFrame()
                    st.error(f"Could not load sales by category: {e}")

                cat_md = an.markdown_effect_by_category(
                    reprices_raw, cat_checks, conv_merged, conv_health)
                if cat_md.empty:
                    st.info("No categories with both markdowns and days outside their shadow.")
                else:
                    cat_ok = cat_md[cat_md["enough_data"]]
                    cat_thin = cat_md[~cat_md["enough_data"]]
                    if cat_ok.empty:
                        st.info(
                            f"No category reached the minimum ({an.MARKDOWN_MIN_ITEMS} items "
                            f"and {an.MARKDOWN_MIN_DAYS} days in both groups). "
                            "Widen the period — there is always less data per category than per shop."
                        )
                    else:
                        cat_disp = cat_ok.rename(columns={
                            "IPV_markdown": "Items/visitor: markdown",
                            "IPV_regular": "Items/visitor: regular",
                            "IPV_diff_pct": "Items/visitor: difference %", "IPV_significant": "Significant difference",
                            "items_per_check_markdown": "Items/check: markdown",
                            "items_per_check_regular": "Items/check: regular",
                            "check_diff_pct": "Check difference %",
                            "items_markdown": "Items in shadow", "items_regular": "Items regular",
                            "days_markdown": "Days in shadow", "days_regular": "Reg. days",
                        }).drop(columns=["enough_data"])
                        st.dataframe(
                            cat_disp.style.format({
                                "Items/visitor: markdown": "{:.4f}",
                                "Items/visitor: regular": "{:.4f}",
                                "Items/visitor: difference %": "{:+.1f}",
                                "Items/check: markdown": "{:.2f}", "Items/check: regular": "{:.2f}",
                                "Check difference %": "{:+.1f}",
                            }),
                            width="stretch", hide_index=True,
                        )
                        sig = cat_ok[cat_ok["IPV_significant"]]
                        if not sig.empty:
                            st.markdown("\n".join(
                                f"- **{r['Category']}**: in the markdown shadow "
                                f"{'more' if r['IPV_diff_pct'] > 0 else 'less'} by "
                                f"{abs(r['IPV_diff_pct']):.0f}% items per visitor "
                                f"(significant, {int(r['items_markdown'])} vs "
                                f"{int(r['items_regular'])} items)."
                                for _, r in sig.iterrows()))
                        else:
                            st.caption(
                                "No category showed a statistically significant change — "
                                "the differences in the table are indistinguishable from random fluctuations."
                            )
                        st.caption(
                            "The same caveat as above: a category that is often marked down "
                            'has few "regular" days, so its comparison base is thin. '
                            "Look at the \"Days in shadow\" and \"Reg. days\" columns — if the second "
                            "is small, the difference may reflect not the discount effect but the specifics "
                            "of that part of the season."
                        )
                        export_btns(cat_ok, "category_markdowns", key="conv_md_cat")

                    if not cat_thin.empty:
                        st.caption(
                            f"Not enough data ({len(cat_thin)} cat.): "
                            + ", ".join(cat_thin["Category"].head(12))
                            + ("…" if len(cat_thin) > 12 else "")
                            + ". For them the period has too few sales or days outside the markdown shadow."
                        )


    # ═══════════════════════════════════════════════════════════════════════════════
