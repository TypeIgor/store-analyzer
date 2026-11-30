# -*- coding: utf-8 -*-
"""Pricing policy: elasticity by category (DiD with a control group) and recommendations."""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import timedelta
import db
import analytics as an
from views._shared import get_ctx, ACCENT, TEMPLATE, export_btns
from views._pricing_shared import elasticity_tables


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    df_raw = ctx.df_raw
    date_from, date_to = ctx.date_from, ctx.date_to
    st.header("🏷 Pricing policy")
    st.markdown(
        "Answers the question **\"for which product groups is it profitable to raise the price, "
        "for which to lower it, and where to change nothing\"**. Everything is calculated in "
        "**markups** (cost + N%), as in the ERP."
    )

    with st.expander("📖 How this is calculated and why", expanded=False):
        st.markdown(f"""
    **What price elasticity is.** How strongly demand falls in response to a
    price increase. `|Ed| = 2` means: price +10% → sales −20%.

    | \\|Ed\\| | Demand type | What it means |
    |---|---|---|
    | > 1 | elastic | demand reacts **more strongly** than price — raising is risky |
    | < 1 | inelastic | demand reacts **more weakly** — there is room to raise |
    | = 1 | unitary | revenue does not change with price |

    **Where the discounts come from.** From **repricing** (`oper_id=13`) — price
    changes in the catalogue, i.e. "for everyone". Personal loyalty-card discounts
    live in the check and **do not enter** this calculation at all. Markdowns from
    {an.ELAST_MIN_CUT_PCT:.0f}% are taken; in practice this cuts off almost nothing —
    small price-list corrections are rare, typical markdowns are deep.

    **The main problem and how it is solved.** A naive "sales after ÷ sales
    before" calculation gives **positive** elasticities — the price was lowered,
    yet sales fell. The reason is not the customers: markdowns are applied to goods
    that **had already stopped selling** at the end of the season. Price and demand
    fall together.

    So each markdown is compared with a **control group**: the same days, the same
    category, but products whose prices were not touched. This removes the common seasonal trend:

    ```
    net response = (after ÷ before)_marked_down ÷ (after ÷ before)_control
    |Ed| = ln(net response) ÷ ln(new price ÷ old price)
    ```

    Waves where the response stays reversed even after the control are **not
    included** in the average — taking their absolute value would pass off
    seasonality as price sensitivity.

    **Two markups — and they are not the same.**

    | | What it is | How it is calculated |
    |---|---|---|
    | **Initial** | the one you set in the price list | over products that were **not marked down** |
    | **Actual** | the one you really got | over **all** sales together |

    The difference between them is exactly what was given away in discounts. A
    category can have a normal initial markup, yet most of it is sold marked down,
    so the actual markup is much lower. Without this split it looks like a "cheap
    category", although it actually has a normal price tag and very deep discounts —
    and the lever for it is completely different: don't change the price list,
    mark down less.

    That is why the decision table has a **"How to act"** column.

    **How the decision is made.** Theoretical optimum by the Lerner rule:
    `optimal markup = 1 / (|Ed| − 1)`. But this formula **explodes** near |Ed|=1
    (at 1.05 it gives 2000%), so it is shown only as a direction, and the
    recommendation is capped. The real decision should be made using the **profit
    curve** below — near the optimum it is very flat, so the last percent of markup
    adds little profit but noticeably increases risk.
        """)

    pr_c1, pr_c2, pr_c3 = st.columns([1.2, 1, 1])
    with pr_c1:
        pr_scope = ("Whole chain" if not an.BRANCH_SHOP_IDS
                    else "Branch only" if db.BRANCH_ONLY else None) or st.radio(
            "Shop slice", ["Whole chain", "Without branch", "Branch only"],
            horizontal=True, key="pricing_scope",
            help="Branch shops "
                 "run from a separate warehouse and a separate database since the split date.",
        )
    with pr_c2:
        pr_cap = st.number_input("Markup cap, %", 100, 400, 200, step=25,
                                 key="pricing_cap",
                                 help="We do not recommend raising above this cap, "
                                      "even if the formula allows it.")
    with pr_c3:
        pr_hist_years = st.selectbox("Markdown history depth", [1, 2], index=1,
                                     key="pricing_hist",
                                     format_func=lambda x: f"{x} year" if x == 1 else f"{x} years")

    _KY = an.BRANCH_SHOP_IDS
    _scope_ids = {"Whole chain": db.SHOP_IDS,
                  "Without branch": [i for i in db.SHOP_IDS if i not in _KY],
                  "Branch only": _KY}[pr_scope]

    if st.button("▶ Calculate elasticity", key="pricing_run", type="primary"):
        st.session_state["pricing_go"] = True

    if not st.session_state.get("pricing_go"):
        st.info(
            "The calculation is heavy (it pulls 1.5–2 years of daily sales for every product), "
            "so it is started with a button. The result is cached."
        )
    else:
        try:
            hist_from = str(date_to - timedelta(days=365 * pr_hist_years))
            _per_wave, _elas = elasticity_tables(hist_from, str(date_to), tuple(_scope_ids))

            with st.spinner("Repricing for category economics..."):
                _rp = db.load_reprices(hist_from)
            _waves = an.build_markdown_waves(_rp)
            _sales_period = df_raw[df_raw["shop_id"].isin(_scope_ids)] if not df_raw.empty else pd.DataFrame()
            _md_ids = an.marked_down_tovar_ids(_rp)
            _econ = an.category_economics(_sales_period, marked_down_ids=_md_ids,
                                          ref_prices=an.reference_price_map(_rp))
            _policy = an.markup_policy(_econ, _elas, safe_cap_pct=float(pr_cap))
        except Exception as e:
            st.error(f"Could not calculate: {e}")
            _policy = pd.DataFrame(); _elas = pd.DataFrame(); _econ = pd.DataFrame()
            _per_wave = pd.DataFrame()

        if _elas.empty or _policy.empty:
            st.warning("Not enough data for this slice.")
        else:
            _ok = int((_per_wave["Ed"] < 0).sum()) if not _per_wave.empty else 0
            _reliable = _elas[_elas["reliable"] & _elas["|Ed|"].notna()]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Markdown waves used", f"{len(_waves)}")
            k2.metric("Measured with control", f"{len(_per_wave)}")
            k3.metric("Meaningful (Ed<0)", f"{_ok}",
                      f"{_ok/len(_per_wave)*100:.0f}%" if len(_per_wave) else None)
            k4.metric("Groups with own estimate", f"{len(_reliable)}")

            if len(_reliable) == 0:
                st.error(
                    f"**Elasticity could not be calculated for the slice \"{pr_scope}\".** "
                    f"Only {_ok} meaningful observations across all categories — "
                    "too few for any conclusion. The most common reason: the shops "
                    "opened recently, so most markdowns fall into a period when "
                    "they did not exist yet. Any number here would be made up."
                )
            else:
                st.markdown("#### Elasticity by product group")
                st.caption(
                    f"\"Reliable\" = at least {an.ELAST_MIN_WAVES} meaningful waves. "
                    "For the other groups the median of the reliable estimates is used — this is not their own "
                    'measurement, but the assumption "behaves like the average group in the chain".'
                )
                _ed = _elas.copy()
                _ed["demand type"] = np.where(_ed["|Ed|"] > 1.05, "elastic",
                                      np.where(_ed["|Ed|"] < 0.95, "inelastic", "single"))
                st.dataframe(
                    _ed.rename(columns={"waves_total": "Waves", "waves_meaningful": "Meaningful",
                                        "meaningful_share_%": "Meaningful %"})
                    .style.format({"|Ed|": "{:.2f}", "Meaningful %": "{:.0f}"}),
                    width="stretch", hide_index=True,
                )
                export_btns(_ed, f"elasticity_{pr_scope}", key="pricing_elas")

                st.divider()
                st.markdown("#### What to do with prices")
                st.caption(
                    "**Initial markup** — the one in the price list: calculated over products "
                    "that were not marked down. **Actual** — over all sales together; it is lower "
                    "by exactly as much as the product was sold at a discount. The column "
                    "\"How to act\" suggests which lever to pull: if the price tag is already high "
                    "and the actual markup is eaten by discounts, changing the price list is pointless."
                )
                _big = _policy[_policy["revenue_share_%"] >= 1].copy()
                st.dataframe(
                    _big.rename(columns={
                        "revenue_share_%": "Revenue share %",
                        "profit_share_%": "Profit share %",
                        "markup_initial_%": "Markup INITIAL %",
                        "markup_now_%": "Markup ACTUAL %",
                        "marked_down_share_%": "Sold at discount %",
                        "markup_theor_optimum_%": "Theor. optimum %",
                        "markup_recommended_%": "Recommended markup %",
                        "price_change_%": "Price will change by %",
                        "demand_type": "Demand type", "Ed_source": "|Ed| source",
                    }).style.format({
                        "Revenue share %": "{:.1f}", "Profit share %": "{:.1f}",
                        "Markup INITIAL %": "{:.0f}", "Markup ACTUAL %": "{:.0f}",
                        "Sold at discount %": "{:.0f}", "|Ed|": "{:.2f}",
                        "Theor. optimum %": "{:.0f}", "Recommended markup %": "{:.0f}",
                        "Price will change by %": "{:+.1f}",
                    }),
                    width="stretch", hide_index=True,
                )

                _lever = _big[_big["HOW TO ACT"].str.contains("FEWER DISCOUNTS", na=False)]
                if not _lever.empty:
                    st.info(
                        "**The problem here is not the price tag but the discount depth** — the initial "
                        "markup is normal, it is eaten by markdowns: "
                        + ", ".join(
                            f"{r['Category']} (price list {r['markup_initial_%']:.0f}% → "
                            f"actual {r['markup_now_%']:.0f}%, sold at a discount "
                            f"{r['marked_down_share_%']:.0f}%)"
                            for _, r in _lever.head(5).iterrows())
                    )
                export_btns(_policy, f"pricing_policy_{pr_scope}", key="pricing_policy")

                _up = _big[_big["DECISION"].str.contains("RAISE", na=False)]
                _dn = _big[_big["DECISION"].str.contains("LOWER", na=False)]
                if not _up.empty:
                    st.success(
                        "**Raise the price:** "
                        + ", ".join(f"{r['Category']} (markup {r['markup_now_%']:.0f}% → "
                                    f"{r['markup_recommended_%']:.0f}%)"
                                    for _, r in _up.head(6).iterrows())
                    )
                if not _dn.empty:
                    st.warning(
                        "**Lower the price:** "
                        + ", ".join(f"{r['Category']} (markup {r['markup_now_%']:.0f}% → "
                                    f"{r['markup_recommended_%']:.0f}%)"
                                    for _, r in _dn.head(6).iterrows())
                    )

                st.divider()
                st.markdown("#### Profit curve: what happens at different markups")
                st.caption(
                    "The main decision tool. Look not at the peak but at the **shape**: "
                    "if the curve is flat, the last percent of markup adds little profit, "
                    "and the risk of error grows. Dashed line — current markup."
                )
                _curve_cat = st.selectbox(
                    "Product group", _policy["Category"].tolist(), key="pricing_curve_cat",
                    format_func=lambda c: f"{c} ({_policy.loc[_policy['Category']==c,'revenue_share_%'].iloc[0]:.1f}% of revenue)",
                )
                _row_e = _econ[_econ["Category"] == _curve_cat]
                _row_p = _policy[_policy["Category"] == _curve_cat]
                if _row_e.empty or _row_p.empty or pd.isna(_row_p.iloc[0]["|Ed|"]):
                    st.info("No elasticity estimate for this group.")
                else:
                    _er, _ed_val = _row_e.iloc[0], float(_row_p.iloc[0]["|Ed|"])
                    _grid = tuple(range(100, 325, 25))
                    fig_pc = go.Figure()
                    for _mult, _lbl, _dash in ((0.75, "if demand is less sensitive", "dot"),
                                               (1.0, "how measured", "solid"),
                                               (1.5, "if 1.5× more sensitive", "dash")):
                        _cv = an.markup_profit_curve(_er, _ed_val, _grid, _mult)
                        fig_pc.add_scatter(
                            x=_cv["markup_%"], y=_cv["Δprofit_%"], mode="lines+markers",
                            name=_lbl, line=dict(dash=_dash,
                                                 color=ACCENT if _mult == 1.0 else None,
                                                 width=3 if _mult == 1.0 else 2))
                    fig_pc.add_vline(x=float(_er["markup_%"]), line_dash="dot",
                                     line_color="rgba(240,240,240,0.5)",
                                     annotation_text="now")
                    fig_pc.add_hline(y=0, line_color="rgba(240,240,240,0.25)")
                    fig_pc.update_layout(
                        template=TEMPLATE, title=f"{_curve_cat}: profit change vs markup",
                        xaxis_title="Markup, %", yaxis_title="Profit change, %",
                        margin=dict(l=0, r=0, t=40, b=0))
                    st.plotly_chart(fig_pc, width="stretch")

                    _cv = an.markup_profit_curve(_er, _ed_val, _grid)
                    st.dataframe(
                        _cv.rename(columns={"markup_%": "Markup %", "price": "Price",
                                            "price_change_%": "Price will change %", "pcs": "Pieces",
                                            "revenue": "Revenue", "profit": "Profit",
                                            "Δprofit_%": "Δ profit %",
                                            "Δrevenue_%": "Δ revenue %"})
                        .style.format({"Price": "{:,.0f}", "Price will change %": "{:+.1f}",
                                       "Pieces": "{:,.0f}", "Revenue": "{:,.0f}",
                                       "Profit": "{:,.0f}", "Δ profit %": "{:+.1f}",
                                       "Δ revenue %": "{:+.1f}"}),
                        width="stretch", hide_index=True,
                    )

                st.divider()
                st.markdown("#### If markup is raised to one cap across the whole chain")
                _sane = _econ[_econ["economics_ok"]].merge(
                    _policy[["Category", "|Ed|"]], on="Category", how="left")
                _sane = _sane[_sane["|Ed|"].notna()]
                if _sane.empty:
                    st.info("No categories with usable economics for the simulation.")
                else:
                    _rows = []
                    for _k in range(125, 325, 25):
                        _p = _sane["cost"] * (1 + _k / 100)
                        _ratio = _p / _sane["price"]
                        _q = _sane["pcs"] * _ratio ** (-_sane["|Ed|"])
                        _rows.append({
                            "Markup %": _k,
                            "Revenue": (_q * _p).sum(),
                            "Profit": (_q * (_p - _sane["cost"])).sum(),
                            "Pieces": _q.sum()})
                    _sim = pd.DataFrame(_rows)
                    _b_rev, _b_pr, _b_q = _sane["revenue"].sum(), _sane["profit"].sum(), _sane["pcs"].sum()
                    _sim["Δ revenue %"] = (_sim["Revenue"] / _b_rev - 1) * 100
                    _sim["Δ profit %"] = (_sim["Profit"] / _b_pr - 1) * 100
                    _sim["Δ units %"] = (_sim["Pieces"] / _b_q - 1) * 100
                    _cur_mk = (_b_rev / (_b_rev - _b_pr) - 1) * 100
                    st.caption(f"Current average markup across the chain — **{_cur_mk:.0f}%**. "
                               "Simulation coverage: categories with normal economics.")
                    st.dataframe(
                        _sim.style.format({"Revenue": "{:,.0f}", "Profit": "{:,.0f}",
                                           "Pieces": "{:,.0f}", "Δ revenue %": "{:+.1f}",
                                           "Δ profit %": "{:+.1f}", "Δ units %": "{:+.1f}"}),
                        width="stretch", hide_index=True,
                    )
                    _best = _sim.loc[_sim["Profit"].idxmax()]
                    st.info(
                        f"Profit maximum — at a markup of **{_best['Markup %']:.0f}%** "
                        f"({_best['Δ profit %']:+.1f}% profit, {_best['Δ units %']:+.1f}% units). "
                        "But a single markup for all groups is a blunt instrument: it pays more to "
                        "move prices selectively, as in the decision table above."
                    )

                st.warning(
                    "**The main limitation.** Elasticity is measured on price **decreases** "
                    "(typical markdowns are deep), but is applied to **increases**. Customers "
                    "usually react more strongly to a price increase than to a decrease of the "
                    "same size, so the real result is more likely closer to the line "
                    "\"1.5× more sensitive\" than to the baseline. Before raising prices across the whole "
                    "chain, test it in some of the shops, keeping the rest as a "
                    "control."
                )

    st.divider()
    st.subheader("💰 Weighted average price (for reference)")
    st.info(
        "⚠ This is a purely **descriptive** metric of a market fact — it does NOT recommend "
        "a specific new price for a product and is not a \"price drives demand\" model. "
        "In this data a discount is usually applied to a product that already sells poorly "
        "(reverse causality: poor sales → discount, not discount → poor sales). "
        "Any causal model on this data will be systematically wrong."
    )

    if df.empty:
        st.info("No data for the selected period")
    else:
        price_df = an.weighted_avg_price(df)

        if price_df.empty:
            st.info("No data to calculate.")
        else:
            price_disp = price_df.copy()
            price_disp.columns = ["Category", "Weighted price", "Simple average price",
                                   "Products in category", "Sold (pcs)", "Difference %"]

            def _highlight_diff(row):
                big = abs(row["Difference %"]) > 10
                return ["background-color: rgba(200,16,46,0.25)" if big else "" for _ in row]

            st.dataframe(
                price_disp.style
                .apply(_highlight_diff, axis=1)
                .format({
                    "Weighted price": "{:,.0f}",
                    "Simple average price": "{:,.0f}",
                    "Sold (pcs)": "{:,.0f}",
                    "Difference %": "{:+.1f}%",
                }),
                width="stretch", hide_index=True,
            )
            st.caption(
                "Highlighted rows are categories where the weighted and simple prices differ by more than 10%: "
                "a signal that cheaper or more expensive items of the category sell disproportionately "
                "fast relative to the rest of the assortment."
            )

            fig_price = go.Figure()
            top20_price = price_df.head(20)
            fig_price.add_trace(go.Bar(
                name="Weighted price", x=top20_price["category"], y=top20_price["weighted_price"],
                marker_color=ACCENT,
            ))
            fig_price.add_trace(go.Bar(
                name="Simple average", x=top20_price["category"], y=top20_price["simple_price"],
                marker_color="#4a5568",
            ))
            fig_price.update_layout(
                barmode="group", template=TEMPLATE,
                title="Weighted vs simple average price (top 20 categories by units sold)",
                xaxis_title="", yaxis_title="UAH", yaxis_tickformat=",.0f",
                xaxis_tickangle=-35,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_price, width="stretch")

            export_btns(price_disp, f"weighted_price_{date_from}_{date_to}", key="price")
