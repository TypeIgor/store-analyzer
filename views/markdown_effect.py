# -*- coding: utf-8 -*-
"""Markdown effect: did repricing pay off, elasticity by category (DiD)."""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import timedelta
import db
import analytics as an
from views._shared import get_ctx, ACCENT, TEMPLATE, export_btns, fmt_uah
from views._pricing_shared import elasticity_tables


def render() -> None:
    ctx = get_ctx()
    df = ctx.df
    date_from, date_to = ctx.date_from, ctx.date_to
    st.header("💹 Repricing and elasticity analysis")

    p1, p2, p3, p4 = st.columns([1.2, 1, 1, 1.2])
    period_prc = p1.radio("Period", ["2024+", "2025+", "2026"], horizontal=True, key="prc_period")
    window_prc = p2.slider("Window before/after, days", 14, 35, 21, key="prc_window")
    min_stock_prc = p3.slider("Min. stock per wave", 1, 10, 3, key="prc_min_stock")
    cat_prc = p4.selectbox("Category", ["All"] + sorted(df["category"].dropna().unique().tolist())
                            if not df.empty else ["All"], key="prc_cat")

    try:
        date_from_prc = {"2024+": "2024-01-01", "2025+": "2025-01-01", "2026": "2026-01-01"}[period_prc]
        with st.spinner("Loading repricing..."):
            reprices_prc = db.load_reprices(date_from_prc)
            sales_daily_prc = db.load_sales_daily_by_tovar(date_from_prc)
            first_receipts_prc = db.load_first_receipt_dates()

        if reprices_prc.empty:
            st.info("No repricing for the selected period.")
        else:
            waves_prc = an.reprice_waves(reprices_prc)
            if cat_prc != "All":
                waves_prc = waves_prc[waves_prc["category"] == cat_prc]
            effects_prc = an.reprice_effect(
                waves_prc, sales_daily_prc, first_receipts_prc,
                window=window_prc, min_stock=min_stock_prc,
            )

            waves_priced = waves_prc[~waves_prc["type"].isin(["initial setup", "no change"])]
            n_ucinky = len(waves_priced[waves_priced["type"] == "markdown"])
            n_pidorozh = len(waves_priced[waves_priced["type"] == "price increase"])

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Markdown waves", n_ucinky)
            m2.metric("Price-increase waves", n_pidorozh)
            avg_depth = waves_priced.loc[waves_priced["type"] == "markdown", "change_%"].mean()
            m3.metric("Average markdown depth", f"{avg_depth:.1f}%" if pd.notna(avg_depth) else "—")
            total_effect = effects_prc.loc[effects_prc["type"] == "markdown", "effect_uah"].sum() \
                if not effects_prc.empty else 0
            m4.metric("Total markdown effect", fmt_uah(abs(total_effect)),
                      delta=f"{'+' if total_effect >= 0 else '-'}{fmt_uah(abs(total_effect))}")

            # Waves by month
            waves_monthly = waves_priced.copy()
            waves_monthly["month"] = pd.to_datetime(waves_monthly["reprice_date"]).dt.to_period("M").astype(str)
            monthly_counts = waves_monthly.groupby(["month", "type"]).size().reset_index(name="waves")
            if not monthly_counts.empty:
                fig_monthly = px.bar(
                    monthly_counts, x="month", y="waves", color="type",
                    template=TEMPLATE, barmode="stack",
                    color_discrete_map={"markdown": ACCENT, "price increase": "#7f8c8d"},
                    title="Repricing waves by month",
                    labels={"month": "Month", "waves": "Number of waves"},
                )
                st.plotly_chart(fig_monthly, width="stretch")

            st.subheader("Elasticity by category")
            st.caption(
                "Method — difference-in-differences with a control group: the response of a marked-down "
                "product is divided by the response of the same category whose price was untouched. The same "
                'the same numbers as on the "Pricing policy" page.'
            )
            try:
                _el_hist_from = str(date_to - timedelta(days=365 * 2))
                _el_per_wave, _el_agg = elasticity_tables(
                    _el_hist_from, str(date_to), tuple(db.SHOP_IDS)
                )
            except Exception as _el_err:
                st.error(f"Could not calculate elasticity: {_el_err}")
                _el_agg = pd.DataFrame()

            if not _el_agg.empty:
                st.dataframe(
                    _el_agg.rename(columns={
                        "waves_total": "Waves", "waves_meaningful": "Meaningful",
                        "meaningful_share_%": "Meaningful %",
                    }).style.format({"|Ed|": "{:.2f}", "Meaningful %": "{:.0f}"}),
                    width="stretch", hide_index=True,
                )
            else:
                st.info("Not enough observations for category elasticity.")

            st.subheader("Did markdowns pay off?")
            ucinky_only = effects_prc[effects_prc["type"] == "markdown"].sort_values("effect_uah") \
                if not effects_prc.empty else pd.DataFrame()
            if ucinky_only.empty:
                st.info("No closed markdown windows for the current filters.")
            else:
                okupylas_cnt = len(ucinky_only[ucinky_only["verdict"] == "paid off"])
                st.caption(f"✅ Paid off: {okupylas_cnt} · ❌ Did not pay off: {len(ucinky_only) - okupylas_cnt}")
                ucinky_disp = ucinky_only.copy()
                ucinky_disp["verdict"] = ucinky_disp["verdict"].map(
                    {"paid off": "✅ paid off", "did not pay off": "❌ did not pay off"}
                )
                display_cols_prc = ["reprice_date", "SKU", "model", "category", "change_%",
                                    "rate_before", "rate_after",
                                    "verdict", "effect_uah", "stock_cleared_%"]
                st.dataframe(
                    ucinky_disp[display_cols_prc].style.format({
                        "change_%": "{:.1f}%", "rate_before": "{:.2f}", "rate_after": "{:.2f}",
                        "effect_uah": "{:,.0f}",
                        "stock_cleared_%": "{:.0f}%",
                    }, na_rep="—"),
                    width="stretch", hide_index=True,
                )
                export_btns(ucinky_disp[display_cols_prc], f"reprices_{date_from_prc}", key="reprices")

            st.subheader("Model detail")
            # There can be hundreds of SKUs, so scrolling a list is not an
            # option: narrow it down first by code or model name.
            _wv = waves_prc[waves_prc["product_code"].notna()]
            _wv = _wv[~_wv["product_code"].astype(str).str.startswith("NO_CODE")]
            _names = (_wv.groupby("product_code")["model"]
                      .agg(lambda x: x.mode().iloc[0] if len(x.mode()) else x.iloc[0])
                      .to_dict())
            price_codes = sorted(_names)
            if price_codes:
                _q = st.text_input(
                    "Search SKU or name", key="prc_model_search",
                    placeholder='e.g. 1517 or "shorts"',
                ).strip().lower()
                if _q:
                    _matches = [c for c in price_codes
                                if _q in str(c).lower() or _q in str(_names[c]).lower()]
                else:
                    _matches = price_codes

                if not _matches:
                    st.info(f"Nothing found for \"{_q}\" among "
                            f"{len(price_codes)} SKUs with repricing.")
                    selected_code_prc = None
                else:
                    if _q:
                        st.caption(f"Found {len(_matches)} of {len(price_codes)} SKUs.")
                    selected_code_prc = st.selectbox(
                        "SKU", _matches, key="prc_model_select",
                        format_func=lambda c: f"{c} — {_names.get(c, '')}",
                    )
            else:
                selected_code_prc = None

            if selected_code_prc:
                hist_prc = an.price_history(waves_prc, selected_code_prc)
                if not hist_prc.empty:
                    fig_hist = go.Figure()
                    x_vals = [hist_prc["date"].iloc[0]] + hist_prc["date"].tolist()
                    y_vals = [hist_prc["old_price"].iloc[0]] + hist_prc["new_price"].tolist()
                    fig_hist.add_trace(go.Scatter(
                        x=x_vals, y=y_vals, mode="lines+markers", line_shape="hv",
                        line=dict(color=ACCENT, width=2), name="Price",
                    ))
                    fig_hist.update_layout(template=TEMPLATE, xaxis_title="Date",
                                           yaxis_title="Retail price, UAH")
                    st.plotly_chart(fig_hist, width="stretch")
                    st.dataframe(
                        hist_prc.style.format({
                            "old_price": "{:.0f}", "new_price": "{:.0f}", "change_%": "{:.1f}%",
                        }, na_rep="—"),
                        width="stretch", hide_index=True,
                    )

            with st.expander("ℹ️ How this is calculated"):
                st.markdown("""
    - **Wave** — repricing of one item on one day (documents across all locations
      are aggregated). The old price is taken from the location with the largest stock at the
      time of the wave (or the mode, if stock is 0 everywhere).
    - **Sales rate before/after** is calculated ONLY for the tovar_ids (size+colour)
      that actually took part in this repricing wave — not for all variants of the model over
      all history. Otherwise sales of an unrepriced size would mix with the
      repricing effect and distort the sign of the result.
    - **Before/after windows** — sales rate over ±N days around the wave date; the
      wave day itself is excluded from both windows.
    - **Waves are discarded** if: stock at the time of the wave is below the threshold,
      the "before" window is polluted by another wave of the same model, both rates are zero,
      the "after" window has not closed yet (future), or within the wave different sizes of the
      model moved in OPPOSITE directions at the same time (that is price alignment between
      variants, not a directed markdown/price increase — the direction of such a wave
      is ambiguous).
    - **Effect UAH** (markdowns only) = (margin after × rate after) − (margin before × rate before)
      over the window. Positive — the markdown paid off in margin; negative — it did not, but it may
      have done its job of clearing stock (see "stock_cleared_%").
                """)

    except Exception as e:
        st.error(f"Error loading the repricing analysis: {e}")
