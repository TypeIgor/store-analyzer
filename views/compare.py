# -*- coding: utf-8 -*-
"""Comparison report for two arbitrary periods."""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import db
import analytics as an
import report_docx
from views._shared import get_ctx, ACCENT, TEMPLATE, _period_label, _shift_years


def render() -> None:
    ctx = get_ctx()
    date_from, date_to = ctx.date_from, ctx.date_to
    selected_shops = ctx.selected_shops
    today = ctx.today
    first_this_month = ctx.first_this_month
    first_last_month = ctx.first_last_month
    last_last_month = ctx.last_last_month
    st.header("📅 Comparison report")
    st.caption(
        "Generates a report in the form \"raw data by category + key indicators + "
        "top declines/growth\" for two arbitrary periods. Only computed figures from the "
        "database — no forecasts and no generated conclusion text."
    )

    if "cmp_from_a" not in st.session_state:
        st.session_state["cmp_from_a"] = first_last_month
        st.session_state["cmp_to_a"] = last_last_month
        st.session_state["cmp_from_b"] = first_this_month
        st.session_state["cmp_to_b"] = today
        st.session_state["cmp_label_a"] = _period_label(first_last_month, last_last_month)
        st.session_state["cmp_label_b"] = _period_label(first_this_month, today)

    def _set_cmp_period(fa, ta, fb, tb):
        st.session_state["cmp_from_a"] = fa
        st.session_state["cmp_to_a"] = ta
        st.session_state["cmp_from_b"] = fb
        st.session_state["cmp_to_b"] = tb
        st.session_state["cmp_label_a"] = _period_label(fa, ta)
        st.session_state["cmp_label_b"] = _period_label(fb, tb)

    st.markdown("**Quick pick**")
    pc1, pc2, pc3 = st.columns(3)
    if pc1.button("This month vs last month", width="stretch", key="cmp_preset1"):
        _set_cmp_period(first_last_month, last_last_month, first_this_month, today)
        st.rerun()
    if pc2.button("This month vs same month last year", width="stretch", key="cmp_preset2"):
        _set_cmp_period(_shift_years(first_this_month, -1), _shift_years(today, -1),
                         first_this_month, today)
        st.rerun()
    if pc3.button("Sidebar period vs last year", width="stretch", key="cmp_preset3"):
        _set_cmp_period(_shift_years(date_from, -1), _shift_years(date_to, -1),
                         date_from, date_to)
        st.rerun()

    if not an.BRANCH_SHOP_IDS:
        cmp_scope = "With branch"
    elif db.BRANCH_ONLY:
        cmp_scope = "Branch only"
    else:
        st.markdown("**Chain slice**")
    cmp_scope = cmp_scope if (not an.BRANCH_SHOP_IDS or db.BRANCH_ONLY) else st.radio(
        "Which shops to include", ["With branch", "Without branch", "Branch only"],
        horizontal=True, key="cmp_scope", label_visibility="collapsed",
        help="Branch shops "
             "opened recently and work from a separate warehouse and a separate "
             "database. A year-over-year comparison with them mixes the growth of "
             "the chain with the effect of new locations — so the slice is set separately.",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Period A (baseline)")
        cmp_from_a = st.date_input("From", key="cmp_from_a")
        cmp_to_a = st.date_input("To", key="cmp_to_a")
        label_a = st.text_input("Period A name", key="cmp_label_a")
    with col_b:
        st.markdown("#### Period B (compared to)")
        cmp_from_b = st.date_input("From", key="cmp_from_b")
        cmp_to_b = st.date_input("To", key="cmp_to_b")
        label_b = st.text_input("Period B name", key="cmp_label_b")

    if cmp_from_a > cmp_to_a or cmp_from_b > cmp_to_b:
        st.error('"From" cannot be later than "To".')
    elif st.button("📊 Build report", type="primary", key="cmp_build"):
        with st.spinner("Loading data..."):
            df_cmp_a = db.load_sales(str(cmp_from_a), str(cmp_to_a))
            df_cmp_b = db.load_sales(str(cmp_from_b), str(cmp_to_b))
        if selected_shops:
            if not df_cmp_a.empty:
                df_cmp_a = df_cmp_a[df_cmp_a["shop_name"].isin(selected_shops)]
            if not df_cmp_b.empty:
                df_cmp_b = df_cmp_b[df_cmp_b["shop_name"].isin(selected_shops)]

        _branch_names = {db.SHOP_NAMES[i] for i in an.BRANCH_SHOP_IDS if i in db.SHOP_NAMES}
        if cmp_scope != "With branch":
            _keep_branch = cmp_scope == "Branch only"
            for _n in ("a", "b"):
                _d = df_cmp_a if _n == "a" else df_cmp_b
                if not _d.empty:
                    _mask = _d["shop_name"].isin(_branch_names)
                    _d = _d[_mask] if _keep_branch else _d[~_mask]
                    if _n == "a":
                        df_cmp_a = _d
                    else:
                        df_cmp_b = _d

        if df_cmp_a.empty and df_cmp_b.empty:
            st.warning(f"No data in either period for the slice \"{cmp_scope}\".")
        else:
            st.session_state["cmp_result"] = an.compare_periods(df_cmp_a, df_cmp_b)
            st.session_state["cmp_result_labels"] = (label_a, label_b)
            st.session_state["cmp_result_scope"] = cmp_scope

    if "cmp_result" in st.session_state:
        res = st.session_state["cmp_result"]
        res_label_a, res_label_b = st.session_state["cmp_result_labels"]
        st.divider()
        _res_scope = st.session_state.get("cmp_result_scope", "With branch")
        st.subheader(f"Result: {res_label_a} vs {res_label_b}")
        st.caption(f"Chain slice: **{_res_scope}**"
                   + ("" if _res_scope == "With branch" else
                      " — numbers are not comparable with other slices"))

        mc_disp = res["metrics_compare"].copy()
        mc_disp.columns = ["Indicator", res_label_a, res_label_b, "Change %"]
        st.dataframe(
            mc_disp.style.format({res_label_a: "{:,.1f}", res_label_b: "{:,.1f}",
                                   "Change %": lambda v: "—" if pd.isna(v) else f"{v:+.1f}%"}),
            width="stretch", hide_index=True,
        )

        st.markdown(f"##### 📊 Revenue by product category: {res_label_a} vs {res_label_b}")
        merged_disp = res["merged"].copy()
        if not merged_disp.empty:
            merged_disp["combined"] = merged_disp["revenue_a"] + merged_disp["revenue_b"]
            top_n = merged_disp.sort_values("combined", ascending=False).head(15)
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(
                name=res_label_a, x=top_n["category"], y=top_n["revenue_a"],
                marker_color="#4a5568",
            ))
            fig_cmp.add_trace(go.Bar(
                name=res_label_b, x=top_n["category"], y=top_n["revenue_b"],
                marker_color=ACCENT,
            ))
            fig_cmp.update_layout(
                barmode="group", template=TEMPLATE,
                title="Top 15 categories by combined revenue of both periods",
                xaxis_title="", yaxis_title="UAH", yaxis_tickformat=",.0f",
                xaxis_tickangle=-35,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_cmp, width="stretch")
        else:
            st.info("No data to compare categories")

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown(f"##### Raw data: {res_label_a}")
            cat_a_disp = res["cat_a"].copy()
            if not cat_a_disp.empty:
                cat_a_disp.columns = ["Category", "Revenue (UAH)", "Quantity (pcs)", "Share %"]
                st.dataframe(
                    cat_a_disp.style.format({"Revenue (UAH)": "{:,.0f}", "Quantity (pcs)": "{:,.0f}",
                                              "Share %": "{:.2f}"}),
                    width="stretch", hide_index=True, height=350,
                )
            else:
                st.info("No data")
        with col_r:
            st.markdown(f"##### Raw data: {res_label_b}")
            cat_b_disp = res["cat_b"].copy()
            if not cat_b_disp.empty:
                cat_b_disp.columns = ["Category", "Revenue (UAH)", "Quantity (pcs)", "Share %"]
                st.dataframe(
                    cat_b_disp.style.format({"Revenue (UAH)": "{:,.0f}", "Quantity (pcs)": "{:,.0f}",
                                              "Share %": "{:.2f}"}),
                    width="stretch", hide_index=True, height=350,
                )
            else:
                st.info("No data")

        col_d, col_g = st.columns(2)
        with col_d:
            st.markdown("##### ⬇ Top revenue declines")
            td_disp = res["top_decline"].copy()
            if not td_disp.empty:
                td_disp = td_disp[["category", "revenue_a", "revenue_b", "change_pct"]]
                td_disp.columns = ["Category", res_label_a, res_label_b, "Change %"]
                st.dataframe(
                    td_disp.style.format({res_label_a: "{:,.0f}", res_label_b: "{:,.0f}",
                                           "Change %": "{:+.1f}%"}),
                    width="stretch", hide_index=True,
                )
            else:
                st.info("No categories present in both periods")
        with col_g:
            st.markdown("##### ⬆ Top revenue growth")
            tg_disp = res["top_growth"].copy()
            if not tg_disp.empty:
                tg_disp = tg_disp[["category", "revenue_a", "revenue_b", "change_pct"]]
                tg_disp.columns = ["Category", res_label_a, res_label_b, "Change %"]
                st.dataframe(
                    tg_disp.style.format({res_label_a: "{:,.0f}", res_label_b: "{:,.0f}",
                                           "Change %": "{:+.1f}%"}),
                    width="stretch", hide_index=True,
                )
            else:
                st.info("No growing categories")

        st.divider()
        docx_bytes = report_docx.build_comparison_docx(res, res_label_a, res_label_b)
        st.download_button(
            "📄 Download Word report (.docx)",
            docx_bytes,
            f"Comparison_report_{res_label_a}_vs_{res_label_b}.docx".replace(" ", "_"),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            key="cmp_docx_dl",
        )


    # ═══════════════════════════════════════════════════════════════════════════════
