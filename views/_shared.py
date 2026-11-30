# -*- coding: utf-8 -*-
"""Shared constants, helpers and context for all pages."""
from dataclasses import dataclass
from datetime import date
import io
import pandas as pd
import streamlit as st

ACCENT = "#c8102e"
TEMPLATE = "plotly_dark"
RECEIPTS_LOOKBACK_DAYS = 365

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]


@dataclass
class Ctx:
    """What the sidebar and the data loader pass to the pages."""
    df: pd.DataFrame
    df_raw: pd.DataFrame
    date_from: date
    date_to: date
    selected_shops: list
    today: date
    first_this_month: date
    first_last_month: date
    last_last_month: date


def set_ctx(ctx: Ctx) -> None:
    st.session_state["_ctx"] = ctx


def get_ctx() -> Ctx:
    return st.session_state["_ctx"]


def fmt_uah(v):
    if v >= 1_000_000:
        return f"{v / 1_000_000:.2f}M UAH"
    return f"{v:,.0f} UAH"


def fmt_pct(v):
    return f"{v:.1f}%"


def fmt_qty(v):
    return f"{v:,.0f} pcs"


def delta_pct(curr, prev):
    if not prev:
        return None
    return f"{(curr - prev) / prev * 100:+.1f}%"


def prev_period(d_from: date, d_to: date):
    from datetime import timedelta
    n = (d_to - d_from).days + 1
    return d_from - timedelta(days=n), d_to - timedelta(days=n)


def _last_day_of_month(d: date) -> date:
    from datetime import timedelta
    next_month = d.replace(day=28) + timedelta(days=4)
    return next_month - timedelta(days=next_month.day)


def _period_label(d_from: date, d_to: date) -> str:
    """If the period is exactly one calendar month — 'June 2026', otherwise a date range."""
    if d_from.day == 1 and d_to == _last_day_of_month(d_from) and d_from.month == d_to.month:
        return f"{MONTHS[d_from.month - 1]} {d_from.year}"
    return f"{d_from:%d.%m.%Y}–{d_to:%d.%m.%Y}"


def _shift_years(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:
        return d.replace(month=2, day=28, year=d.year + years)


def csv_btn(df: pd.DataFrame, filename: str = "export.csv",
            label: str = "📥 Download CSV", key: str = "csv"):
    st.download_button(label, df.to_csv(index=False).encode("utf-8-sig"),
                       filename, "text/csv", key=key)


def xlsx_btn(df: pd.DataFrame, filename: str = "export.xlsx",
             label: str = "📊 Download Excel", key: str = "xlsx"):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Data")
        ws = writer.sheets["Data"]
        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 60)
    st.download_button(label, buf.getvalue(), filename,
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key=key)


def export_btns(df: pd.DataFrame, base_name: str, key: str):
    """CSV + Excel side by side in one row."""
    c1, c2, _ = st.columns([1, 1, 4])
    with c1:
        csv_btn(df, f"{base_name}.csv", key=f"{key}_csv")
    with c2:
        xlsx_btn(df, f"{base_name}.xlsx", key=f"{key}_xlsx")


def provisional_note(df: pd.DataFrame) -> None:
    """Warning that some days in df are not yet confirmed by ERP documents.

    The document layer lags the cash desk by 1-3 days, so the app fills the most
    recent days from paid POS checks (db._load_recent_sales_from_checks). Such
    rows carry the is_provisional flag.
    """
    if df is None or df.empty or "is_provisional" not in df.columns:
        return
    if not bool(df["is_provisional"].any()):
        return
    days = sorted(
        d.strftime("%d.%m")
        for d in df.loc[df["is_provisional"], "sale_date"].dt.normalize().unique()
    )
    st.info(
        f"ℹ️ Data for {', '.join(days)} is **provisional**: the ERP has not yet generated "
        "the summary \"Sale\" documents for these days, so the amounts are collected from paid "
        "checks and may change slightly."
    )
