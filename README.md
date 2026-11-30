# Store Analyzer

A Streamlit analytics dashboard for a multi-store retail chain: sales, margin,
stock, markdown/repricing effects, store traffic and conversion, customers and
basket analysis — all from the chain's own database.

It works **out of the box in demo mode** with a fully synthetic apparel chain,
so you can explore every page without any database. Connect your own database
to analyse real data.

> All shop names, products, customers and figures in the demo are fictional.

---

## Features

| Section | Pages |
|---|---|
| 📊 Overview | Home (KPIs, revenue dynamics, automatic insights), Period comparison |
| 🏪 Shops | Shop comparison, Shop card (per-shop period, GMROI, repeat customers), Top products in a shop |
| 📦 Assortment | Product search, ABC analysis, Sizes & colours (size gaps) |
| 🔮 Stock | Stock forecast & shortages, Transfers (rebalancing), Capital & turnover |
| 🏷 Pricing | Pricing policy (elasticity via control group), Markdown effect, What to mark down |
| 👥 Customers & traffic | Conversions (traffic × checks), Customer profile, Basket & cross-sell, Returns |
| 📤 Data | Export (Excel/CSV, AI-prompt snapshot, Word report) |

Highlights:

- **Two-layer data model.** Document-level ERP data is reconciled with POS
  check-level data, so the most recent days (not yet posted as documents) still
  appear, flagged as *provisional*.
- **Elasticity with a control group** (difference-in-differences), which avoids
  the usual "price cut → sales fell" reversal caused by end-of-season markdowns.
- **Stockout reconstruction.** Daily stock is rebuilt backwards from current
  stock and the movement history, so lost revenue can be estimated per shop.
- **Deterministic rule engine** for conversion findings: every automatic insight
  is a fact with a number, a threshold and a recommended action, and it must pass
  a significance test before it fires.

---

## Quick start

Requires Python 3.11+.

```bash
git clone <your-repo-url> store-analyzer
cd store-analyzer
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL Streamlit prints (usually <http://localhost:8501>). With no
database configured the app starts in **demo mode**.

You can also force demo mode explicitly:

```bash
STORE_ANALYZER_DEMO=1 streamlit run app.py
```

---

## Connecting your own database

1. Copy the example configuration:

   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```

2. Fill in `[db]` (host, port, a **read-only** user, database name), then
   describe your locations in `[locations]`: shop names by `agent_id`, the
   warehouse(s), which channels are non-physical, and the cash-desk mapping.
   See the comments in `secrets.toml.example`.

   Catalogue-language settings live in the same section: `socks_first_words` (the
   words that mark cheap add-on items) and `category_aliases` (alternative
   spellings → canonical category). **If your product names are not in English,
   set them**, otherwise those metrics will not match your catalogue.

3. Optional sections:
   - `[branch_db]` — if part of the chain lives in a second database (possibly on
     another port) from some date on. Remove the section if you have one database.
   - `[counters]` — an HTTP API of people counters at shop entrances, mapped to
     shops through `group_to_shop`. Remove it if you have no counters; the
     Conversions page then explains that no counter is configured.

`secrets.toml` is git-ignored. Never commit real credentials.

### Expected database schema

The loaders in [`db.py`](db.py) were written against a MySQL-based retail ERP
with these tables (the names are what the SQL refers to):

- `document` — headers of sales, returns, receipts, transfers, write-offs and
  repricing documents (`oper_id` tells them apart; `stan = '1'` means posted)
- `t_ruh_tovar` — document rows (quantity, price, discount, cost)
- `t_tovar` — product catalogue (name, `price_in`, `price_out`)
- `agents` — locations (shops, warehouses)
- `t_zal_tovar` — stock snapshots by period
- `r_zakaz`, `r_zakaz_row`, `r_shift`, `department`, `r_zakaz_calculation` —
  POS checks, their lines, cash shifts, cash desks and payment types
- `r_discount_card` — loyalty cards

If your ERP is laid out differently, the SQL in `db.py` is the place to adapt.
Every query is isolated in a `load_*` function that returns a DataFrame with a
documented set of columns, so the rest of the app does not depend on the schema.

---

## Project layout

```
app.py              Streamlit entry point: sidebar filters, navigation
db.py               Data access layer: connections, all load_* loaders, caching
demo_data.py        Synthetic data generator used in demo mode
counters.py         Client for the visitor-counter HTTP API
analytics.py        Pure analytics functions (ABC/XYZ, GMROI, stockouts,
                    elasticity, conversion, forecasts, insights)
report_docx.py      Word (.docx) report builder
views/              One module per page; each exposes render()
views/_shared.py    Shared context, formatting and export helpers
.streamlit/         Theme and (optional, git-ignored) secrets
```

### How a request flows

1. `app.py` reads the sidebar (period, shops, categories) and builds a `Ctx`.
2. A page's `render()` calls `db.load_*` functions (cached with `st.cache_data`).
3. Heavy history is cached on disk as Parquet (`data/sales_cache/`) by month;
   the current and most recent days are always re-read from the database.
4. Pages call pure functions from `analytics.py` and draw Plotly charts.

### Demo mode

`db.py` checks whether a database is configured. If not, it replaces every public
`load_*` function with the synthetic twin in `demo_data.py`, which returns the
same columns and dtypes. The synthetic world (≈250 models, 9 locations, a shop
that opens mid-history, markdown waves, stockouts, counters with a few outages)
is generated once per process in about a second.

---

## Caveats

- Thresholds and rules in `analytics.py` were tuned on a real apparel chain.
  Re-check them before trusting the automatic conclusions for a different
  business.
- The elasticity estimates describe what happened to markdowns in the data.
  They are not a controlled experiment; the app says so on the relevant pages.
- Revenue reconciliation with an ERP "financial report" is methodology-specific.
  `load_erp_revenue` follows one ERP's rules; adapt it to yours.

---

## Development

```bash
pip install -r requirements.txt
streamlit run app.py
```

Checking a page without a browser, for example with Streamlit's test harness:

```python
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("app.py", default_timeout=600)
at.run()
assert not at.exception
```

---

## License

MIT — see [LICENSE](LICENSE).
