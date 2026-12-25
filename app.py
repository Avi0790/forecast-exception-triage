"""Demand planning dashboard for the forecast exception triage.

Run:  streamlit run app.py
Uses the same calculations as triage.py. Sample data is made up; dollar figures are simulated.
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import providers as pv
import triage as t

NAVY, INK, MUTED, GRID = "#1b365d", "#1c2128", "#5b6573", "#e6e9ee"
SERIES = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3
PRIORITY_COLORS = {"Critical": "#fde2e1", "High": "#fdebd3", "Medium": "#eef2f7", "Low": "#e3f4e8"}
MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
# In a container the decision log lives on mounted storage (TRIAGE_DECISIONS_DIR) so it survives restarts.
DECISIONS_LOG = Path(os.environ.get("TRIAGE_DECISIONS_DIR") or t.OUT) / "planner_decisions.csv"
PAGES = ["Executive overview", "Forecast analysis", "Exception management", "AI insights", "Model comparison"]

st.set_page_config(page_title="Forecast Exception Triage", layout="wide")
st.markdown(f"""<style>
h1, h2, h3 {{ color: {NAVY}; }}
[data-testid="stMetricValue"] {{ color: {NAVY}; }}
[data-testid="stSidebar"] {{ background: #f5f7fa; }}
.note {{ color: {MUTED}; font-size: 0.85rem; }}
.pill {{ border-radius: 10px; padding: 2px 9px; font-weight: 600; font-size: 0.8rem; }}
.live {{ background: #e3f4e8; color: #1a7f37; }} .cached {{ background: #eef2f7; color: {NAVY}; }} .none {{ background: #f1f1f1; color: {MUTED}; }}
</style>""", unsafe_allow_html=True)


def layout(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                      paper_bgcolor="white", font=dict(color=INK, size=13), hoverlabel=dict(bgcolor="white"),
                      legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


@st.cache_data
def analyze(df: pd.DataFrame, master: pd.DataFrame | None, answer_key: pd.DataFrame | None):
    return t.run_pipeline_frames(df, master, answer_key)


def pill(kind: str, text: str) -> str:
    return f'<span class="pill {kind}">{text}</span>'


# ---------------------------------------------------------------- data source
st.sidebar.title("Forecast triage")
start = st.query_params.get("page", "0")
page = st.sidebar.radio("Page", PAGES, index=min(int(start) if start.isdigit() else 0, len(PAGES) - 1))
source = st.sidebar.radio("Data", ["Sample data", "Upload CSV"], horizontal=True)

if source == "Sample data":
    df, master, answer_key = t.load_data()
    data_label = "Sample data (made up)"
else:
    up = st.sidebar.file_uploader("Weekly sales and forecast CSV", type="csv")
    up_master = st.sidebar.file_uploader("Optional: price and cost CSV", type="csv")
    template = pd.DataFrame(columns=t.REQUIRED_COLUMNS).to_csv(index=False)
    st.sidebar.download_button("Download CSV template", template, "sales_forecast_template.csv", "text/csv")
    st.sidebar.markdown('<p class="note">Price and cost columns: sku, unit_price_usd, unit_cost_usd, '
                        "lead_time_weeks. Uploaded files stay in this session and are not saved.</p>",
                        unsafe_allow_html=True)
    if up is None:
        st.info("Upload a weekly CSV with these columns to analyze your own data: "
                + ", ".join(f"`{c}`" for c in t.REQUIRED_COLUMNS))
        st.stop()
    try:
        df = t.read_csv_upload(up, "sales and forecast file")
        master = t.read_csv_upload(up_master, "price and cost file") if up_master else None
    except t.DataError as err:
        st.error(f"Input data problem: {err}")
        st.stop()
    answer_key = None
    data_label = f"Uploaded: {up.name}"

try:
    m, review, _, warnings = analyze(df, master, answer_key)
except t.DataError as err:
    st.error(f"Input data problem: {err}")
    st.stop()

data_id = t.dataset_id(df, master)  # planner decisions are tied to this exact dataset
flagged = m[m.flagged]
prompt = t.build_prompt(flagged, review)
available = pv.configured()
preferred = os.environ.get("TRIAGE_PROVIDER", "anthropic")
provider = st.sidebar.selectbox("AI provider", available, format_func=pv.LABELS.get,
                                index=available.index(preferred) if preferred in available else 0)
if provider in ("anthropic", "foundry"):
    model = st.sidebar.selectbox("Claude model", MODELS)
else:
    model = st.sidebar.text_input("Deployment name" if provider == "azure-openai" else "Serving endpoint",
                                  os.environ.get("TRIAGE_MODEL", "")).strip()
st.sidebar.markdown(f'<p class="note">{data_label}. Review window: last {t.REVIEW_WEEKS} weeks. '
                    "Dollar figures are simulated from the price and cost file.</p>", unsafe_allow_html=True)
for w in warnings:
    st.sidebar.warning(w)

# AI answers live in the session, keyed by model and data fingerprint, so changed data never reuses them
st.session_state.setdefault("ai", {})


def current_answer(mdl: str):
    return st.session_state["ai"].get((mdl, t.prompt_fingerprint(prompt, mdl)))


def saved_answer(mdl: str):
    """The answer saved on disk for this exact data, if any (sample data only)."""
    try:
        return t.load_cache(mdl, t.prompt_fingerprint(prompt, mdl))
    except SystemExit:
        return None, None


ans = current_answer(model)
status = (pill("live", "Live AI run") if ans and ans["mode"] == "live"
          else pill("cached", "Saved demo") if ans else pill("none", "No AI results loaded"))
st.sidebar.markdown(f"AI results: {status}", unsafe_allow_html=True)


# ---------------------------------------------------------------- overview
if page == "Executive overview":
    st.title("Executive overview")
    a = review.actual_units.sum()
    clean = review[review.clean == 1]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("SKUs reviewed", len(m))
    c2.metric("Exceptions flagged", len(flagged))
    c3.metric("Portfolio WAPE", f"{100 * review.abs_error.sum() / a:.1f}%" if a else "n/a")
    c4.metric("WAPE, clean weeks", f"{100 * clean.abs_error.sum() / clean.actual_units.sum():.1f}%"
              if clean.actual_units.sum() else "n/a", help="Leaves out stockout and promo weeks")
    c5.metric("Simulated $ exposure", f"${flagged.exposure_usd.sum():,.0f}" if flagged.exposure_usd.notna().any() else "n/a")

    if flagged.exposure_usd.notna().any():
        st.subheader("Where the money is: simulated exposure by flagged SKU")
        ex = flagged.sort_values("exposure_usd")
        fig = go.Figure()
        parts = [("lost_or_at_risk_margin_usd", "Margin lost or at risk"), ("markdown_risk_usd", "Markdown risk"),
                 ("carrying_cost_usd", "Carrying cost")]
        for (col, name), color in zip(parts, SERIES):
            fig.add_bar(y=ex.sku, x=ex[col], name=name, orientation="h",
                        marker=dict(color=color, line=dict(color="white", width=2)),
                        hovertemplate="%{y}<br>" + name + ": $%{x:,.0f}<extra></extra>")
        for _, r in ex.iterrows():
            fig.add_annotation(x=r.exposure_usd, y=r.sku, text=f" ${r.exposure_usd:,.0f} · {r.priority}",
                               showarrow=False, xanchor="left", font=dict(color=INK, size=12))
        fig.update_layout(barmode="stack", xaxis_title=f"Simulated USD, last {t.REVIEW_WEEKS} weeks")
        st.plotly_chart(layout(fig, 380), width="stretch")
        st.markdown('<p class="note">Margin lost or at risk = stockout lost units plus baseline under-forecast '
                    "units, times unit margin. Markdown risk = 20% of excess inventory value. Carrying cost = "
                    "25% a year on excess inventory for 13 weeks.</p>", unsafe_allow_html=True)

    st.subheader("Portfolio forecast vs. actual")
    wk = df.groupby("week_ending")[["forecast_units", "actual_units"]].sum().reset_index()
    fig = go.Figure()
    fig.add_vrect(x0=sorted(review.week_ending.unique())[0], x1=wk.week_ending.iloc[-1], fillcolor="#eef2f7",
                  opacity=0.6, line_width=0, layer="below", annotation_text="Review window",
                  annotation_position="top left")
    fig.add_scatter(x=wk.week_ending, y=wk.actual_units, name="Actual", line=dict(color=SERIES[0], width=2))
    fig.add_scatter(x=wk.week_ending, y=wk.forecast_units, name="Forecast", line=dict(color=MUTED, width=2, dash="dash"))
    fig.update_layout(hovermode="x unified", yaxis_title="Units per week")
    st.plotly_chart(layout(fig), width="stretch")

# ---------------------------------------------------------------- forecast analysis
elif page == "Forecast analysis":
    st.title("Forecast analysis")
    options = list(m.sku)
    wanted = st.query_params.get("sku")
    sku = st.selectbox("SKU", options, index=options.index(wanted) if wanted in options else 0,
                       format_func=lambda s: f"{s}  {m.set_index('sku').loc[s, 'description']}")
    r = m.set_index("sku").loc[sku]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("WAPE", "n/a" if pd.isna(r.wape_pct) else f"{r.wape_pct:.1f}%")
    c2.metric("Adjusted WAPE", "n/a" if pd.isna(r.adj_wape_pct) else f"{r.adj_wape_pct:.1f}%",
              help="Leaves out stockout and promo weeks")
    c3.metric("Bias", "n/a" if pd.isna(r.bias_pct) else f"{r.bias_pct:+.1f}%")
    c4.metric("Tracking signal", f"{r.tracking_signal:+.1f}")
    c5.metric("Simulated exposure", "n/a" if pd.isna(r.exposure_usd) else f"${r.exposure_usd:,.0f}")
    if r.flagged:
        st.warning(f"Flagged: {r.flag_reasons}")

    s = df[df.sku == sku]
    fig = go.Figure()
    for _, w in s[s.week_ending.isin(review.week_ending.unique())].iterrows():
        if w.on_hand_units == 0 and w.forecast_units > 0:
            fig.add_vrect(x0=w.week_ending, x1=w.week_ending, line=dict(color="rgba(244,180,174,0.55)", width=14), layer="below")
        if w.promo_flag:
            fig.add_vrect(x0=w.week_ending, x1=w.week_ending, line=dict(color="rgba(242,166,0,0.35)", width=14), layer="below")
    fig.add_scatter(x=s.week_ending, y=s.actual_units, name="Actual", line=dict(color=SERIES[0], width=2))
    fig.add_scatter(x=s.week_ending, y=s.forecast_units, name="Forecast", line=dict(color=MUTED, width=2, dash="dash"))
    fig.update_layout(hovermode="x unified", yaxis_title="Units per week")
    st.plotly_chart(layout(fig, 400), width="stretch")
    st.markdown('<p class="note">Red bands: stockout weeks (zero on hand). Yellow bands: promo weeks. '
                "Both are left out of adjusted WAPE.</p>", unsafe_allow_html=True)
    with st.expander("Weekly data, review window"):
        st.dataframe(review[review.sku == sku][["week_ending", "forecast_units", "actual_units", "on_hand_units",
                                                "promo_flag", "stockout", "clean"]], hide_index=True, width="stretch")

# ---------------------------------------------------------------- exceptions
elif page == "Exception management":
    st.title("Exception management")
    st.caption("Ranked by simulated dollar exposure, not by WAPE: a small miss on an expensive item can cost more.")
    table = flagged[["priority", "sku", "description", "exposure_usd", "wape_pct", "adj_wape_pct", "bias_pct",
                     "lost_or_at_risk_margin_usd", "excess_inventory_usd", "flag_reasons"]].rename(columns={
        "priority": "Priority", "sku": "SKU", "description": "Description", "exposure_usd": "Sim. exposure $",
        "wape_pct": "WAPE %", "adj_wape_pct": "Adj. WAPE %", "bias_pct": "Bias %",
        "lost_or_at_risk_margin_usd": "Margin lost/at risk $", "excess_inventory_usd": "Excess inventory $",
        "flag_reasons": "Why flagged"})
    st.dataframe(
        table.style.apply(lambda col: [f"background-color: {PRIORITY_COLORS.get(v, '')}" for v in col], subset=["Priority"])
        .format({"Sim. exposure $": "${:,.0f}", "Margin lost/at risk $": "${:,.0f}", "Excess inventory $": "${:,.0f}",
                 "WAPE %": "{:.1f}", "Adj. WAPE %": "{:.1f}", "Bias %": "{:+.1f}"}, na_rep="n/a"),
        hide_index=True, width="stretch", height=(len(table) + 1) * 36 + 8)

    st.subheader("Forecast error vs. dollars at stake")
    nudge = {"SH-0806-GR": "top right", "DB-090-NEW": "bottom left", "PL-RB-01": "middle left", "DB-150-GR": "middle right"}
    fig = go.Figure()
    fig.add_scatter(x=m[~m.flagged].wape_pct, y=m[~m.flagged].exposure_usd, mode="markers", name="Not flagged",
                    marker=dict(size=9, color="#c3c9d2", line=dict(color="white", width=2)), text=m[~m.flagged].sku,
                    hovertemplate="%{text}<br>WAPE %{x:.1f}%<br>$%{y:,.0f}<extra></extra>")
    fig.add_scatter(x=flagged.wape_pct, y=flagged.exposure_usd, mode="markers+text", name="Flagged",
                    marker=dict(size=11, color=SERIES[0], line=dict(color="white", width=2)), text=flagged.sku,
                    textposition=[nudge.get(x, "top center") for x in flagged.sku], textfont=dict(color=INK, size=11),
                    hovertemplate="%{text}<br>WAPE %{x:.1f}%<br>$%{y:,.0f}<extra></extra>")
    fig.update_layout(xaxis_title=f"WAPE %, last {t.REVIEW_WEEKS} weeks", yaxis_title="Simulated exposure, USD")
    st.plotly_chart(layout(fig, 420), width="stretch")

# ---------------------------------------------------------------- AI insights
elif page == "AI insights":
    st.title("AI insights")
    b1, b2, b3 = st.columns(3)
    typed_key = None
    if provider in ("anthropic", "foundry", "azure-openai"):
        with st.expander("API key (only needed for a live run)", expanded=False):
            typed_key = st.text_input(f"{pv.LABELS[provider]} key", type="password",
                                      help="Used for this run only and never saved. Leave blank to use the key "
                                           "in the environment, or a managed identity on Azure.")
    run_live = b1.button("Run AI analysis", type="primary", disabled=flagged.empty or not model)
    load_demo = b2.button("Load saved demo") or (st.query_params.get("demo") == "1" and not current_answer(model))

    if run_live:
        with st.spinner(f"Asking {model} to diagnose {len(flagged)} exceptions..."):
            try:
                if provider == "anthropic":
                    result, run = t.ask_claude(prompt, model, api_key=typed_key or os.environ.get("ANTHROPIC_API_KEY"))
                else:
                    result, run = t.ask_model(prompt, model, provider, api_key=typed_key or None)
            except SystemExit as err:
                st.error(str(err))
            except Exception as err:  # authentication, network or rate-limit errors from the SDK
                st.error(f"The live run failed ({type(err).__name__}). Check the {pv.LABELS[provider]} settings "
                         "or key, then try again.")
            else:
                fp = t.prompt_fingerprint(prompt, model)
                st.session_state["ai"][(model, fp)] = {"result": result, "run": run, "mode": "live"}
                if source == "Sample data":
                    t.save_cache(model, fp, result, run, provider)
                st.rerun()
    if load_demo:
        result, run = saved_answer(model)
        if result is None:
            st.warning(f"No saved answer for {model} on this data. Use Run AI analysis instead.")
        else:
            st.session_state["ai"][(model, t.prompt_fingerprint(prompt, model))] = {"result": result, "run": run, "mode": "cached"}
            st.rerun()

    ans = current_answer(model)
    if not ans:
        st.info("No AI results yet. Run a live analysis, or load the saved demo answer.")
        st.stop()
    result, run = ans["result"], ans["run"] or {}
    checks = t.validate(result, flagged, review, answer_key)
    s = t.summarize_checks(checks, len(flagged))

    if ans["mode"] == "live":
        st.markdown(pill("live", f"Live run · {model} · {run.get('seconds', '?')}s"
                         + (f" · ${run['cost_usd']:.4f}" if run.get("cost_usd") is not None else "")),
                    unsafe_allow_html=True)
    else:
        st.markdown(pill("cached", f"Saved demo answer · {model} · made for this exact data"), unsafe_allow_html=True)

    report = t.write_html(m, review, result, checks, model)
    b3.download_button("Download analysis report", report, f"forecast_triage_{model}.html", "text/html")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cited numbers verified", f"{s['cited_ok']}/{s['cited_total']}")
    c2.metric("Numbers in text found in data", f"{s['text_ok']}/{s['text_total']}")
    c3.metric("Flagged SKUs explained", f"{s['explained']}/{s['flagged']}")
    c4.metric("Diagnoses vs answer key", f"{s['diag_ok']}/{s['diag_total']}" if "diag_ok" in s else "no key")
    if s["missing"] or s["duplicates"] or s["extra"]:
        st.error(f"Missing: {', '.join(s['missing']) or 'none'} · Duplicates: {', '.join(s['duplicates']) or 'none'} · "
                 f"Invented: {', '.join(s['extra']) or 'none'}")
    st.subheader("S&OP summary")
    st.info(result.sop_summary)

    log = t.read_decisions(DECISIONS_LOG)
    diag = checks["diagnosis"].drop_duplicates("sku").set_index("sku") if checks["diagnosis"] is not None else None
    bad_text = checks["in_text"][~checks["in_text"].found_in_data]
    lookup = m.set_index("sku")
    for f in sorted(result.findings, key=lambda f: -(lookup.exposure_usd.get(f.sku, 0) or 0)):
        r = lookup.loc[f.sku] if f.sku in lookup.index else None
        with st.container(border=True):
            left, right = st.columns([3, 1])
            left.markdown(f"**{f.sku}** {r.description if r is not None else ''}  \n"
                          f"{f.issue_type.replace('_', ' ').title()} · {f.confidence} confidence")
            if r is not None and pd.notna(r.exposure_usd):
                right.markdown(f'<span class="pill" style="background:{PRIORITY_COLORS.get(r.priority, "#eee")}">'
                               f'{r.priority}</span> ${r.exposure_usd:,.0f}', unsafe_allow_html=True)
            st.markdown(f"#### {f.headline}")
            st.write(f.evidence)
            change = "no baseline change" if f.suggested_forecast_change_pct is None else f"baseline {f.suggested_forecast_change_pct:+.0f}%"
            st.markdown(f"**Action:** {f.recommended_action} *({change})*")
            notes = []
            if diag is not None and f.sku in diag.index:
                d = diag.loc[f.sku]
                notes.append(":green[Matches answer key]" if d.correct else f":red[Answer key says {d.planted_issue}]")
            unverified = bad_text[bad_text.sku == f.sku].number.tolist()
            notes.append(":red[Unverified numbers: " + ", ".join(f"{n:g}" for n in unverified) + "]" if unverified
                         else ":green[All numbers found in data]")
            st.markdown(" · ".join(notes))

            # Planner review: the AI recommends, a person decides
            last = t.last_decision(log, f.sku, data_id)
            if last is not None:
                note_txt = last.notes if isinstance(last.notes, str) else ""
                st.caption(f"Last planner decision on this dataset: **{last.decision}** on {last.timestamp}"
                           + (f" · note: {note_txt}" if note_txt else ""))
            with st.form(f"review_{f.sku}", border=False):
                d1, d2 = st.columns([2, 1])
                decision = d1.radio("Planner decision", ["Approve", "Modify", "Reject"], horizontal=True, key=f"d_{f.sku}")
                new_change = d2.number_input("Baseline change % (if modifying)",
                                             value=float(f.suggested_forecast_change_pct or 0), step=5.0, key=f"c_{f.sku}")
                note = st.text_input("Planner notes", key=f"n_{f.sku}")
                if st.form_submit_button("Save decision"):
                    final = (new_change if decision == "Modify"
                             else f.suggested_forecast_change_pct if decision == "Approve" else None)
                    t.append_decision(DECISIONS_LOG, {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"), "dataset_id": data_id,
                        "sku": f.sku, "model": model, "ai_issue": f.issue_type,
                        "ai_change_pct": f.suggested_forecast_change_pct, "decision": decision,
                        "final_change_pct": final, "notes": note,
                        "data_fingerprint": t.prompt_fingerprint(prompt, model)})
                    st.rerun()

    if DECISIONS_LOG.exists():
        with st.expander(f"Planner decision log (dataset {data_id})"):
            log = t.read_decisions(DECISIONS_LOG)
            mine = log[log.dataset_id == data_id]
            st.caption(f"{len(mine)} decision(s) on this dataset, {len(log) - len(mine)} on other datasets. "
                       "The download has all of them.")
            st.dataframe(mine.iloc[::-1], hide_index=True, width="stretch")
            st.download_button("Download decision log", DECISIONS_LOG.read_bytes(), "planner_decisions.csv", "text/csv")

# ---------------------------------------------------------------- model comparison
else:
    st.title("Model comparison")
    st.caption("Same prompt, same data, same checks. Time, tokens and cost appear only for runs made through "
               "the API; saved answers made without the API show 'not measured yet'.")
    rows = []
    for mdl in MODELS:
        a = current_answer(mdl)
        if a:
            result, run, mode = a["result"], a["run"] or {}, a["mode"]
        else:
            (result, run), mode = saved_answer(mdl), "saved"
        if result is None:
            continue
        run = run or {}
        s = t.summarize_checks(t.validate(result, flagged, review, answer_key), len(flagged))
        measured = run.get("source") == "api"
        rows.append({
            "Model": mdl,
            "Results": "Live run" if mode == "live" else "Saved demo",
            "Diagnosis accuracy": f"{s['diag_ok']}/{s['diag_total']}" if "diag_ok" in s else "no key",
            "Cited numbers verified": f"{s['cited_ok']}/{s['cited_total']}",
            "Text numbers in data": f"{s['text_ok']}/{s['text_total']}",
            "SKUs explained": f"{s['explained']}/{s['flagged']}",
            "Response time": f"{run['seconds']:.0f}s" if measured else "not measured yet",
            "Tokens in / out": f"{run['input_tokens']:,} / {run['output_tokens']:,}" if measured else "not measured yet",
            "API cost": f"${run['cost_usd']:.4f}" if measured and run.get("cost_usd") is not None
            else "billed by deployment" if measured else "not measured yet",
            "Cost per exception": f"${run['cost_usd'] / max(len(flagged), 1):.4f}" if measured and run.get("cost_usd") is not None
            else "billed by deployment" if measured else "not measured yet",
        })
    if not rows:
        st.info("No model results for this data yet. Run AI analysis on the AI insights page.")
    else:
        table = pd.DataFrame(rows).set_index("Model").T
        table.index.name = "Measure"
        st.dataframe(table, width="stretch", height=(len(table) + 1) * 36 + 8)
        st.markdown('<p class="note">API cost uses published per-token prices for each model. To measure time '
                    "and cost, run each model live on the AI insights page or with "
                    "<code>python triage.py --model MODEL</code>.</p>", unsafe_allow_html=True)
