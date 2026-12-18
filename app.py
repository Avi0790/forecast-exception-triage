"""Demand planning dashboard for the forecast exception triage.

Run:  streamlit run app.py
Uses the same calculations as triage.py and the saved Claude answers in output/.
All data is made up; dollar figures are simulated.
"""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import triage as t

NAVY, INK, MUTED, GRID = "#1b365d", "#1c2128", "#5b6573", "#e6e9ee"
SERIES = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3
GOOD, CRITICAL = "#1a7f37", "#b42318"
PRIORITY_COLORS = {"Critical": "#fde2e1", "High": "#fdebd3", "Medium": "#eef2f7", "Low": "#e3f4e8"}

st.set_page_config(page_title="Forecast Exception Triage", layout="wide")
st.markdown(f"""<style>
h1, h2, h3 {{ color: {NAVY}; }}
[data-testid="stMetricValue"] {{ color: {NAVY}; }}
[data-testid="stSidebar"] {{ background: #f5f7fa; }}
.note {{ color: {MUTED}; font-size: 0.85rem; }}
.pill {{ border-radius: 10px; padding: 1px 8px; font-weight: 600; font-size: 0.8rem; }}
</style>""", unsafe_allow_html=True)


def layout(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                      paper_bgcolor="white", font=dict(color=INK, size=13), hoverlabel=dict(bgcolor="white"),
                      legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


@st.cache_data
def load():
    m, review, answer_key, warnings = t.run_pipeline()
    df, _, _ = t.load_data()
    return m, review, answer_key, warnings, df


def saved_answer(model: str, flagged: pd.DataFrame, review: pd.DataFrame):
    path = t.cache_path(model)
    if not path.exists():
        return None, "No saved answer for this model yet. Run `python triage.py --model " + model + "`."
    saved = json.loads(path.read_text())
    fp = t.prompt_fingerprint(t.build_prompt(flagged, review), model)
    if saved.get("fingerprint") != fp:
        return None, "The saved answer was made for different data. Run triage.py again."
    return t.TriageResult.model_validate(saved["result"]), None


try:
    m, review, answer_key, warnings, full = load()
except t.DataError as err:
    st.error(f"Input data problem: {err}")
    st.stop()

flagged = m[m.flagged]
st.sidebar.title("Forecast triage")
PAGES = ["Executive overview", "Forecast analysis", "Exception management", "AI insights"]
start = int(st.query_params.get("page", 0)) if str(st.query_params.get("page", 0)).isdigit() else 0
page = st.sidebar.radio("Page", PAGES, index=min(start, len(PAGES) - 1))
model = st.sidebar.selectbox("Claude model", ["claude-opus-5-5", "claude-haiku-5-5"])
st.sidebar.markdown(f'<p class="note">Review window: last {t.REVIEW_WEEKS} weeks. Sample data only. '
                    "Dollar figures are simulated from made-up costs and prices.</p>", unsafe_allow_html=True)
for w in warnings:
    st.sidebar.warning(w)

# ---------------------------------------------------------------- overview
if page == "Executive overview":
    st.title("Executive overview")
    a, f = review.actual_units.sum(), review.forecast_units.sum()
    clean = review[review.clean == 1]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("SKUs reviewed", len(m))
    c2.metric("Exceptions flagged", len(flagged))
    c3.metric("Portfolio WAPE", f"{100 * review.abs_error.sum() / a:.1f}%")
    c4.metric("WAPE, clean weeks", f"{100 * clean.abs_error.sum() / clean.actual_units.sum():.1f}%",
              help="Leaves out stockout and promo weeks")
    c5.metric("Simulated $ exposure", f"${flagged.exposure_usd.sum():,.0f}")

    st.subheader("Where the money is: simulated exposure by flagged SKU")
    ex = flagged.sort_values("exposure_usd")
    fig = go.Figure()
    parts = [("lost_or_at_risk_margin_usd", "Margin lost or at risk"), ("markdown_risk_usd", "Markdown risk"),
             ("carrying_cost_usd", "Carrying cost")]
    for (col, name), color in zip(parts, SERIES):
        fig.add_bar(y=ex.sku, x=ex[col], name=name, orientation="h", marker=dict(color=color, line=dict(color="white", width=2)),
                    hovertemplate="%{y}<br>" + name + ": $%{x:,.0f}<extra></extra>")
    for _, r in ex.iterrows():
        fig.add_annotation(x=r.exposure_usd, y=r.sku, text=f" ${r.exposure_usd:,.0f} · {r.priority}",
                           showarrow=False, xanchor="left", font=dict(color=INK, size=12))
    fig.update_layout(barmode="stack", xaxis_title="Simulated USD, last 13 weeks")
    st.plotly_chart(layout(fig, 380), width="stretch")
    st.markdown('<p class="note">Margin lost or at risk = stockout lost units plus baseline under-forecast units, '
                "times unit margin. Markdown risk = 20% of excess inventory value. Carrying cost = 25% a year "
                "on excess inventory for 13 weeks.</p>", unsafe_allow_html=True)

    st.subheader("Portfolio forecast vs. actual, 52 weeks")
    wk = full.groupby("week_ending")[["forecast_units", "actual_units"]].sum().reset_index()
    fig = go.Figure()
    fig.add_scatter(x=wk.week_ending, y=wk.actual_units, name="Actual", line=dict(color=SERIES[0], width=2))
    fig.add_scatter(x=wk.week_ending, y=wk.forecast_units, name="Forecast", line=dict(color=MUTED, width=2, dash="dash"))
    fig.add_vrect(x0=sorted(review.week_ending.unique())[0], x1=wk.week_ending.iloc[-1], fillcolor="#eef2f7",
                  opacity=0.6, line_width=0, layer="below", annotation_text="Review window",
                  annotation_position="top left")
    fig.update_layout(hovermode="x unified", yaxis_title="Units per week")
    st.plotly_chart(layout(fig), width="stretch")

# ---------------------------------------------------------------- forecast analysis
elif page == "Forecast analysis":
    st.title("Forecast analysis")
    options = list(m.sku)
    wanted = st.query_params.get("sku")
    sku = st.selectbox("SKU", options, index=options.index(wanted) if wanted in options else 0, format_func=lambda s: f"{s}  {m.set_index('sku').loc[s, 'description']}")
    r = m.set_index("sku").loc[sku]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("WAPE", "n/a" if pd.isna(r.wape_pct) else f"{r.wape_pct:.1f}%")
    c2.metric("Adjusted WAPE", "n/a" if pd.isna(r.adj_wape_pct) else f"{r.adj_wape_pct:.1f}%",
              help="Leaves out stockout and promo weeks")
    c3.metric("Bias", "n/a" if pd.isna(r.bias_pct) else f"{r.bias_pct:+.1f}%")
    c4.metric("Tracking signal", f"{r.tracking_signal:+.1f}")
    c5.metric("Simulated exposure", f"${r.exposure_usd:,.0f}")
    if r.flagged:
        st.warning(f"Flagged: {r.flag_reasons}")

    s = full[full.sku == sku]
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
                 "WAPE %": "{:.1f}", "Adj. WAPE %": "{:.1f}", "Bias %": "{:+.1f}"}),
        hide_index=True, width="stretch", height=(len(table) + 1) * 36 + 8)

    st.subheader("Forecast error vs. dollars at stake")
    # Nudge labels of points that sit close together
    nudge = {"SH-0806-GR": "top right", "DB-090-NEW": "bottom left", "PL-RB-01": "middle left", "DB-150-GR": "middle right"}
    fig = go.Figure()
    fig.add_scatter(x=m[~m.flagged].wape_pct, y=m[~m.flagged].exposure_usd, mode="markers", name="Not flagged",
                    marker=dict(size=9, color="#c3c9d2", line=dict(color="white", width=2)), text=m[~m.flagged].sku,
                    hovertemplate="%{text}<br>WAPE %{x:.1f}%<br>$%{y:,.0f}<extra></extra>")
    fig.add_scatter(x=flagged.wape_pct, y=flagged.exposure_usd, mode="markers+text", name="Flagged",
                    marker=dict(size=11, color=SERIES[0], line=dict(color="white", width=2)), text=flagged.sku,
                    textposition=[nudge.get(x, "top center") for x in flagged.sku], textfont=dict(color=INK, size=11),
                    hovertemplate="%{text}<br>WAPE %{x:.1f}%<br>$%{y:,.0f}<extra></extra>")
    fig.update_layout(xaxis_title="WAPE %, last 13 weeks", yaxis_title="Simulated exposure, USD")
    st.plotly_chart(layout(fig, 420), width="stretch")

# ---------------------------------------------------------------- AI insights
else:
    st.title("AI insights")
    result, problem = saved_answer(model, flagged, review)
    if problem:
        st.info(problem)
        st.stop()
    checks = t.validate(result, flagged, review, answer_key)
    s = t.summarize_checks(checks, len(flagged))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cited numbers verified", f"{s['cited_ok']}/{s['cited_total']}")
    c2.metric("Numbers in text found in data", f"{s['text_ok']}/{s['text_total']}")
    c3.metric("Flagged SKUs explained", f"{s['explained']}/{s['flagged']}")
    if "diag_ok" in s:
        c4.metric("Diagnoses vs answer key", f"{s['diag_ok']}/{s['diag_total']}")
    if s["missing"] or s["duplicates"] or s["extra"]:
        st.error(f"Missing: {', '.join(s['missing']) or 'none'} · Duplicates: {', '.join(s['duplicates']) or 'none'} · "
                 f"Invented: {', '.join(s['extra']) or 'none'}")
    st.subheader("S&OP summary")
    st.info(result.sop_summary)

    diag = checks["diagnosis"].drop_duplicates("sku").set_index("sku") if checks["diagnosis"] is not None else None
    bad_text = checks["in_text"][~checks["in_text"].found_in_data]
    lookup = m.set_index("sku")
    for f in sorted(result.findings, key=lambda f: -lookup.exposure_usd.get(f.sku, 0)):
        r = lookup.loc[f.sku] if f.sku in lookup.index else None
        with st.container(border=True):
            left, right = st.columns([3, 1])
            label = f"**{f.sku}** {r.description if r is not None else ''}"
            left.markdown(f"{label}  \n{f.issue_type.replace('_', ' ').title()} · {f.confidence} confidence")
            if r is not None:
                right.markdown(f'<span class="pill" style="background:{PRIORITY_COLORS.get(r.priority, "#eee")}">'
                               f'{r.priority}</span> ${r.exposure_usd:,.0f}', unsafe_allow_html=True)
            st.markdown(f"#### {f.headline}")
            st.write(f.evidence)
            change = "no baseline change" if f.suggested_forecast_change_pct is None else f"baseline {f.suggested_forecast_change_pct:+.0f}%"
            st.markdown(f"**Action:** {f.recommended_action} *({change})*")
            notes = []
            if diag is not None and f.sku in diag.index:
                d = diag.loc[f.sku]
                notes.append(f":green[Matches answer key]" if d.correct else f":red[Answer key says {d.planted_issue}]")
            unverified = bad_text[bad_text.sku == f.sku].number.tolist()
            notes.append(":red[Unverified numbers: " + ", ".join(f"{n:g}" for n in unverified) + "]" if unverified
                         else ":green[All numbers found in data]")
            st.markdown(" · ".join(notes))
