"""AML transaction monitoring dashboard.

Reads the JSON files that pipeline/pipeline.py writes (results/dashboard/*.json, copied
into data/) and the validation reports (reports/*.md). Run with:  streamlit run app.py
"""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

# Colours. The model is blue; the rules (the champion) are grey context; green/amber/red only for status.
MODEL = "#2a78d6"
MODEL_PALE = "#b7d3f6"
RULES = "#a3a29c"
VIOLET = "#6250d6"
GROUP_COLORS = {"Graph": "#eb6834", "Velocity": "#1baf7a", "Transaction": VIOLET}
STATUS = {"ok": "#0ca30c", "warn": "#e09b00", "breach": "#d03b3b"}
STATUS_TINT = {"ok": "rgba(12,163,12,0.07)", "warn": "rgba(250,178,25,0.12)", "breach": "rgba(208,59,59,0.09)"}
ICON = {"ok": "✓", "warn": "!", "breach": "✕"}
INK_2 = "#52514e"
GRID = "rgba(0,0,0,0.08)"
SEQ = [[0, "#eef4fc"], [1, "#0d366b"]]

# Monitoring limits as (warn, breach). Illustrative; in a bank they'd be agreed with model risk.
LIMITS = {
    "drop": (0.10, 0.25),         # relative fall from validation
    "volume": (0.20, 0.50),       # busiest test day over the budget
    "psi": (0.10, 0.25),
    "calibration": (0.10, 0.20),  # |predicted - actual| in score bands with 100+ transfers
    "data_checks": (1, 3),        # data-quality warnings
    "dead_rules": (1, 3),         # rules that caught nothing on the test days
}

st.set_page_config(page_title="Transaction Monitoring", page_icon="🔎", layout="wide")

st.markdown(
    """
<style>
.block-container { padding-top: 2.2rem; }
.fc-grid { display: grid; gap: 8px; }
.fc-cm { grid-template-columns: auto 1fr 1fr; font-variant-numeric: tabular-nums; }
.fc-cm .h { font-size: 0.8rem; color: #52514e; text-align: center; }
.fc-cm .rh { font-size: 0.8rem; color: #52514e; align-self: center; padding-right: 4px; }
.fc-cm .c { border-radius: 8px; padding: 12px 6px; text-align: center; min-height: 92px; display: flex; flex-direction: column; justify-content: center; }
.fc-cm .v { font-size: 1.45rem; line-height: 1.2; }
.fc-cm .l { font-size: 0.85rem; }
.fc-cm .r { font-size: 0.78rem; color: #52514e; }
.fc-checks { grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); }
.fc-chk { border-left: 4px solid; border-radius: 6px; padding: 8px 12px; }
.fc-chk .n { font-size: 0.85rem; font-weight: 600; }
.fc-chk .v { font-size: 1.3rem; font-variant-numeric: tabular-nums; }
.fc-chk .ref { font-size: 0.8rem; color: #52514e; }
.fc-chk .note { font-size: 0.78rem; color: #52514e; }
.fc-chips { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 0.85rem; color: #52514e; margin: 2px 0 6px; }
.fc-flow { display: flex; flex-wrap: wrap; gap: 6px; align-items: stretch; }
.fc-flow .s { flex: 1 1 110px; border: 1px solid #e3e2dc; border-radius: 8px; padding: 8px 10px; background: #fff; }
.fc-flow .k { font-size: 0.75rem; color: #2a78d6; font-weight: 700; }
.fc-flow .n { font-weight: 600; font-size: 0.95rem; }
.fc-flow .v { font-size: 0.85rem; font-variant-numeric: tabular-nums; }
.fc-flow .t { font-size: 0.75rem; color: #52514e; }
.fc-flow .a { align-self: center; color: #a3a29c; }
.fc-grounds { margin: 6px 0 4px; padding-left: 0; list-style: none; }
.fc-grounds li { border-left: 3px solid #2a78d6; padding: 4px 10px; margin-bottom: 5px; background: #f6f9fe; border-radius: 4px; font-size: 0.9rem; }
.fc-grounds .i { font-size: 0.75rem; color: #52514e; display: block; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------- data ----------
@st.cache_data
def load(name: str) -> pd.DataFrame:
    with open(DATA / f"{name}.json") as f:
        return pd.DataFrame(json.load(f)["rows"])


def load_opt(name: str) -> pd.DataFrame | None:
    return load(name) if (DATA / f"{name}.json").exists() else None


kpis = load("kpis").iloc[0]
op = load("operating_points")
pr = load("pr_curve")
daily = load("daily").sort_values("date")
calib = load("calibration")
typ = load("typology_coverage")
seg = load("segments")
rules = load("rules")
sg = load("shap_global")
sp = load("shap_points")
sl = load("shap_local")
queue = load("alert_queue")
fdrift = load("feature_drift")
dq = load("data_quality")
card = load("model_card")
ind = load_opt("indicators")
tind = load_opt("typology_indicators")
combo = load_opt("indicator_combos")
hourly = load_opt("hourly")
tune = load_opt("rule_tuning")
variants = load_opt("validation_variants")
vtests = load_opt("validation_tests")
runs = load_opt("run_log")
days_df = load_opt("days")

FEATURE_NAMES = {
    "fmt": "Payment type", "s_pagerank": "Sender PageRank", "r_pagerank": "Receiver PageRank",
    "s_secs_since_prev_out": "Sender idle time", "s_secs_since_prev_in": "Sender time since inflow",
    "r_secs_since_prev_in": "Receiver time since inflow", "log_amount_usd": "Amount", "first_pair": "New payee",
    "s_out_sofar": "Sender txns to date", "s_in_sofar": "Sender inflows to date", "r_out_sofar": "Receiver outflows to date",
    "r_in_sofar": "Receiver inflows to date", "r_distinct_payers": "Receiver unique payers",
    "s_distinct_payees": "Sender unique payees", "s_pass_ratio": "Sender pass-through", "r_pass_ratio": "Receiver pass-through",
    "s_out_24h": "Sender txns 24h", "s_out_1h": "Sender txns 1h", "s_in_24h": "Sender inflows 24h",
    "s_sum_out_24h_log": "Sender value out 24h", "r_sum_in_24h_log": "Receiver value in 24h",
    "r_in_24h": "Receiver inflows 24h", "r_in_1h": "Receiver inflows 1h", "r_out_24h": "Receiver outflows 24h",
    "s_new_payees_24h": "Sender new payees 24h", "r_new_payers_24h": "Receiver new payers 24h",
    "s_out_72h": "Sender txns 72h", "s_in_72h": "Sender inflows 72h", "r_in_72h": "Receiver inflows 72h",
    "r_out_72h": "Receiver outflows 72h", "s_new_payees_72h": "Sender new payees 72h", "r_new_payers_72h": "Receiver new payers 72h",
    "s_amt_vs_usual": "Amount vs sender norm", "cur_paid": "Payment currency", "cur_recv": "Receiving currency",
    "cross_currency": "Cross-currency", "same_bank": "Same bank", "self_transfer": "Self-transfer",
    "dow": "Day of week", "hour": "Hour",
}
for _df in (sg, sp, sl, fdrift):
    _df["label"] = _df.feature.map(FEATURE_NAMES).fillna(_df.label)


def typology_name(t: str) -> str:
    if t in ("Not in a named pattern", "UNATTRIBUTED"):
        return "Other"
    return t.capitalize() if isinstance(t, str) and t.isupper() else t


typ["typology"] = typ.typology.map(typology_name)
queue["typology"] = queue.typology.map(typology_name)
if tind is not None:
    tind["typology"] = tind.typology.map(typology_name)
rules["rule"] = rules.rule.replace({"Dormant then active": "Dormant reactivation", "Large first payment": "Large new payee"})
if tune is not None:
    tune["rule"] = tune.rule.replace({"Dormant then active": "Dormant reactivation", "Large first payment": "Large new payee"})
DQ_NAMES = {"Exact duplicate rows": "duplicates", "Days after 2022-09-10 removed": "tail days dropped"}

BUDGETS = sorted(int(b) for b in op.budget_per_day.unique())
DEFAULT_BUDGET = int(kpis.default_budget_per_day)
N_TEST = int(kpis.test_transactions)
N_LAUND = int(kpis.test_laundering)
N_NORMAL = N_TEST - N_LAUND
CARD = card.set_index("field").value
ADOPTED = runs[runs.decision == "Adopted"].iloc[-1] if runs is not None and (runs.decision == "Adopted").any() else None
N_PASS = int((vtests.status == "pass").sum()) if vtests is not None else None


# ---------- formatting ----------
def pct(v) -> str:
    if v is None or pd.isna(v):
        return "—"
    p = float(v) * 100
    if p == 0:
        return "0%"
    if abs(p) < 1:
        return f"{p:.2f}%"
    if abs(p) < 10:
        return f"{p:.1f}%"
    if 99 < p < 100:
        return f"{p:.2f}%"
    return f"{p:.0f}%"


def num(v) -> str:
    return "—" if v is None or pd.isna(v) else f"{float(v):,.0f}"


def short(v: float) -> str:
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= div:
            return f"{v / div:.3g}{suf}"
    return f"{v:,.0f}"


def day(s, weekday=True) -> str:
    t = pd.Timestamp(s)
    return f"{t:%a} {t.day} {t:%b}" if weekday else f"{t.day} {t:%b}"


def period(text: str) -> str:
    a, b = (pd.Timestamp(x) for x in str(text).split(" to "))
    return f"{a.day}–{b.day} {b:%b %Y}" if (a.year, a.month) == (b.year, b.month) else f"{day(a, False)} – {day(b, False)} {b:%Y}"


def dur(s: float) -> str:
    if s < 3600:
        return f"{s / 60:.0f} min"
    if s < 86400:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} days"


def value_text(feature: str, v) -> str:
    if v is None or v == "" or (isinstance(v, float) and np.isnan(v)):
        return ""
    if v == "missing":
        return "none"
    try:
        n = float(str(v).replace(",", ""))
    except ValueError:
        return str(v)
    if "secs_since" in feature:
        return dur(n)
    if feature == "log_amount_usd" or feature.endswith("_24h_log"):
        return f"${10 ** n - 1:,.0f}"
    if "pagerank" in feature:
        return f"{10 ** n:.1f}× average"
    if feature == "s_amt_vs_usual":
        return f"{10 ** n:.1f}× usual"
    if feature in ("first_pair", "cross_currency", "same_bank", "self_transfer"):
        return "yes" if n == 1 else "no"
    return str(v)


def grade(v: float, lim: tuple) -> str:
    warn, breach = lim
    return "breach" if v >= breach else "warn" if v >= warn else "ok"


def md_safe(text: str) -> str:
    return str(text).replace("$", "\\$")


# ---------- derived figures ----------
def at_budget(method: str, budget: int) -> pd.Series:
    return op[(op.method == method) & (op.budget_per_day == budget)].iloc[0]


def fp_rate(row: pd.Series):
    return row.false_alarms / row.test_alerts if row.test_alerts > 0 else np.nan


def scorecard() -> list[dict]:
    out = []
    drop_note = f"warn −{LIMITS['drop'][0]:.0%} · breach −{LIMITS['drop'][1]:.0%}"
    out.append(dict(check="PR-AUC", value=f"{kpis.model_pr_auc:.3f}", ref=f"val {kpis.valid_pr_auc:.3f}",
                    status=grade(1 - kpis.model_pr_auc / kpis.valid_pr_auc, LIMITS["drop"]), note=drop_note))
    m = at_budget("model", DEFAULT_BUDGET)
    out.append(dict(check="Detection rate", value=pct(m.recall), ref=f"val {pct(m.valid_recall)}",
                    status=grade(1 - m.recall / m.valid_recall, LIMITS["drop"]), note=drop_note))
    test = daily[daily.period.str.startswith("Test")]
    busy = test.loc[test.model_alerts.idxmax()]
    out.append(dict(check="Peak alert volume", value=num(busy.model_alerts), ref=f"budget {DEFAULT_BUDGET}",
                    status=grade(busy.model_alerts / DEFAULT_BUDGET - 1, LIMITS["volume"]),
                    note=f"{day(busy.date)} · warn +{LIMITS['volume'][0]:.0%} · breach +{LIMITS['volume'][1]:.0%}"))
    sp_ = test.loc[test.score_psi.idxmax()]
    out.append(dict(check="Score PSI", value=f"{sp_.score_psi:.2f}", ref="",
                    status=grade(sp_.score_psi, LIMITS["psi"]),
                    note=f"{day(sp_.date)} · warn {LIMITS['psi'][0]:.2f} · breach {LIMITS['psi'][1]:.2f}"))
    fd = fdrift.loc[fdrift.psi.idxmax()]
    out.append(dict(check="Feature PSI", value=f"{fd.psi:.2f}", ref="", status=grade(fd.psi, LIMITS["psi"]),
                    note=f"{fd.label} · {day(fd.date)}"))
    bands = calib[calib.n >= 100].assign(gap=lambda d: (d.mean_predicted - d.observed_rate).abs())
    cb = bands.loc[bands.gap.idxmax()]
    out.append(dict(check="Calibration gap", value=f"{cb.gap * 100:.1f} pts", ref="", status=grade(cb.gap, LIMITS["calibration"]),
                    note=f"Band {cb.bin} · warn {LIMITS['calibration'][0] * 100:.0f} · breach {LIMITS['calibration'][1] * 100:.0f} pts"))
    warns = dq[dq.status == "warn"]
    names = [DQ_NAMES.get(str(c).split(" (")[0], str(c).split(" (")[0]) for c in warns.check]
    out.append(dict(check="Data quality", value=str(len(warns)), ref="warnings", status=grade(len(warns), LIMITS["data_checks"]),
                    note=", ".join(names).capitalize()))
    dead = rules[~(rules.test_caught > 0)]
    out.append(dict(check="Unproductive rules", value=str(len(dead)), ref=f"of {len(rules)}", status=grade(len(dead), LIMITS["dead_rules"]),
                    note=", ".join(dead.rule)))
    return out


CHECKS = scorecard()
N_BREACH = sum(c["status"] == "breach" for c in CHECKS)
N_WARN = sum(c["status"] == "warn" for c in CHECKS)


# ---------- chart helpers ----------
def style(fig: go.Figure, height: int, *, legend: bool = True, hover: str = "closest") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=10, t=30 if legend else 6, b=0),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title=None),
        hovermode=hover,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
        bargap=0.3,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=GRID, ticks="")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, key=key, config={"displayModeBar": False})


def card_head(title: str, sub: str | None = None) -> None:
    st.markdown(f"**{title}**")
    if sub:
        st.caption(sub)


def pending() -> None:
    st.info("Appears after the next pipeline run.", icon="⏳")


def check_cards(items: list[dict], with_ref: bool = True) -> str:
    return "".join(
        f"<div class='fc-chk' style='border-color:{STATUS[c['status']]}; background:{STATUS_TINT[c['status']]}'>"
        f"<div class='n'><span style='color:{STATUS[c['status']]}'>{ICON[c['status']]}</span> {escape(c['check'])}</div>"
        f"<div class='v'>{escape(c['value'])} <span class='ref'>{escape(c['ref']) if with_ref else ''}</span></div>"
        f"<div class='note'>{escape(c['note'])}</div></div>"
        for c in items
    )


def budget_chart(metric: str, budget: int, height: int) -> go.Figure:
    fig = go.Figure()
    for m, name, color in (("model", "Model", MODEL), ("rules", "Rules", RULES)):
        s = op[op.method == m].sort_values("budget_per_day")
        fig.add_scatter(
            x=s.budget_per_day, y=s[metric], name=name, mode="lines+markers",
            line=dict(color=color, width=2.5), marker=dict(color=color, size=6),
            customdata=np.stack([s.caught, s.false_alarms], axis=-1),
            hovertemplate=f"{name}: %{{y:.1%}} · %{{customdata[0]:,}} caught, %{{customdata[1]:,}} false positives<extra></extra>",
        )
        cur = s[s.budget_per_day == budget]
        fig.add_scatter(x=cur.budget_per_day, y=cur[metric], mode="markers", showlegend=False, hoverinfo="skip",
                        marker=dict(color=color, size=12, line=dict(color="white", width=2)))
    fig.add_vline(x=budget, line=dict(color=INK_2, dash="dash", width=1))
    fig.update_xaxes(type="log", tickvals=[5, 10, 30, 100, 300, 1000, 3000], title="Alerts / day (log)")
    fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
    return style(fig, height, hover="x unified")


def shap_bars(n: int, height: int) -> go.Figure:
    s = sg.sort_values("rank").head(n)
    share = sg.groupby("group").mean_abs_shap.sum() / sg.mean_abs_shap.sum()
    fig = go.Figure()
    for g, c in GROUP_COLORS.items():
        t = s[s.group == g]
        fig.add_bar(x=t.mean_abs_shap, y=t.label, orientation="h", name=f"{g} {share.get(g, 0):.0%}", marker_color=c,
                    text=[f"{v:.2f}" for v in t.mean_abs_shap], textposition="outside", cliponaxis=False,
                    hovertemplate=f"%{{y}}<br>{g} feature<br>mean |SHAP| %{{x:.3f}} log-odds<extra></extra>")
    fig.update_yaxes(categoryorder="array", categoryarray=list(s.label)[::-1], showgrid=False)
    fig.update_xaxes(showticklabels=False, range=[0, s.mean_abs_shap.max() * 1.18])
    fig.update_layout(barmode="overlay")
    return style(fig, height)


# ---------- sidebar ----------
if "budget" not in st.session_state:
    st.session_state.budget = DEFAULT_BUDGET

with st.sidebar:
    budget = st.select_slider("Alert budget / day", options=BUDGETS, key="budget",
                              help="Daily alert capacity. The threshold is set on validation and applied to test unchanged.")
    st.button("Reset", disabled=budget == DEFAULT_BUDGET,
              on_click=lambda: st.session_state.update(budget=DEFAULT_BUDGET))
    st.caption(f"Default {DEFAULT_BUDGET} · best F1 on validation")
    st.divider()
    st.caption(
        "**Data** IBM AML HI-Small (synthetic)  \n"
        f"**Model** LightGBM {CARD.get('Version', '').replace(' (demo)', '')}  \n"
        f"**Baseline** 6-scenario rules  \n**Test** {period(kpis.test_period)}"
    )
    with st.expander("Model card"):
        for r in card.itertuples():
            st.markdown(f"**{r.field}**  \n{md_safe(r.value)}")

m_row, r_row = at_budget("model", budget), at_budget("rules", budget)
version = CARD.get("Version", "")

# ---------- header ----------
st.markdown("## Transaction Monitoring")
st.caption(f"Test {period(kpis.test_period)} · {short(N_TEST)} txns · {N_LAUND:,} laundering · model {version} · budget {budget:,}/day")

flags = N_BREACH + N_WARN
tabs = st.tabs(["Overview", "Workflow", "Indicators", "Thresholds", "Validation", "Explainability", "Alert review",
                f"Monitoring ({flags})" if flags else "Monitoring", "Run log"])
n_val = int((~daily.period.str.startswith("Test")).sum())

# ---------- Overview ----------
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Alerts / day", num(m_row.test_alerts_per_day),
                f"{m_row.test_alerts_per_day - r_row.test_alerts_per_day:+,.0f} vs rules",
                delta_color="inverse", border=True,
                help=f"Test-period average. Rules: {num(r_row.test_alerts_per_day)}.")
    c[1].metric("Detection rate", pct(m_row.recall), f"{(m_row.recall - r_row.recall) * 100:+.0f} pts vs rules",
                border=True, help=f"Recall: share of laundering txns alerted. Rules: {pct(r_row.recall)}.")
    fm, fr = fp_rate(m_row), fp_rate(r_row)
    c[2].metric("False positive rate", pct(fm),
                f"{(fm - fr) * 100:+.0f} pts vs rules" if not (pd.isna(fm) or pd.isna(fr)) else None,
                delta_color="inverse", border=True, help=f"Share of alerts that are not laundering. Rules: {pct(fr)}.")
    c[3].metric("PR-AUC", f"{kpis.model_pr_auc:.2f}",
                f"{kpis.model_pr_auc / kpis.rules_pr_auc:.0f}× rules", border=True,
                help=f"All thresholds. Rules {kpis.rules_pr_auc:.3f}, random {kpis.baseline_pr_auc:.4f}.")

    left, right = st.columns([2, 1])
    with left, st.container(border=True):
        card_head("Detection rate by budget", "Test · dashed = selected")
        show(budget_chart("recall", budget, 330), "ov_recall")
    with right, st.container(border=True):
        card_head("Alert outcomes", "Test · model, rules in grey")
        cells = [
            ("Caught", True, m_row.caught, m_row.recall, r_row.caught),
            ("Missed", False, m_row.missed, m_row.missed / N_LAUND, r_row.missed),
            ("False positive", False, m_row.false_alarms, m_row.false_alarms / N_NORMAL, r_row.false_alarms),
            ("Cleared", True, N_NORMAL - m_row.false_alarms, (N_NORMAL - m_row.false_alarms) / N_NORMAL, N_NORMAL - r_row.false_alarms),
        ]

        def cell(label, good, value, share, rules_value):
            bg = f"background: rgba(42,120,214,{0.10 + 0.40 * share:.2f});" if good else "border: 1px dashed #a3a29c;"
            return (f"<div class='c' style='{bg}'><div class='v'>{num(value)}</div>"
                    f"<div class='l'>{label} · {pct(share)}</div><div class='r'>rules {num(rules_value)}</div></div>")

        st.markdown(
            "<div class='fc-grid fc-cm'><div></div><div class='h'>Alerted</div><div class='h'>Not alerted</div>"
            f"<div class='rh'>Laundering</div>{cell(*cells[0])}{cell(*cells[1])}"
            f"<div class='rh'>Normal</div>{cell(*cells[2])}{cell(*cells[3])}</div>",
            unsafe_allow_html=True,
        )

    l2, r2 = st.columns(2)
    with l2, st.container(border=True):
        card_head("Top drivers", "Mean |SHAP|")
        show(shap_bars(6, 250), "ov_shap")
    with r2, st.container(border=True):
        failed = [] if vtests is None else [
            dict(check=t.test, value="", ref="", status="breach", note=f"Failed validation · {t.result}")
            for t in vtests.itertuples() if t.status == "fail"]
        flagged = failed + sorted((c for c in CHECKS if c["status"] != "ok"), key=lambda c: c["status"] != "breach")
        sub = (f"Validation {N_PASS}/{len(vtests)} passed · " if vtests is not None else "") + f"{N_BREACH} breach · {N_WARN} warning"
        card_head("Status", sub)
        if not flagged:
            st.success("All checks within limits.")
        st.markdown(f"<div class='fc-grid'>{check_cards(flagged, with_ref=False)}</div>", unsafe_allow_html=True)

# ---------- Workflow ----------
with tabs[1]:
    n_typ = int((typ.typology != "Other").sum())
    steps = [
        ("Typologies", f"{n_typ} patterns", "Indicators"),
        ("Indicators", f"{len(ind)} red flags" if ind is not None else "red flags", "Indicators"),
        ("Ledger data", "6 fields", "Indicators"),
        ("Features", f"{ADOPTED.features} features" if ADOPTED is not None else "velocity + graph", "Explainability"),
        ("Model", f"LightGBM · {ADOPTED.trees} trees" if ADOPTED is not None else "LightGBM", "Validation"),
        ("Threshold", f"{DEFAULT_BUDGET} alerts/day", "Thresholds"),
        ("Validation", f"{N_PASS}/{len(vtests)} tests passed" if vtests is not None else "test register", "Validation"),
        ("Explain", "SHAP + grounds", "Alert review"),
        ("Monitor", f"{len(CHECKS)} health checks", "Monitoring"),
        ("Document", f"{len(runs)} runs logged" if runs is not None else "run log", "Run log"),
    ]
    with st.container(border=True):
        card_head("Model lifecycle", "Each step has its own tab")
        html = "<div class='a'>→</div>".join(
            f"<div class='s'><div class='k'>{i + 1}</div><div class='n'>{escape(n)}</div><div class='v'>{escape(v)}</div>"
            f"<div class='t'>{escape(t)}</div></div>" for i, (n, v, t) in enumerate(steps))
        st.markdown(f"<div class='fc-flow'>{html}</div>", unsafe_allow_html=True)
    a, b = st.columns([3, 2])
    with a, st.container(border=True):
        card_head("Data split", "By day · thresholds and early stopping on validation · test untouched until the end")
        if days_df is None:
            pending()
        else:
            role_color = {"Burn-in": "#d9d8d2", "Train": MODEL_PALE, "Validation": "#6fa5e6", "Test": MODEL}
            fig = go.Figure()
            for role, color in role_color.items():
                d = days_df[days_df.role == role]
                fig.add_bar(x=[day(x) for x in d.date], y=d.transactions, name=role, marker_color=color,
                            customdata=d.laundering, text=[short(v) for v in d.transactions], textposition="outside",
                            cliponaxis=False, hovertemplate="%{x}<br>%{y:,} txns, %{customdata:,} laundering<extra></extra>")
            fig.update_xaxes(categoryorder="array", categoryarray=[day(x) for x in days_df.date])
            fig.update_yaxes(showticklabels=False, range=[0, days_df.transactions.max() * 1.2])
            show(style(fig, 260), "wf_split")
    with b, st.container(border=True):
        card_head("Decision trail", "Each run: one change, a reason, a decision")
        if runs is None:
            pending()
        else:
            for r in runs.itertuples():
                colour = STATUS["ok"] if r.decision == "Adopted" else STATUS["breach"]
                st.markdown(f"<div class='fc-chk' style='border-color:{colour}; margin-bottom:6px'>"
                            f"<div class='n'>{escape(r.version)} · <span style='color:{colour}'>{escape(r.decision)}</span></div>"
                            f"<div class='note'>{escape(r.change)}</div></div>", unsafe_allow_html=True)

# ---------- Indicators ----------
with tabs[2]:
    if ind is None:
        pending()
    else:
        with st.container(border=True):
            card_head("Typology → indicator → data", "Which red flags each pattern should trigger, and the ledger fields behind them")
            typ_nodes = sorted({typology_name(x.strip()) for s in ind.typologies for x in s.split(",")} - {"General"}) + ["General"]
            ind_nodes = list(ind.indicator)
            fld_nodes = sorted({x.strip() for s in ind.fields for x in s.split(",")})
            nodes = typ_nodes + ind_nodes + fld_nodes
            idx = {n: i for i, n in enumerate(nodes)}
            src, dst = [], []
            for r in ind.itertuples():
                for ty in r.typologies.split(","):
                    src.append(idx[typology_name(ty.strip())])
                    dst.append(idx[r.indicator])
                for fl in r.fields.split(","):
                    src.append(idx[r.indicator])
                    dst.append(idx[fl.strip()])
            colors = [RULES] * len(typ_nodes) + [MODEL] * len(ind_nodes) + [VIOLET] * len(fld_nodes)
            fig = go.Figure(go.Sankey(
                arrangement="snap",
                node=dict(label=nodes, color=colors, pad=8, thickness=12, line=dict(width=0)),
                link=dict(source=src, target=dst, value=[1] * len(src), color="rgba(42,120,214,0.12)"),
            ))
            fig.update_layout(height=470, margin=dict(l=0, r=0, t=6, b=6), font=dict(size=12), paper_bgcolor="rgba(0,0,0,0)")
            show(fig, "ind_sankey")
        a, b = st.columns([1, 1.4])
        with a, st.container(border=True):
            card_head("Indicator lift", "Laundering rate when it fires ÷ base rate · bar train, ◆ test")
            d = ind.sort_values("train_lift", na_position="first")
            fig = go.Figure()
            fig.add_bar(y=d.indicator, x=d.train_lift, orientation="h", marker_color=MODEL, name="Train",
                        customdata=np.stack([d.train_flag_rate, d.train_recall, d.logic], axis=-1),
                        hovertemplate="%{y}: %{x:.1f}×<br>%{customdata[2]}<br>fires on %{customdata[0]:.2%} of txns, "
                                      "%{customdata[1]:.0%} of laundering<extra></extra>")
            fig.add_scatter(y=d.indicator, x=d.test_lift, mode="markers", name="Test",
                            marker=dict(symbol="diamond", size=9, color="#0b0b0b"), hovertemplate="%{y}: test %{x:.1f}×<extra></extra>")
            fig.add_vline(x=1, line=dict(color=INK_2, dash="dash", width=1), annotation_text="no signal",
                          annotation_position="top", annotation_font_color=INK_2)
            fig.update_xaxes(type="log", title="Lift (log)")
            show(style(fig, 430), "ind_lift")
        with b, st.container(border=True):
            card_head("Typology fingerprint", "Train · share of each pattern's laundering that trips the flag · bold = expected")
            if tind is None:
                pending()
            else:
                rows_ = [t for t in dict.fromkeys(tind.typology)]
                piv = tind.pivot_table(index="typology", columns="indicator", values="share", sort=False).reindex(index=rows_, columns=ind_nodes)
                mp = tind.pivot_table(index="typology", columns="indicator", values="mapped", aggfunc="first", sort=False).reindex(index=rows_, columns=ind_nodes)
                text = [[(f"<b>{v:.0%}</b>" if m_ else f"{v:.0%}") for v, m_ in zip(rv, rm)] for rv, rm in zip(piv.to_numpy(), mp.to_numpy())]
                fig = go.Figure(go.Heatmap(z=piv.to_numpy(), x=ind_nodes, y=rows_, text=text, texttemplate="%{text}",
                                           colorscale=SEQ, zmin=0, zmax=1, showscale=False, xgap=2, ygap=2,
                                           hovertemplate="%{y} · %{x}: %{z:.0%}<extra></extra>"))
                fig.update_yaxes(autorange="reversed", showgrid=False)
                fig.update_xaxes(side="top", tickangle=-35)
                show(style(fig, 430, legend=False), "ind_fp")
        a, b, c3 = st.columns(3)
        with a, st.container(border=True):
            card_head("Night-time check", "Train · laundering rate by hour · 23:00–06:00 shaded")
            if hourly is None:
                pending()
            else:
                night = (hourly.hour >= 23) | (hourly.hour < 6)
                base = hourly.laundering.sum() / hourly.transactions.sum()
                fig = go.Figure()
                fig.add_bar(x=hourly.hour, y=hourly.rate, marker_color=[MODEL if n else MODEL_PALE for n in night],
                            customdata=np.stack([hourly.transactions, hourly.laundering], axis=-1), showlegend=False,
                            hovertemplate="%{x}:00 · %{y:.3%}<br>%{customdata[0]:,} txns, %{customdata[1]:,} laundering<extra></extra>")
                fig.add_hline(y=base, line=dict(color=INK_2, dash="dash", width=1), annotation_text=f"all hours {base:.3%}",
                              annotation_position="top left", annotation_font_color=INK_2)
                fig.update_yaxes(tickformat=".2%")
                fig.update_xaxes(tickvals=[0, 6, 12, 18, 23])
                show(style(fig, 280, legend=False), "ind_hour")
        with b, st.container(border=True):
            card_head("Flags combined", "Test · laundering rate by number of flags firing")
            if combo is None:
                pending()
            else:
                d = combo[combo.transactions > 0]
                fig = go.Figure()
                fig.add_bar(x=d.indicators, y=d.rate, marker_color=MODEL, text=[pct(v) for v in d.rate], textposition="outside",
                            cliponaxis=False, showlegend=False,
                            customdata=np.stack([d.transactions, d.laundering, d.model_alerted.fillna(0)], axis=-1),
                            hovertemplate="%{x} flags · %{y:.2%}<br>%{customdata[0]:,} txns, %{customdata[1]:,} laundering"
                                          "<br>model alerts %{customdata[2]:.1%}<extra></extra>")
                fig.update_yaxes(type="log", showticklabels=False)
                fig.update_xaxes(title="Flags firing")
                show(style(fig, 280, legend=False), "ind_combo")
        with c3, st.container(border=True):
            card_head("Weight in the model", "Mean |SHAP| of the feature behind each flag")
            w = ind.dropna(subset=["feature"]).merge(sg[["feature", "mean_abs_shap", "label"]], on="feature", how="left")
            w = w.sort_values("mean_abs_shap")
            fig = go.Figure()
            fig.add_bar(y=w.indicator, x=w.mean_abs_shap, orientation="h", marker_color=MODEL, showlegend=False,
                        customdata=w.label, hovertemplate="%{y}<br>feature: %{customdata}<br>mean |SHAP| %{x:.3f}<extra></extra>",
                        text=[f"{v:.2f}" for v in w.mean_abs_shap], textposition="outside", cliponaxis=False)
            fig.update_xaxes(showticklabels=False, range=[0, w.mean_abs_shap.max() * 1.25])
            show(style(fig, 280, legend=False), "ind_weight")

# ---------- Thresholds ----------
with tabs[3]:
    a, b = st.columns(2)
    with a, st.container(border=True):
        card_head("Budget selection", f"Validation · {DEFAULT_BUDGET}/day has the best F1")
        s = op[op.method == "model"].sort_values("budget_per_day")
        f1 = 2 * s.valid_precision * s.valid_recall / (s.valid_precision + s.valid_recall)
        fig = go.Figure()
        for y_, name, dash in ((s.valid_precision, "Precision", "dot"), (s.valid_recall, "Recall", "solid"), (f1, "F1", "solid")):
            fig.add_scatter(x=s.budget_per_day, y=y_, name=name, mode="lines+markers",
                            line=dict(color=MODEL if name != "F1" else "#0b0b0b", width=2.5 if name != "F1" else 2, dash=dash),
                            marker=dict(size=5), hovertemplate=f"{name}: %{{y:.1%}}<extra></extra>")
        best = s[s.budget_per_day == DEFAULT_BUDGET]
        fig.add_scatter(x=best.budget_per_day, y=f1[best.index], mode="markers", showlegend=False, hoverinfo="skip",
                        marker=dict(size=13, color="#0b0b0b", line=dict(color="white", width=2)))
        fig.add_vline(x=DEFAULT_BUDGET, line=dict(color=INK_2, dash="dash", width=1))
        fig.update_xaxes(type="log", tickvals=[5, 10, 30, 100, 300, 1000, 3000], title="Alerts / day (log)")
        fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
        show(style(fig, 300, hover="x unified"), "thr_select")
    with b, st.container(border=True):
        card_head("Precision by budget", "Test · dashed = selected")
        show(budget_chart("precision", budget, 300), "thr_precision")
    a, b = st.columns([2, 1])
    with a, st.container(border=True):
        card_head("Rule tuning", "Train · each dot a candidate setting · ringed = chosen (best precision with enough hits)")
        if tune is None:
            pending()
        else:
            names = list(dict.fromkeys(tune.rule))
            fig = make_subplots(rows=2, cols=3, subplot_titles=names, horizontal_spacing=0.06, vertical_spacing=0.18)
            for i, rn in enumerate(names):
                d = tune[(tune.rule == rn) & (tune.train_hits_per_day > 0)].sort_values("train_hits_per_day")
                rr, cc = i // 3 + 1, i % 3 + 1
                fig.add_scatter(x=d.train_hits_per_day, y=d.train_precision, mode="lines+markers+text", row=rr, col=cc,
                                text=[f"{k:g}" for k in d.k], textposition="top center", textfont=dict(size=10, color=INK_2),
                                line=dict(color=RULES, width=1.5), showlegend=False,
                                marker=dict(size=7, color=[RULES if e else "white" for e in d.eligible], line=dict(color=RULES, width=1.5)),
                                customdata=np.stack([d.setting, d.valid_precision.fillna(0)], axis=-1),
                                hovertemplate="%{customdata[0]}<br>%{x:,.0f} hits/day, precision %{y:.2%}"
                                              "<br>validation precision %{customdata[1]:.2%}<extra></extra>")
                ch = d[d.chosen.fillna(False).astype(bool)]
                fig.add_scatter(x=ch.train_hits_per_day, y=ch.train_precision, mode="markers", row=rr, col=cc, showlegend=False,
                                hoverinfo="skip", marker=dict(size=14, color="rgba(0,0,0,0)", line=dict(color="#0b0b0b", width=2)))
                fig.update_xaxes(type="log", row=rr, col=cc)
                fig.update_yaxes(tickformat=".1%", row=rr, col=cc)
            fig.update_annotations(font_size=12)
            show(style(fig, 420, legend=False), "thr_rules")
    with b, st.container(border=True):
        card_head("Rule performance", "Test precision · all rules on")
        r = rules.iloc[::-1]
        word = {"Keep": ("ok", "Keep"), "Tune": ("warn", "Tune"), "Retire candidate": ("breach", "Retire")}
        fig = go.Figure()
        fig.add_bar(y=r.rule, x=r.test_precision.fillna(0), orientation="h", marker_color=RULES, showlegend=False,
                    text=[pct(v) if pd.notna(v) else "no hits" for v in r.test_precision], textposition="outside", cliponaxis=False,
                    customdata=np.stack([r.scenario, r.test_hits_per_day.round(0), r.test_caught, r.train_precision, r.caught_only_by_this_rule], axis=-1),
                    hovertemplate="%{y}: %{customdata[0]}<br>%{customdata[1]:,} hits/day, %{customdata[2]:,} caught"
                                  "<br>train precision %{customdata[3]:.1%} · only this rule: %{customdata[4]:,}<extra></extra>")
        xmax = float(r.test_precision.max()) * 1.9
        fig.add_scatter(y=r.rule, x=[xmax] * len(r), mode="text", showlegend=False, hoverinfo="skip",
                        text=[f"{ICON[word[s][0]]} {word[s][1]}" for s in r.status], textposition="middle left",
                        textfont=dict(color=[STATUS[word[s][0]] for s in r.status]))
        fig.update_xaxes(range=[0, xmax], showticklabels=False)
        show(style(fig, 420, legend=False), "thr_rule_perf")

# ---------- Validation ----------
with tabs[4]:
    with st.container(border=True):
        if vtests is None:
            card_head("Test register")
            pending()
        else:
            card_head("Test register", f"{N_PASS} of {len(vtests)} passed · criteria illustrative")
            items = [dict(check=t.test, value=t.result, ref="", status="ok" if t.status == "pass" else "breach",
                          note=t.criterion) for t in vtests.itertuples()]
            st.markdown(f"<div class='fc-grid fc-checks'>{check_cards(items, with_ref=False)}</div>", unsafe_allow_html=True)
    a, b = st.columns([1.3, 1])
    with a, st.container(border=True):
        card_head("PR-AUC by variant", "Test · bar = test, ◆ = validation")
        if variants is None:
            pending()
        else:
            d = variants.sort_values("test")
            gc = {"Model": MODEL, "Ablation": MODEL_PALE, "Benchmark": VIOLET, "Incumbent": RULES, "Control": "#d9d8d2"}
            fig = go.Figure()
            for g, color in gc.items():
                t = d[d.group == g]
                if len(t):
                    fig.add_bar(y=t.variant, x=t.test, orientation="h", name=g, marker_color=color,
                                text=[f"{v:.3f}" for v in t.test], textposition="outside", cliponaxis=False,
                                hovertemplate="%{y}: test %{x:.3f}<extra></extra>")
            fig.add_scatter(y=d.variant, x=d.valid, mode="markers", name="Validation", showlegend=False,
                            marker=dict(symbol="diamond", size=8, color="#0b0b0b"), hovertemplate="%{y}: validation %{x:.3f}<extra></extra>")
            fig.update_yaxes(categoryorder="array", categoryarray=list(d.variant))
            fig.update_xaxes(range=[0, d.test.max() * 1.2], showticklabels=False)
            fig.update_layout(barmode="overlay")
            show(style(fig, 340), "val_variants")
    with b, st.container(border=True):
        card_head("Validation vs test", f"Out-of-time check · budget {DEFAULT_BUDGET}")
        m0 = at_budget("model", DEFAULT_BUDGET)
        rows_ = [("PR-AUC", kpis.valid_pr_auc, kpis.model_pr_auc), ("Detection rate", m0.valid_recall, m0.recall),
                 ("Precision", m0.valid_precision, m0.precision)]
        fig = go.Figure()
        for lab_, v_, t_ in rows_:
            fig.add_scatter(x=[v_, t_], y=[lab_, lab_], mode="lines", line=dict(color=GRID, width=6), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=[r_[1] for r_ in rows_], y=[r_[0] for r_ in rows_], mode="markers", name="Validation",
                        marker=dict(size=13, color=RULES), hovertemplate="%{y}: validation %{x:.1%}<extra></extra>")
        fig.add_scatter(x=[r_[2] for r_ in rows_], y=[r_[0] for r_ in rows_], mode="markers+text", name="Test",
                        marker=dict(size=13, color=MODEL), text=[pct(r_[2]) for r_ in rows_], textposition="top center",
                        hovertemplate="%{y}: test %{x:.1%}<extra></extra>")
        fig.update_xaxes(range=[0, 1], tickformat=".0%")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        show(style(fig, 340), "val_oot")
    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        card_head("Precision–recall curve", "Test · dot = selected budget")
        fig = go.Figure()
        for m, name, color in (("model", "Model", MODEL), ("rules", "Rules", RULES)):
            s = pr[(pr.method == m) & pr.precision.notna()].sort_values("recall")
            fig.add_scatter(x=s.recall, y=s.precision, name=name, mode="lines", line=dict(color=color, width=2.5),
                            hovertemplate=f"{name}<br>recall %{{x:.0%}}, precision %{{y:.1%}}<extra></extra>")
            row = at_budget(m, budget)
            fig.add_scatter(x=[row.recall], y=[row.precision], mode="markers", showlegend=False, hoverinfo="skip",
                            marker=dict(color=color, size=12, line=dict(color="white", width=2)))
        fig.update_xaxes(range=[0, 1], tickformat=".0%", title="Recall")
        fig.update_yaxes(range=[0, 1.02], tickformat=".0%", title="Precision")
        show(style(fig, 290), "val_pr")
    with c2, st.container(border=True):
        card_head("Daily performance", f"Budget {DEFAULT_BUDGET} · shaded = validation")
        x = [day(d) for d in daily.date]
        fig = go.Figure()
        for k, name, color, dash in (("model_recall", "Model recall", MODEL, "solid"), ("model_precision", "Model precision", MODEL, "dot"),
                                      ("rules_recall", "Rules recall", RULES, "solid")):
            fig.add_scatter(x=x, y=daily[k], name=name, mode="lines+markers", line=dict(color=color, width=2.5, dash=dash),
                            marker=dict(size=7, color=color), hovertemplate=f"{name}: %{{y:.1%}}<extra></extra>")
        if n_val:
            fig.add_vrect(x0=-0.5, x1=n_val - 0.5, fillcolor="rgba(0,0,0,0.05)", line_width=0)
        fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
        show(style(fig, 290, hover="x unified"), "val_daily")
    with c3, st.container(border=True):
        card_head("Calibration", "Test · dashed = perfect")
        s = calib.sort_values("mean_predicted")
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=INK_2, dash="dash", width=1), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=s.mean_predicted, y=s.observed_rate, mode="lines+markers", name="Model", line=dict(color=MODEL, width=2.5),
                        marker=dict(size=8), customdata=np.stack([s.bin, s.n, s.laundering], axis=-1),
                        hovertemplate="Score %{customdata[0]}<br>%{customdata[1]:,} txns, %{customdata[2]:,} laundering"
                                      "<br>predicted %{x:.1%}, observed %{y:.1%}<extra></extra>")
        fig.update_xaxes(range=[0, 1], tickformat=".0%", title="Predicted")
        fig.update_yaxes(range=[0, 1.02], tickformat=".0%", title="Observed")
        show(style(fig, 290, legend=False), "val_cal")
    a, b = st.columns(2)
    with a, st.container(border=True):
        card_head("Detection by typology", f"Test · budget {DEFAULT_BUDGET}")
        t = typ.sort_values("laundering_txns")
        fig = go.Figure()
        for k, ck, name, color in (("rules_recall", "rules_caught", "Rules", RULES), ("model_recall", "model_caught", "Model", MODEL)):
            fig.add_bar(y=t.typology, x=t[k], name=name, orientation="h", marker_color=color,
                        text=[pct(v) for v in t[k]] if name == "Model" else None, textposition="outside", cliponaxis=False,
                        customdata=np.stack([t[ck], t.laundering_txns], axis=-1),
                        hovertemplate=f"%{{y}}<br>{name}: %{{customdata[0]:,}} of %{{customdata[1]:,}} caught (%{{x:.1%}})<extra></extra>")
        fig.update_xaxes(range=[0, 1.15], tickformat=".0%", tickvals=[0, 0.5, 1])
        fig.update_layout(barmode="group", legend_traceorder="reversed")
        show(style(fig, 360), "val_typ")
    with b, st.container(border=True):
        card_head("Detection by payment type", f"Model · budget {DEFAULT_BUDGET}")
        f = seg[seg.dimension == "Payment format"].sort_values(["laundering", "transactions"])
        missed = f.laundering - f.caught
        fig = go.Figure()
        fig.add_bar(y=f.segment, x=f.caught, name="Caught", orientation="h", marker_color=MODEL,
                    hovertemplate="%{y}: %{x:,} caught<extra></extra>")
        fig.add_bar(y=f.segment, x=missed, name="Missed", orientation="h", marker_color=MODEL_PALE,
                    text=[f"{c:,} of {l:,}" if l > 0 else "none" for c, l in zip(f.caught, f.laundering)],
                    textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:,} missed<extra></extra>")
        fig.update_xaxes(range=[0, f.laundering.max() * 1.35], title="Laundering txns")
        fig.update_layout(barmode="stack")
        show(style(fig, 360), "val_fmt")

# ---------- Explainability ----------
with tabs[5]:
    a, b = st.columns(2)
    with a, st.container(border=True):
        card_head("Feature importance", "Mean |SHAP| · 20K test txns")
        show(shap_bars(12, 470), "exp_shap")
    with b, st.container(border=True):
        card_head("SHAP summary", "Dot = txn · darker = higher value")
        feats = list(dict.fromkeys(sp.feature))
        labels = {f_: sp.loc[sp.feature == f_, "label"].iloc[0] for f_ in feats}
        rng = np.random.default_rng(0)
        lim = float(np.nanquantile(sp.shap.abs(), 0.995))
        fig = go.Figure()
        for i, f_ in enumerate(feats):
            t = sp[sp.feature == f_]
            y = (len(feats) - 1 - i) + rng.uniform(-0.3, 0.3, len(t))
            has = t.value_pct.notna().to_numpy()
            fig.add_scatter(x=t.shap.to_numpy()[has].clip(-lim, lim), y=y[has], mode="markers", showlegend=False,
                            marker=dict(size=5, color=t.value_pct.to_numpy()[has], cmin=0, cmax=1,
                                        colorscale=[[0, "#cde2fb"], [1, "#0d366b"]], showscale=(i == 0),
                                        colorbar=dict(title="Value", tickvals=[0, 1], ticktext=["low", "high"], thickness=10, len=0.5)),
                            hovertemplate=f"{labels[f_]}<br>SHAP %{{x:+.2f}}<extra></extra>")
            if (~has).any():
                fig.add_scatter(x=t.shap.to_numpy()[~has].clip(-lim, lim), y=y[~has], mode="markers", showlegend=False,
                                marker=dict(size=5, color="#c3c2b7"), hovertemplate=f"{labels[f_]}<br>SHAP %{{x:+.2f}} (no value)<extra></extra>")
        fig.add_vline(x=0, line=dict(color=INK_2, dash="dash", width=1))
        fig.update_yaxes(tickvals=list(range(len(feats))), ticktext=[labels[f_] for f_ in feats][::-1], showgrid=False)
        fig.update_xaxes(title="SHAP value (log-odds)")
        show(style(fig, 470, legend=False), "exp_swarm")

# ---------- Alert review ----------
with tabs[6]:
    q = queue.set_index("alert_id")
    ids = list(q.index)
    has_grounds = "grounds" in queue.columns
    with st.container(border=True):
        card_head("Alert queue", f"Sample of {len(q)} test alerts · select a row")
        view = pd.DataFrame({
            "Alert": ids,
            "Time": q.time.to_numpy(),
            "Amount": [f"${v:,.0f}" for v in q.amount_usd],
            "Score": q.score.to_numpy(),
            "Flags": [len(g) for g in q.grounds] if has_grounds else [0] * len(q),
            "Top reason": q.reason_1.to_numpy(),
            "Outcome": q.outcome.to_numpy(),
        })
        event = st.dataframe(
            view, hide_index=True, height=240, on_select="rerun", selection_mode="single-row", key="queue",
            column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f")},
        )
        try:
            sel = event.selection.rows
        except AttributeError:
            sel = []
        if sel and st.session_state.get("_qsel") != sel[0]:
            st.session_state["_qsel"] = sel[0]
            st.session_state["alert"] = ids[sel[0]]
    a, b = st.columns([1, 1.2])
    with a, st.container(border=True):
        card_head("Grounds for suspicion", "Red flags that fired, in plain words")
        alert = st.selectbox("Alert", ids, key="alert", label_visibility="collapsed",
                             format_func=lambda a_: f"{a_} · ${q.loc[a_, 'amount_usd']:,.0f} · score {q.loc[a_, 'score']:.2f}")
        qa = q.loc[alert]
        chips = [qa["time"], qa["format"], f"${qa['amount_usd']:,.0f}", f"score {qa['score']:.3f}"]
        if has_grounds and pd.notna(qa.get("top_pct")):
            chips.append(f"top {pct(qa['top_pct'])} of the day")
        st.markdown("<div class='fc-chips'>" + "".join(f"<span>{escape(str(x)).replace('$', '&#36;')}</span>" for x in chips if x)
                    + "</div>", unsafe_allow_html=True)
        if has_grounds and len(qa["grounds"]):
            items = "".join(f"<li>{escape(g).replace('$', '&#36;')}<span class='i'>{escape(i_)}</span></li>"
                            for g, i_ in zip(qa["grounds"], qa["indicators"]))
            st.markdown(f"<ul class='fc-grounds'>{items}</ul>", unsafe_allow_html=True)
            cw = [typology_name(x) for x in qa["consistent_with"]]
            if cw:
                st.markdown(f"**Consistent with** {', '.join(cw)}")
        else:
            items = "".join(f"<li>{escape(str(qa[k])).replace('$', '&#36;')}</li>" for k in ("reason_1", "reason_2", "reason_3") if qa[k])
            st.markdown(f"<ul class='fc-grounds'>{items}</ul>", unsafe_allow_html=True)
        truth = qa["outcome"] + (f" · {qa['typology']}" if qa["typology"] and qa["typology"] != "—" else "")
        st.caption(f"Ground truth (synthetic): {truth}")
    with b, st.container(border=True):
        card_head("Score breakdown", "SHAP contribution to the score (log-odds)")
        s = sl[sl.alert_id == alert].sort_values("rank")
        base, fin = float(s.base_value.iloc[0]), float(s.score_logit.iloc[0])
        names = [f"{lab}: {value_text(f_, v)}" if value_text(f_, v) else lab for f_, lab, v in zip(s.feature, s.label, s.value)]
        fig = go.Figure(go.Waterfall(
            orientation="h", base=base, y=names + ["Score"], x=list(s.shap) + [0],
            measure=["relative"] * len(s) + ["total"],
            increasing=dict(marker=dict(color=MODEL)), decreasing=dict(marker=dict(color="#c3c2b7")),
            totals=dict(marker=dict(color="#3a3936")),
            text=[f"{v:+.1f}" for v in s.shap] + [f"{fin:.1f}"], textposition="outside", cliponaxis=False,
            connector=dict(line=dict(color=GRID)),
            hovertemplate="%{y}<br>%{x:+.2f} log-odds<extra></extra>",
        ))
        fig.add_vline(x=base, line=dict(color=INK_2, dash="dash", width=1),
                      annotation_text=f"base {base:.1f}", annotation_position="top", annotation_font_color=INK_2)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(title=None, gridcolor=GRID)
        show(style(fig, 400, legend=False), "rev_wf")

# ---------- Monitoring ----------
with tabs[7]:
    with st.container(border=True):
        card_head("Health checks", "Test vs limits · limits illustrative")
        st.markdown(f"<div class='fc-grid fc-checks'>{check_cards(CHECKS)}</div>", unsafe_allow_html=True)
    a, b, c3 = st.columns(3)
    x = [day(d) for d in daily.date]
    with a, st.container(border=True):
        card_head("Alert volume", f"Budget {DEFAULT_BUDGET} · shaded = validation")
        fig = go.Figure()
        for k, name, color in (("model_alerts", "Model", MODEL), ("rules_alerts", "Rules", RULES)):
            fig.add_bar(x=x, y=daily[k], name=name, marker_color=color, text=[f"{v:,}" for v in daily[k]], textposition="outside",
                        cliponaxis=False, hovertemplate=f"{name}: %{{y:,}} alerts<extra></extra>")
        fig.add_hline(y=DEFAULT_BUDGET, line=dict(color=INK_2, dash="dash", width=1), annotation_text=f"budget {DEFAULT_BUDGET}",
                      annotation_position="top left", annotation_font_color=INK_2)
        if n_val:
            fig.add_vrect(x0=-0.5, x1=n_val - 0.5, fillcolor="rgba(0,0,0,0.05)", line_width=0)
        fig.update_layout(barmode="group")
        fig.update_yaxes(range=[0, max(daily.model_alerts.max(), daily.rules_alerts.max()) * 1.2])
        show(style(fig, 300, hover="x unified"), "mon_alerts")
    with b, st.container(border=True):
        card_head("Score stability", "PSI vs validation")
        band_status = {"green": "ok", "amber": "warn", "red": "breach"}
        fig = go.Figure()
        fig.add_bar(x=x, y=daily.score_psi, marker_color=[STATUS[band_status.get(b_, "ok")] for b_ in daily.score_psi_band],
                    text=[f"{v:.2f}" for v in daily.score_psi], textposition="outside", cliponaxis=False, showlegend=False,
                    customdata=daily.transactions, hovertemplate="%{x}<br>PSI %{y:.3f}<br>%{customdata:,} txns<extra></extra>")
        for v, label in ((LIMITS["psi"][0], "warn"), (LIMITS["psi"][1], "breach")):
            fig.add_hline(y=v, line=dict(color=INK_2, dash="dash", width=1), annotation_text=f"{label} {v}",
                          annotation_position="top right", annotation_font_color=INK_2)
        fig.update_yaxes(range=[0, max(LIMITS["psi"][1] * 1.3, daily.score_psi.max() * 1.2)])
        show(style(fig, 300, legend=False), "mon_psi")
    with c3, st.container(border=True):
        card_head("Feature stability", "PSI vs validation · top features")
        piv = fdrift.pivot_table(index="label", columns="date", values="psi", sort=False)
        bands = fdrift.pivot_table(index="label", columns="date", values="band", aggfunc="first", sort=False)
        zmap = {"green": 0, "amber": 1, "red": 2}
        imap = {"green": "", "amber": " !", "red": " ✕"}
        fig = go.Figure(go.Heatmap(
            z=bands.map(zmap.get).to_numpy(), x=[day(d) for d in piv.columns], y=list(piv.index),
            text=[[f"{v:.2f}{imap[bd]}" for v, bd in zip(rv, rb)] for rv, rb in zip(piv.to_numpy(), bands.to_numpy())],
            texttemplate="%{text}", zmin=0, zmax=2, showscale=False, xgap=3, ygap=3,
            colorscale=[[0, "#dcf1dc"], [0.33, "#dcf1dc"], [0.34, "#fdebbf"], [0.66, "#fdebbf"], [0.67, "#f5cccc"], [1, "#f5cccc"]],
            hovertemplate="%{y}<br>%{x}: PSI %{text}<extra></extra>",
        ))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(side="top")
        show(style(fig, 300, legend=False), "mon_fdrift")

# ---------- Run log ----------
with tabs[8]:
    if runs is None:
        pending()
    else:
        with st.container(border=True):
            card_head("Runs", "Every pipeline run, with the change, the reason and the decision")
            view = pd.DataFrame({
                "Version": runs.version, "Run": runs.run_id, "Change": runs.change, "Why": runs.reason,
                "Val PR-AUC": runs.valid_pr_auc.round(3), "Test PR-AUC": runs.test_pr_auc.round(3),
                "Detection": [pct(v) for v in runs.detection], "Max feature PSI": runs.max_feature_psi.round(2),
                "Tests": [f"{p_}/{t_}" for p_, t_ in zip(runs.tests_passed, runs.tests_total)], "Decision": runs.decision,
            })
            st.dataframe(view, hide_index=True, column_config={"Why": st.column_config.TextColumn(width="large")})
        a, b, c3 = st.columns(3)
        rx = list(runs.version)
        with a, st.container(border=True):
            card_head("PR-AUC by run", "Decisions use validation; test is evidence only")
            fig = go.Figure()
            fig.add_scatter(x=rx, y=runs.valid_pr_auc, name="Validation", mode="lines+markers", line=dict(color=RULES, width=2),
                            marker=dict(size=9), hovertemplate="%{x}: validation %{y:.3f}<extra></extra>")
            fig.add_scatter(x=rx, y=runs.test_pr_auc, name="Test", mode="lines+markers", line=dict(color=MODEL, width=2.5),
                            marker=dict(size=9), hovertemplate="%{x}: test %{y:.3f}<extra></extra>")
            lo, hi = min(runs.valid_pr_auc.min(), runs.test_pr_auc.min()), max(runs.valid_pr_auc.max(), runs.test_pr_auc.max())
            fig.update_yaxes(range=[lo - 0.05, hi + 0.05])
            show(style(fig, 260, hover="x unified"), "log_auc")
        with b, st.container(border=True):
            card_head("Feature drift by run", "Largest feature PSI on the test days")
            fig = go.Figure()
            fig.add_bar(x=rx, y=runs.max_feature_psi, showlegend=False,
                        marker_color=[STATUS[grade(v, LIMITS["psi"])] for v in runs.max_feature_psi],
                        text=[f"{v:.2f}" for v in runs.max_feature_psi], textposition="outside", cliponaxis=False,
                        customdata=runs.max_feature_psi_name, hovertemplate="%{x}: %{y:.2f}<br>%{customdata}<extra></extra>")
            for v, label in ((LIMITS["psi"][0], "warn"), (LIMITS["psi"][1], "breach")):
                fig.add_hline(y=v, line=dict(color=INK_2, dash="dash", width=1), annotation_text=f"{label} {v}",
                              annotation_position="top right", annotation_font_color=INK_2)
            fig.update_yaxes(range=[0, max(0.35, runs.max_feature_psi.max() * 1.25)])
            show(style(fig, 260, legend=False), "log_psi")
        with c3, st.container(border=True):
            card_head("Tests passed by run", "Validation test register")
            fig = go.Figure()
            fig.add_bar(x=rx, y=runs.tests_passed, marker_color=MODEL, showlegend=False, name="Passed",
                        text=[f"{p_}/{t_}" for p_, t_ in zip(runs.tests_passed, runs.tests_total)], textposition="outside",
                        cliponaxis=False, hovertemplate="%{x}: %{y} passed<extra></extra>")
            fig.update_yaxes(range=[0, runs.tests_total.max() * 1.2], showticklabels=False)
            show(style(fig, 260, legend=False), "log_tests")
        with st.container(border=True):
            card_head("Validation report", "Written by the pipeline on every run")
            rid = st.selectbox("Run", list(runs.run_id)[::-1], key="report_run", label_visibility="collapsed")
            path = REPORTS / f"{rid}.md"
            if path.exists():
                text = path.read_text()
                st.download_button("Download report (.md)", text, file_name=f"validation_report_{rid}.md", mime="text/markdown")
                with st.expander("Read the report"):
                    st.markdown(md_safe(text))
            else:
                st.caption("Report file not found.")
