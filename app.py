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
daily = load("daily").sort_values("date")
calib = load("calibration")
rules = load("rules")
sg = load("shap_global")
sp = load("shap_points")
sl = load("shap_local")
queue = load("alert_queue")
fdrift = load("feature_drift")
dq = load("data_quality")
card = load("model_card")
variants = load_opt("validation_variants")
vtests = load_opt("validation_tests")
runs = load_opt("run_log")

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


queue["typology"] = queue.typology.map(typology_name)
rules["rule"] = rules.rule.replace({"Dormant then active": "Dormant reactivation", "Large first payment": "Large new payee"})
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
        f"**Model** {CARD.get('Model type', 'LightGBM')} {CARD.get('Version', '').replace(' (demo)', '')}  \n"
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
tabs = st.tabs(["Overview", "Model", "Alerts", f"Control ({flags})" if flags else "Control", "Versions"])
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

# ---------- Model ----------
with tabs[1]:
    n_feat = int(ADOPTED.features) if ADOPTED is not None else len(sg)
    trees = f" · {int(ADOPTED.trees)} trees" if ADOPTED is not None and pd.notna(ADOPTED.get("trees")) else ""
    model_type = CARD.get("Model type", "LightGBM")
    share = sg.groupby("group").mean_abs_shap.sum() / sg.mean_abs_shap.sum()
    steps = [
        ("Ledger", "sender, receiver, amount, time"),
        ("Features", f"{n_feat}: transaction, velocity, graph"),
        ("Model", f"{model_type}{trees}"),
        ("Score", "probability per txn"),
        ("Threshold", f"{DEFAULT_BUDGET} alerts/day"),
        ("Explain", "SHAP per alert"),
        ("Monitor", f"{len(CHECKS)} checks"),
        ("Document", f"{len(runs)} versions logged" if runs is not None else "version log"),
    ]
    with st.container(border=True):
        card_head("How it works")
        html = "<div class='a'>→</div>".join(
            f"<div class='s'><div class='k'>{i + 1}</div><div class='n'>{escape(n)}</div><div class='t'>{escape(v)}</div></div>"
            for i, (n, v) in enumerate(steps))
        st.markdown(f"<div class='fc-flow'>{html}</div>", unsafe_allow_html=True)
    a, b, c3 = st.columns([1.1, 1.1, 0.8])
    with a, st.container(border=True):
        card_head("Feature importance", "Mean |SHAP| · 20K test txns")
        show(shap_bars(12, 470), "mod_shap")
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
        show(style(fig, 470, legend=False), "mod_swarm")

    with c3, st.container(border=True):
        card_head("What the graph adds", "Graph features: PageRank, new payee, counterparties, pass-through")
        st.metric("Share of model weight", pct(share.get("Graph", 0)), help="Graph features' share of total mean |SHAP|.")
        if variants is None:
            pending()
        else:
            v = variants.set_index("variant")
            full_key = "Model" if "Model" in v.index else "Model, seed 0"
            full, nog = float(v.loc[full_key, "test"]), float(v.loc["Without graph features", "test"])
            st.metric("PR-AUC without them", f"{nog:.2f}", f"{nog - full:+.2f} vs full model",
                      help="Retrained without the graph features: same data, same settings.")
            d = pd.DataFrame({"name": ["Full model", "No graph", "Rules"],
                              "v": [full, nog, float(v.loc["Rules engine", "test"])], "c": [MODEL, MODEL_PALE, RULES]})
            fig = go.Figure(go.Bar(x=d.name, y=d.v, marker_color=d.c, text=[f"{x:.2f}" for x in d.v], textposition="outside",
                                   cliponaxis=False, hovertemplate="%{x}: PR-AUC %{y:.3f}<extra></extra>"))
            fig.update_yaxes(showticklabels=False, range=[0, d.v.max() * 1.25])
            show(style(fig, 200, legend=False), "mod_graph")

# ---------- Alerts ----------
with tabs[2]:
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

# ---------- Control ----------
with tabs[3]:
    with st.container(border=True):
        card_head("Health checks", "Test vs limits · limits illustrative")
        st.markdown(f"<div class='fc-grid fc-checks'>{check_cards(CHECKS)}</div>", unsafe_allow_html=True)
    a, b = st.columns(2)
    x = [day(d) for d in daily.date]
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
    a, b = st.columns(2)
    with a, st.container(border=True):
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
    with b, st.container(border=True):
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


# ---------- Versions ----------
with tabs[4]:
    if runs is None:
        pending()
    else:
        with st.container(border=True):
            card_head("Version log", "One change per version · decisions on validation and drift, never on test")
            view = pd.DataFrame({
                "Version": runs.version, "Model": runs.get("model", pd.Series([""] * len(runs))), "Change": runs.change, "Why": runs.reason,
                "Val PR-AUC": runs.valid_pr_auc.round(3), "Test PR-AUC": runs.test_pr_auc.round(3),
                "Detection": [pct(v) for v in runs.detection], "Max feature PSI": runs.max_feature_psi.round(2),
                "Tests": [f"{p_}/{t_}" for p_, t_ in zip(runs.tests_passed, runs.tests_total)], "Decision": runs.decision,
            })
            st.dataframe(view, hide_index=True, column_config={"Why": st.column_config.TextColumn(width="large")})
        a, b, c3 = st.columns(3)
        rx = list(runs.version)
        with a, st.container(border=True):
            card_head("PR-AUC by version", "Validation decides · test is evidence")
            fig = go.Figure()
            fig.add_scatter(x=rx, y=runs.valid_pr_auc, name="Validation", mode="lines+markers", line=dict(color=RULES, width=2),
                            marker=dict(size=9), hovertemplate="%{x}: validation %{y:.3f}<extra></extra>")
            fig.add_scatter(x=rx, y=runs.test_pr_auc, name="Test", mode="lines+markers", line=dict(color=MODEL, width=2.5),
                            marker=dict(size=9), hovertemplate="%{x}: test %{y:.3f}<extra></extra>")
            lo, hi = min(runs.valid_pr_auc.min(), runs.test_pr_auc.min()), max(runs.valid_pr_auc.max(), runs.test_pr_auc.max())
            fig.update_yaxes(range=[lo - 0.05, hi + 0.05])
            show(style(fig, 250, hover="x unified"), "ver_auc")
        with b, st.container(border=True):
            card_head("Feature drift by version", "Largest feature PSI on the test days")
            fig = go.Figure()
            fig.add_bar(x=rx, y=runs.max_feature_psi, showlegend=False,
                        marker_color=[STATUS[grade(v, LIMITS["psi"])] for v in runs.max_feature_psi],
                        text=[f"{v:.2f}" for v in runs.max_feature_psi], textposition="outside", cliponaxis=False,
                        customdata=runs.max_feature_psi_name, hovertemplate="%{x}: %{y:.2f}<br>%{customdata}<extra></extra>")
            for v, label in ((LIMITS["psi"][0], "warn"), (LIMITS["psi"][1], "breach")):
                fig.add_hline(y=v, line=dict(color=INK_2, dash="dash", width=1), annotation_text=f"{label} {v}",
                              annotation_position="top right", annotation_font_color=INK_2)
            fig.update_yaxes(range=[0, max(0.35, runs.max_feature_psi.max() * 1.25)])
            show(style(fig, 250, legend=False), "ver_psi")
        with c3, st.container(border=True):
            card_head("Tests passed by version", "Validation test register")
            fig = go.Figure()
            fig.add_bar(x=rx, y=runs.tests_passed, marker_color=MODEL, showlegend=False,
                        text=[f"{p_}/{t_}" for p_, t_ in zip(runs.tests_passed, runs.tests_total)], textposition="outside",
                        cliponaxis=False, hovertemplate="%{x}: %{y} passed<extra></extra>")
            fig.update_yaxes(range=[0, runs.tests_total.max() * 1.2], showticklabels=False)
            show(style(fig, 250, legend=False), "ver_tests")
        with st.container(border=True):
            card_head("Version detail")
            by_id = runs.set_index("run_id")
            rid = st.selectbox("Run", list(runs.run_id)[::-1], key="report_run", label_visibility="collapsed",
                               format_func=lambda r_: f"{by_id.loc[r_, 'version']} · {by_id.loc[r_, 'decision']} · {r_}")
            rr = by_id.loc[rid]
            l, r = st.columns([1.5, 1])
            with l:
                colour = STATUS["ok"] if rr["decision"] == "Adopted" else STATUS["breach"]
                st.markdown(
                    f"<div class='fc-chk' style='border-color:{colour}; margin-bottom:8px'>"
                    f"<div class='n'>{escape(rr['version'])} · <span style='color:{colour}'>{escape(rr['decision'])}</span></div>"
                    f"<div class='note'><b>Change</b> {escape(rr['change'])}<br><b>Why</b> {escape(rr['reason'])}"
                    f"<br><b>Decision</b> {escape(rr['decision_note'])}</div></div>", unsafe_allow_html=True)
                pos = list(runs.run_id).index(rid)
                earlier = runs.iloc[:pos]
                earlier = earlier[earlier.decision == "Adopted"]
                pv = earlier.iloc[-1] if len(earlier) else None
                changes = []
                if pv is None:
                    changes.append(("Baseline", f"{rr.get('model', '')}, {len(rr.get('feature_list') or [])} features"))
                else:
                    if rr.get("model") != pv.get("model"):
                        changes.append(("Model", f"{pv.get('model')} → {rr.get('model')}"))
                    else:
                        p0, p1 = pv.get("params") or {}, rr.get("params") or {}
                        for k in sorted(set(p0) | set(p1)):
                            if p0.get(k) != p1.get(k):
                                changes.append(("Parameter", f"{k} {p0.get(k, '—')} → {p1.get(k, '—')}"))
                    f0, f1 = set(pv.get("feature_list") or []), set(rr.get("feature_list") or [])
                    if f1 - f0:
                        changes.append(("Added", ", ".join(FEATURE_NAMES.get(f, f) for f in sorted(f1 - f0))))
                    if f0 - f1:
                        changes.append(("Removed", ", ".join(FEATURE_NAMES.get(f, f) for f in sorted(f0 - f1))))
                if changes:
                    st.markdown("**What changed**" + (f" vs {pv['version']}" if pv is not None else ""))
                    st.markdown("<ul class='fc-grounds'>" + "".join(
                        f"<li><span class='i'>{escape(k)}</span>{escape(str(v))}</li>" for k, v in changes) + "</ul>",
                        unsafe_allow_html=True)
                tl = rr.get("tests")
                if isinstance(tl, list) and tl:
                    items = [dict(check=t["test"], value=t["result"], ref="", status="ok" if t["status"] == "pass" else "breach",
                                  note="") for t in tl]
                    st.markdown(f"<div class='fc-grid fc-checks'>{check_cards(items, with_ref=False)}</div>", unsafe_allow_html=True)
            with r:
                srch = rr.get("search")
                if isinstance(srch, list) and srch:
                    d = pd.DataFrame(srch)
                    d["setting"] = [f"lr {a:g} · {b} leaves · min {c}" for a, b, c in
                                    zip(d.learning_rate, d.max_leaf_nodes, d.min_samples_leaf)]
                    st.markdown("**Parameter search** (validation PR-AUC)")
                    fig = go.Figure(go.Bar(
                        y=d.setting, x=d.valid_pr_auc, orientation="h",
                        marker_color=[MODEL if c_ else MODEL_PALE for c_ in d.chosen],
                        text=[f"{v:.3f}" + (" chosen" if c_ else "") for v, c_ in zip(d.valid_pr_auc, d.chosen)],
                        textposition="outside", cliponaxis=False, customdata=d.trees,
                        hovertemplate="%{y}<br>%{x:.3f} with %{customdata} trees<extra></extra>"))
                    fig.update_yaxes(autorange="reversed", showgrid=False)
                    fig.update_xaxes(range=[0, d.valid_pr_auc.max() * 1.3], showticklabels=False)
                    show(style(fig, 230, legend=False), f"ver_search_{rid}")
                path = REPORTS / f"{rid}.md"
                if path.exists():
                    text = path.read_text()
                    st.download_button("Download validation report (.md)", text, file_name=f"validation_report_{rid}.md",
                                       mime="text/markdown")
                    with st.expander("Read the report"):
                        st.markdown(md_safe(text))
                else:
                    st.caption("Report file not found.")
