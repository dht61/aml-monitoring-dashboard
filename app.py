"""AML transaction monitoring dashboard.

Reads the JSON files that pipeline/pipeline.py writes (results/dashboard/*.json, copied
into data/) and the validation reports (reports/*.md). Run with:  streamlit run app.py
"""
from __future__ import annotations

import collections
import json
from contextlib import contextmanager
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
STATUS = {"ok": "#0ca30c", "warn": "#e09b00", "breach": "#d03b3b", "info": "#52514e"}
STATUS_TINT = {"ok": "rgba(12,163,12,0.07)", "warn": "rgba(250,178,25,0.12)", "breach": "rgba(208,59,59,0.09)",
               "info": "rgba(0,0,0,0.03)"}
ICON = {"ok": "✓", "warn": "!", "breach": "✕", "info": "i"}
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
    "coverage": (0.30, 0.10),     # lowest detection among payment formats with 20+ laundering (lower is worse)
    "drivers": (1, 3),            # features changed in the current model's top five since the previous version
}

st.set_page_config(page_title="Transaction Monitoring", page_icon="🔎", layout="wide")

st.markdown(
    """
<style>
.block-container { padding-top: 2.2rem; }
.fc-grid { display: grid; gap: 8px; }
.fc-cm { grid-template-columns: 78px 1fr 1fr; grid-template-rows: auto 1fr 1fr; height: 320px; font-variant-numeric: tabular-nums; }
.fc-cm .h { font-size: 0.8rem; font-weight: 600; color: #52514e; padding-left: 16px; }
.fc-cm .rh { font-size: 0.8rem; font-weight: 600; color: #52514e; align-self: center; text-align: right; padding-right: 4px; }
.fc-cm .c { border: 1px solid #e3e2dc; border-left: 4px solid #a3a29c; border-radius: 6px; padding: 8px 12px; background: #fff;
             display: flex; flex-direction: column; justify-content: center; }
div[class*="st-key-go_"] { margin-top: auto; }
.fc-table { width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 0.84rem; font-variant-numeric: tabular-nums; }
.fc-table th { text-align: left; font-weight: 600; color: #52514e; border: none; border-bottom: 1px solid #e3e2dc; padding: 6px 12px 6px 0; white-space: nowrap; background: none; }
.fc-table td { border: none; border-bottom: 1px solid #f0efea; padding: 7px 12px 7px 0; vertical-align: top; overflow-wrap: break-word; }
.fc-table td.n, .fc-table td.s { font-weight: 600; }
.fc-find { display: flex; flex-direction: column; gap: 6px; height: 360px; overflow-y: auto; }
.fc-find .f { border-left: 4px solid; border-radius: 6px; padding: 6px 10px; }
.fc-find .t { font-size: 0.85rem; font-weight: 600; }
.fc-find .m, .fc-find .r { font-size: 0.78rem; color: #52514e; }
.fc-cm .c.ok { border-left-color: #2a78d6; }
.fc-cm .n { font-size: 0.85rem; font-weight: 600; }
.fc-cm .v { font-size: 1.3rem; line-height: 1.25; }
.fc-cm .l, .fc-cm .r { font-size: 0.78rem; color: #52514e; white-space: nowrap; }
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
def _read(name: str, mtime: float) -> pd.DataFrame:
    with open(DATA / f"{name}.json") as f:
        return pd.DataFrame(json.load(f)["rows"])


def load(name: str) -> pd.DataFrame:
    # the file's modification time is part of the cache key, so new data shows up without a restart
    return _read(name, (DATA / f"{name}.json").stat().st_mtime).copy()


def load_opt(name: str) -> pd.DataFrame | None:
    return load(name) if (DATA / f"{name}.json").exists() else None


# The result tabs show the live record (each test day scored by the model live that morning) once the timeline has
# written it; the launch evaluation of v1.0 stays the evidence for the launch decisions (threshold, test register).
LIVE_REC = (DATA / "live_kpis.json").exists()


def pick(name: str) -> pd.DataFrame:
    return load(f"live_{name}") if LIVE_REC and (DATA / f"live_{name}.json").exists() else load(name)


kpis_launch = load("kpis").iloc[0]
op_launch = load("operating_points")
kpis = pick("kpis").iloc[0]
op = pick("operating_points")
daily = pick("daily").sort_values("date")
calib = pick("calibration")
rules = load("rules")
sg = pick("shap_global")
sp = pick("shap_points")
sl = pick("shap_local")
queue = pick("alert_queue")
fdrift = pick("feature_drift")
dq = load("data_quality")
card = load("model_card")
vtests = load_opt("validation_tests")
runs = load_opt("run_log")          # the launch run (v1.0) and its full validation
steps = load_opt("versions")        # the timeline: launch, then each day a data refresh and a model change
vdays = load_opt("version_days")    # each test day: the model live that morning vs v1.0 never changed
days_ = load_opt("days")            # each day of data: role in the split, transfers, laundering
typ = pick("typology_coverage") if (DATA / "typology_coverage.json").exists() else None  # detection by laundering pattern
seg = pick("segments") if (DATA / "segments.json").exists() else None                  # detection by payment format etc.
ind = load_opt("indicators")         # red flags: lift and share of laundering on the test days
combos = load_opt("indicator_combos") # laundering rate by number of red flags firing
fbins = load_opt("live_feature_bins") # each feature's reference deciles and the day's share in each
sbins = load_opt("live_score_bins")   # each day's score distribution against the reference
fiv = load_opt("feature_iv")          # information value of each feature on the training days
fwoe = load_opt("feature_woe")        # weight of evidence of each feature's bins on the training days
fcorr = load_opt("feature_corr")      # Spearman correlation between numeric features
CURRENT = str(kpis.get("current_version", "v1.0")) if LIVE_REC else "v1.0"
LIVE_SEQ = " → ".join(kpis["live_versions"]) if LIVE_REC else "v1.0"

FEATURE_NAMES = {
    "fmt": "Payment type", "s_pagerank": "Sender PageRank", "r_pagerank": "Receiver PageRank",
    "s_secs_since_prev_out": "Sender idle time", "s_secs_since_prev_in": "Time since sender's last inflow",
    "r_secs_since_prev_in": "Time since receiver's last inflow", "log_amount_usd": "Amount", "first_pair": "New payee",
    "s_out_sofar": "Sender payments to date", "s_in_sofar": "Sender inflows to date", "r_out_sofar": "Receiver outflows to date",
    "r_in_sofar": "Receiver inflows to date", "r_distinct_payers": "Receiver distinct payers",
    "s_distinct_payees": "Sender distinct payees", "s_pass_ratio": "Sender pass-through ratio", "r_pass_ratio": "Receiver pass-through ratio",
    "s_out_24h": "Sender payments, 24h", "s_out_1h": "Sender payments, 1h", "s_in_24h": "Sender inflows 24h",
    "s_sum_out_24h_log": "Sender value out 24h", "r_sum_in_24h_log": "Receiver value in 24h",
    "r_in_24h": "Receiver inflows 24h", "r_in_1h": "Receiver inflows 1h", "r_out_24h": "Receiver outflows 24h",
    "s_new_payees_24h": "Sender new payees 24h", "r_new_payers_24h": "Receiver new payers 24h",
    "s_out_72h": "Sender payments, 72h", "s_in_72h": "Sender inflows 72h", "r_in_72h": "Receiver inflows 72h",
    "r_out_72h": "Receiver outflows 72h", "s_new_payees_72h": "Sender new payees 72h", "r_new_payers_72h": "Receiver new payers 72h",
    "s_amt_vs_usual": "Amount vs sender's usual", "cur_paid": "Payment currency", "cur_recv": "Receiving currency",
    "cross_currency": "Cross-currency", "same_bank": "Same bank", "self_transfer": "Self-transfer",
    "dow": "Day of week", "hour": "Hour of day",
}
for _df in (sg, sp, sl, fdrift):
    _df["label"] = _df.feature.map(FEATURE_NAMES).fillna(_df.label)
if "role" not in fdrift.columns:
    fdrift["role"] = "live"
if "version" not in fdrift.columns:
    fdrift["version"] = ""
# the monitoring checks use the live record only; the current model's drift on the last day is shown alongside it
fdrift_live = fdrift[fdrift.role == "live"]


def typology_name(t: str) -> str:
    if t in ("Not in a named pattern", "UNATTRIBUTED"):
        return "Other"
    return t.capitalize() if isinstance(t, str) and t.isupper() else t


queue["typology"] = queue.typology.map(typology_name)
if vtests is not None:
    vtests["result"] = (vtests.result.str.replace("lowest Not in a named pattern", "laundering outside named patterns:", regex=False)
                        .str.replace("worst gap", "largest gap", regex=False))
RULE_RENAME = {"Dormant then active": "Dormant reactivation", "Large first payment": "Large new payee"}
rules["rule"] = rules.rule.replace(RULE_RENAME)
DQ_NAMES = {"Exact duplicate rows": "duplicate rows", "Days after 2022-09-10 removed": "trailing days removed"}

BUDGETS = sorted(int(b) for b in op.budget_per_day.unique())
DEFAULT_BUDGET = int(kpis.default_budget_per_day)
N_TEST = int(kpis.test_transactions)
N_LAUND = int(kpis.test_laundering)
N_NORMAL = N_TEST - N_LAUND
CARD = card.set_index("field").value
ADOPTED = runs[runs.decision == "Adopted"].iloc[-1] if runs is not None and (runs.decision == "Adopted").any() else None
N_PASS = int((vtests.status == "pass").sum()) if vtests is not None else None
LIVE = steps[steps.decision == "Adopted"].iloc[-1] if steps is not None else None
LIVE_VERSION = str(LIVE.version) if LIVE is not None else (str(ADOPTED.version) if ADOPTED is not None else "")
if steps is not None:
    # every candidate (a scheduled retrain or a model change) is either promoted to live or not; if not, the live model stays
    steps["outcome"] = np.select([steps.kind == "Launch", steps.decision == "Adopted"], ["Launched", "Promoted"], "Not promoted")
KIND = {"Launch": ("star", "Launch"), "Data refresh": ("circle", "Retrain"), "Model change": ("diamond", "Model change")}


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
    """Monitoring checks on the test days: value, detail, limits and status (ok / warn / breach)."""
    out = []
    drop = f"Warning at a {LIMITS['drop'][0]:.0%} fall, breach at {LIMITS['drop'][1]:.0%}"
    psi_lim = f"Warning at {LIMITS['psi'][0]:.2f}, breach at {LIMITS['psi'][1]:.2f}"
    by_day = lambda vals: " · ".join(f"{day(d_, False)} {v_}" for d_, v_ in vals)
    out.append(dict(check="PR-AUC", value=f"{kpis.model_pr_auc:.3f}", detail=f"Validation {kpis.valid_pr_auc:.3f}", limits=drop,
                    breakdown=by_day((r_.date, f"{r_.live_pr_auc:.3f}") for r_ in vdays.sort_values("date").itertuples())
                    if vdays is not None else "",
                    status=grade(1 - kpis.model_pr_auc / kpis.valid_pr_auc, LIMITS["drop"]),
                    facts=dict(value=f"{kpis.model_pr_auc:.3f}", ref=f"{kpis.valid_pr_auc:.3f}")))
    m = at_budget("model", DEFAULT_BUDGET)
    ml = op_launch[(op_launch.method == "model") & (op_launch.budget_per_day == DEFAULT_BUDGET)].iloc[0]
    test = daily[daily.period.str.startswith("Test")]
    out.append(dict(check="Detection rate", value=pct(m.recall), detail=f"Validation {pct(ml.valid_recall)}", limits=drop,
                    breakdown=by_day((r_.date, pct(r_.model_recall)) for r_ in test.itertuples()),
                    status=grade(1 - m.recall / ml.valid_recall, LIMITS["drop"]),
                    facts=dict(value=pct(m.recall), ref=pct(ml.valid_recall))))
    busy = test.loc[test.model_alerts.idxmax()]
    out.append(dict(check="Peak alert volume", value=num(busy.model_alerts), detail=f"{day(busy.date)} · budget {DEFAULT_BUDGET}",
                    breakdown=by_day((r_.date, num(r_.model_alerts)) for r_ in test.itertuples()),
                    limits=f"Warning at +{LIMITS['volume'][0]:.0%}, breach at +{LIMITS['volume'][1]:.0%} over budget",
                    status=grade(busy.model_alerts / DEFAULT_BUDGET - 1, LIMITS["volume"]),
                    facts=dict(value=num(busy.model_alerts), day=day(busy.date), budget=DEFAULT_BUDGET)))
    sp_ = test.loc[test.score_psi.idxmax()]
    out.append(dict(check="Score PSI", value=f"{sp_.score_psi:.2f}", detail=day(sp_.date), limits=psi_lim,
                    breakdown=by_day((r_.date, f"{r_.score_psi:.2f}") for r_ in test.itertuples()),
                    status=grade(sp_.score_psi, LIMITS["psi"]), facts=dict(value=f"{sp_.score_psi:.2f}", day=day(sp_.date))))
    fd = fdrift_live.loc[fdrift_live.psi.idxmax()]
    out.append(dict(check="Feature PSI", value=f"{fd.psi:.2f}", detail=f"{fd.label} · {day(fd.date)}", limits=psi_lim,
                    breakdown=by_day((d_, f"{g_.psi.max():.2f}") for d_, g_ in fdrift_live.groupby("date")),
                    status=grade(fd.psi, LIMITS["psi"]), facts=dict(value=f"{fd.psi:.2f}", feature=fd.label, day=day(fd.date))))
    bands = calib[calib.n >= 100].assign(gap=lambda d: (d.mean_predicted - d.observed_rate).abs())
    cb = bands.loc[bands.gap.idxmax()]
    out.append(dict(check="Calibration gap", value=f"{cb.gap * 100:.1f} pts",
                    breakdown=" · ".join(f"{r_.bin}: {r_.gap * 100:.0f} pts" for r_ in bands.sort_values("gap", ascending=False)
                                         .head(3).itertuples()),
                    detail=f"Score band {cb.bin}: {cb.mean_predicted:.0%} predicted, {cb.observed_rate:.0%} observed",
                    limits=f"Warning at {LIMITS['calibration'][0] * 100:.0f} pts, breach at {LIMITS['calibration'][1] * 100:.0f} pts",
                    status=grade(cb.gap, LIMITS["calibration"]),
                    facts=dict(value=f"{cb.gap * 100:.1f} pts", band=cb.bin, predicted=f"{cb.mean_predicted:.0%}",
                               observed=f"{cb.observed_rate:.0%}")))
    warns = dq[dq.status == "warn"]
    names = [DQ_NAMES.get(str(c).split(" (")[0], str(c).split(" (")[0]) for c in warns.check]
    out.append(dict(check="Data quality", value=f"{len(warns)} warnings", detail="; ".join(names).capitalize(),
                    breakdown=f"{len(dq)} checks: {int((dq.status == 'pass').sum())} pass, {len(warns)} warning, "
                              f"{int((dq.status == 'info').sum())} information",
                    limits=f"Warning at {LIMITS['data_checks'][0]}, breach at {LIMITS['data_checks'][1]}",
                    status=grade(len(warns), LIMITS["data_checks"]), facts=dict(names="; ".join(names))))
    if seg is not None:
        pf = seg[(seg.dimension == "Payment format") & (seg.laundering >= 20)]
        if len(pf):
            w = pf.loc[pf.recall.idxmin()]
            warn_, breach_ = LIMITS["coverage"]
            below = ", ".join(pf[pf.recall < warn_].segment)
            out.append(dict(check="Payment-format coverage", value=pct(w.recall),
                            breakdown=" · ".join(f"{r_.segment} {pct(r_.recall)}" for r_ in pf.sort_values("recall").itertuples()),
                            detail=f"Lowest: {w.segment}" + (f"; below {warn_:.0%}: {below}" if below else ""),
                            limits=f"Warning below {warn_:.0%}, breach below {breach_:.0%} (formats with 20+ laundering transfers)",
                            status="breach" if w.recall < breach_ else "warn" if w.recall < warn_ else "ok",
                            facts=dict(formats=below or w.segment, lowest=pct(w.recall))))
    if steps is not None and "importance" in steps.columns:
        prom = steps[(steps.kind != "Launch") & (steps.decision == "Adopted")]
        if len(prom) >= 2 and isinstance(prom.iloc[-1].importance, list) and isinstance(prom.iloc[-2].importance, list):
            cur5 = [f for f, _ in prom.iloc[-1].importance[:5]]
            prev5 = [f for f, _ in prom.iloc[-2].importance[:5]]
            gone, new = [f for f in prev5 if f not in cur5], [f for f in cur5 if f not in prev5]
            first = steps[steps.kind != "Launch"].iloc[0]
            lineage = ([(str(first.compared_with), first.live_importance)] if isinstance(first.live_importance, list) else []) + \
                [(r_.version, r_.importance) for r_ in prom.itertuples()]
            per = [(lineage[k][0], len({f for f, _ in lineage[k][1][:5]} - {f for f, _ in lineage[k - 1][1][:5]}))
                   for k in range(1, len(lineage))]
            out.append(dict(check="Top-driver stability", value=f"{len(new)} of 5 changed",
                            breakdown=" · ".join(f"{v_}: {n_}" for v_, n_ in per),
                            detail=f"{prom.iloc[-2].version} to {prom.iloc[-1].version}" + (
                                f": out {', '.join(FEATURE_NAMES.get(f, f) for f in gone)}; in {', '.join(FEATURE_NAMES.get(f, f) for f in new)}"
                                if new else ""),
                            limits=f"Warning at {LIMITS['drivers'][0]} change, breach at {LIMITS['drivers'][1]}",
                            status=grade(len(new), LIMITS["drivers"]),
                            facts=dict(out=", ".join(FEATURE_NAMES.get(f, f) for f in gone),
                                       new=", ".join(FEATURE_NAMES.get(f, f) for f in new),
                                       prev=prom.iloc[-2].version, cur=prom.iloc[-1].version)))
    dead = rules[~(rules.test_caught > 0)]
    out.append(dict(check="Unproductive baseline rules", value=f"{len(dead)} of {len(rules)}", detail=", ".join(dead.rule),
                    breakdown=" · ".join(f"{r_.rule} {num(r_.test_caught)}" for r_ in rules.sort_values("test_caught").itertuples()),
                    limits=f"Warning at {LIMITS['dead_rules'][0]}, breach at {LIMITS['dead_rules'][1]}",
                    status=grade(len(dead), LIMITS["dead_rules"]), facts=dict(rules=", ".join(dead.rule))))
    return out


CHECKS = scorecard()
CHECK_BY_NAME = {c["check"]: c for c in CHECKS}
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


STATUS_WORD = {"ok": "Within limits", "warn": "Warning", "breach": "Breach"}


def pending() -> None:
    st.info("Appears after the next pipeline run.", icon="⏳")


def budget_chart(metric: str, budget: int, height: int) -> go.Figure:
    fig = go.Figure()
    for m, name, color in (("model", "Model", MODEL), ("rules", "Baseline rules", RULES)):
        s = op[op.method == m].sort_values("budget_per_day")
        fig.add_scatter(
            x=s.budget_per_day, y=s[metric], name=name, mode="lines+markers",
            line=dict(color=color, width=2.5), marker=dict(color=color, size=6),
            customdata=np.stack([s.caught, s.false_alarms], axis=-1),
            hovertemplate=f"{name}: %{{y:.1%}} · %{{customdata[0]:,}} detected, %{{customdata[1]:,}} false positives<extra></extra>",
        )
        cur = s[s.budget_per_day == budget]
        fig.add_scatter(x=cur.budget_per_day, y=cur[metric], mode="markers", showlegend=False, hoverinfo="skip",
                        marker=dict(color=color, size=12, line=dict(color="white", width=2)))
    fig.add_vline(x=budget, line=dict(color=INK_2, dash="dash", width=1))
    fig.update_xaxes(type="log", tickvals=[5, 10, 30, 100, 300, 1000, 3000], title="Alerts per day (log scale)")
    fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
    return style(fig, height, hover="x unified")


GROUP_COLORS = {"Graph": "#eb6834", "Velocity": "#1baf7a", "Transaction": "#6250d6"}


def shap_bars(n: int, height: int) -> go.Figure:
    s_ = sg.sort_values("rank").head(n)
    share = sg.groupby("group").mean_abs_shap.sum() / sg.mean_abs_shap.sum()
    fig = go.Figure()
    for g, c in GROUP_COLORS.items():
        t = s_[s_.group == g]
        fig.add_bar(x=t.mean_abs_shap, y=t.label, orientation="h", name=f"{g} {share.get(g, 0):.0%}", marker_color=c,
                    text=[f"{v:.2f}" for v in t.mean_abs_shap], textposition="outside", cliponaxis=False,
                    hovertemplate=f"%{{y}}<br>{g} feature<br>mean absolute SHAP %{{x:.3f}} (log-odds)<extra></extra>")
    fig.update_yaxes(categoryorder="array", categoryarray=list(s_.label)[::-1], showgrid=False)
    fig.update_xaxes(showticklabels=False, range=[0, s_.mean_abs_shap.max() * 1.18])
    fig.update_layout(barmode="overlay")
    return style(fig, height)


# ---------- sidebar ----------
if "budget" not in st.session_state:
    st.session_state.budget = DEFAULT_BUDGET

with st.sidebar:
    budget = st.select_slider("Alert budget / day", options=BUDGETS, key="budget",
                              help="All figures on every tab update with this setting.")
    st.button("Reset", disabled=budget == DEFAULT_BUDGET,
              on_click=lambda: st.session_state.update(budget=DEFAULT_BUDGET))
    _m, _r = at_budget("model", budget), at_budget("rules", budget)
    st.caption("Alerts investigators can review per day.\n"
               + ("- Each live model's score cut-off is set on the days it was last assessed on (validation for v1.0, then "
                  "each retrain's assessment day) so that it yields this many alerts a day there.\n"
                  "- The cut-off is applied unchanged to the next day. At this budget the live models raise "
                  if LIVE_REC else
                  "- A score cut-off is set on the validation days so that it yields this many alerts a day.\n"
                  "- The same cut-off is applied unchanged to the test days. At this budget the model raises ") +
               f"{num(_m.test_alerts_per_day)} alerts a day and the rules {num(_r.test_alerts_per_day)}.\n"
               f"- Default {DEFAULT_BUDGET}: the best balance of precision and recall on validation.")
    st.divider()
    st.markdown("**About**")
    st.caption("A transaction-monitoring model for anti-money laundering, built on synthetic bank transfers. Gradient "
               "boosting was selected for its simplicity of use.")
    st.markdown("**Specification**")
    spec = [f"**Data** IBM AML HI-Small (synthetic), {period(f'{days_.date.min()} to {days_.date.max()}')}, "
            f"{short(days_.transactions.sum())} transfers"] if days_ is not None else ["**Data** IBM AML HI-Small (synthetic)"]
    if days_ is not None:
        for role, g in days_.groupby("role", sort=False):
            span = period(f"{g.date.min()} to {g.date.max()}") if len(g) > 1 else day(g.date.iloc[0], False)
            spec.append(f"**{role}** {span} · features only" if role == "Burn-in" else
                        f"**{role}** {span} · {short(g.transactions.sum())} transfers · {int(g.laundering.sum()):,} laundering")
    if ADOPTED is not None:
        spec.append(f"**Model** {CARD.get('Model type', '')} (scikit-learn) · {int(ADOPTED.features)} features · "
                    f"{int(ADOPTED.trees)} trees")
    spec += [f"**Versions** v1.0 at launch · live {LIVE_VERSION}",
             f"**Baseline** {len(rules)} rules, thresholds tuned on the training days",
             "**Explainability** SHAP (TreeExplainer)"]
    st.caption("  \n".join(spec))

m_row, r_row = at_budget("model", budget), at_budget("rules", budget)

# ---------- header ----------
st.markdown("## Transaction Monitoring")


VIEWS = ["Introduction", "Overview", "Data", "Insights", "Alerts", "Documentation"]
st.session_state.setdefault("view_prev", VIEWS[0])
st.session_state.setdefault("view", st.session_state.view_prev)


def keep(key: str) -> None:
    # a segmented control can be clicked off; keep the last choice instead
    if st.session_state[key] is None:
        st.session_state[key] = st.session_state[f"{key}_prev"]
    st.session_state[f"{key}_prev"] = st.session_state[key]


def open_view(v: str) -> None:
    st.session_state.update(view=v, view_prev=v)


def details(target: str, key: str, label: str = "Details →") -> None:
    st.button(label, key=f"go_{key}", on_click=open_view, args=(target,))


def outcomes_grid() -> None:
    fa, fa_r = m_row.false_alarms, r_row.false_alarms
    cells = [
        ("Detected", "ok", m_row.caught, m_row.recall, r_row.caught),
        ("Missed", "err", m_row.missed, m_row.missed / N_LAUND, r_row.missed),
        ("False positive", "err", fa, fa / N_NORMAL, fa_r),
        ("Cleared", "ok", N_NORMAL - fa, (N_NORMAL - fa) / N_NORMAL, N_NORMAL - fa_r),
    ]

    def fmt(v) -> str:
        return num(v) if v < 100_000 else short(v)

    def cell(label, cls, value, share, base) -> str:
        return (f"<div class='c {cls}'><div class='n'>{label}</div><div class='v'>{fmt(value)}</div>"
                f"<div class='l'>{pct(share)} of row</div><div class='r'>Baseline {fmt(base)}</div></div>")

    st.markdown(
        "<div class='fc-grid fc-cm'><div></div><div class='h'>Alerted</div><div class='h'>Not alerted</div>"
        f"<div class='rh'>Laundering</div>{cell(*cells[0])}{cell(*cells[1])}"
        f"<div class='rh'>Legitimate</div>{cell(*cells[2])}{cell(*cells[3])}</div>",
        unsafe_allow_html=True,
    )


TEST_NAME = {"Beats current rules": "Outperforms baseline rules"}
TEST_INFO = {
    "Out-of-time performance": "Performance holds on days never used for any modelling decision.",
    "Beats current rules": "The model outperforms the baseline rules at the same alert budget.",
    "Sampling uncertainty": "The result is not down to chance: resampling the test days gives a narrow range.",
    "No leakage": "No feature reveals the label: a model trained on shuffled labels scores at random level.",
    "Graph features add value": "The network features improve ranking enough to justify their inclusion.",
    "Not reliant on one feature": "Performance does not depend on payment format, a known shortcut in this data.",
    "Calibration": "Scores can be read as probabilities: predicted and observed laundering rates agree.",
    "Daily stability": "Detection holds on each test day, not only on average.",
    "Typology coverage": "Every laundering pattern is detected, not only the most common ones.",
    "Within capacity": "Alert volume on the test days stays within the daily budget.",
}
CHECK_NAME = {"Score PSI": "Score drift (PSI)", "Feature PSI": "Feature drift (PSI)"}
# Where each test and check sits: SR 11-7 validation elements for the tests, monitoring dimensions for the checks.
TEST_CAT = {"Out-of-time performance": "Outcomes analysis", "Beats current rules": "Benchmarking",
            "Sampling uncertainty": "Outcomes analysis", "No leakage": "Conceptual soundness",
            "Graph features add value": "Conceptual soundness", "Not reliant on one feature": "Conceptual soundness",
            "Calibration": "Outcomes analysis", "Daily stability": "Outcomes analysis", "Typology coverage": "Outcomes analysis",
            "Within capacity": "Implementation and use"}
TEST_METHOD = {
    "Out-of-time performance": "PR-AUC on the three test days, never used for any decision, against the two validation days.",
    "Beats current rules": "PR-AUC over the test days, and detection at the default budget, against the baseline rules.",
    "Sampling uncertainty": "100 bootstrap resamples of the test transfers; 2.5th to 97.5th percentile of PR-AUC.",
    "No leakage": "Refit with the training labels randomly permuted, same settings; PR-AUC on the test days.",
    "Graph features add value": "Refit without the network features, same settings; fall in test PR-AUC.",
    "Not reliant on one feature": "Refit without payment format, same settings; test PR-AUC kept.",
    "Calibration": "Test transfers in 13 score bands; largest gap between mean prediction and observed rate in bands of "
                   "100+ transfers.",
    "Daily stability": "Detection at the default budget on each test day, against the rate over all test days.",
    "Typology coverage": "Detection at the default budget for each laundering pattern in the patterns file, and for "
                         "laundering outside them.",
    "Within capacity": "Alerts per test day at the cut-off set on validation, against the budget.",
}
CHECK_CAT = {"PR-AUC": "Discrimination", "Detection rate": "Discrimination", "Peak alert volume": "Capacity",
             "Score PSI": "Stability", "Feature PSI": "Stability", "Top-driver stability": "Stability",
             "Calibration gap": "Calibration", "Data quality": "Data", "Payment-format coverage": "Coverage",
             "Unproductive baseline rules": "Baseline"}
CHECK_DEF = {
    "PR-AUC": "PR-AUC of the live record over the test days, against v1.0 on validation; relative fall.",
    "Detection rate": "Share of laundering in the alerts at the default budget, against v1.0 on validation; relative fall.",
    "Peak alert volume": "Alerts at the default budget on the busiest test day, against the budget.",
    "Score PSI": "PSI (10 bins) of each day's scores against the live model's scores on the days its cut-off was set.",
    "Feature PSI": "PSI (10 bins) of each numeric feature each day against the live model's training days; largest shown.",
    "Calibration gap": "Transfers in 13 score bands; largest gap between mean prediction and observed rate in bands of "
                       "100+ transfers.",
    "Data quality": "Data checks run before modelling (missing fields, amounts, duplicates, removed days) at warning.",
    "Payment-format coverage": "Detection at the default budget for each payment format with 20+ laundering transfers; "
                               "lowest shown.",
    "Top-driver stability": "Top five features by mean absolute SHAP for each live version against the one before; "
                            "number replaced.",
    "Unproductive baseline rules": "Baseline rules that flagged no laundering on the test days, every rule on, no budget.",
}
CHECK_FREQ = {"Top-driver stability": "Each release", "Unproductive baseline rules": "Periodic review"}
CHECK_INFO = {
    "PR-AUC": "Ranking quality on the test days, against validation.",
    "Detection rate": "Share of laundering detected at the default budget, against validation.",
    "Peak alert volume": "Busiest test day against the daily alert budget.",
    "Score PSI": "Shift in the distribution of model scores, against validation.",
    "Feature PSI": "Largest shift in any input feature, against validation.",
    "Calibration gap": "Largest gap between predicted and observed laundering rates in a score band.",
    "Data quality": "Warnings raised by the data checks run before modelling.",
    "Unproductive baseline rules": "Baseline rules that detected no laundering on the test days.",
    "Payment-format coverage": "Lowest detection rate among payment formats with enough laundering to measure.",
    "Top-driver stability": "Changes in the current model's five most important features since the previous version.",
}

# Decision policy: how a finding becomes an action. The rating sets the severity and the urgency; the check sets the
# response, a template written once per check type and filled with the facts of the finding. Every finding is
# generated from a check that is outside its limits.
RESPONSE = {
    "breach": ("High", "Immediate", "act now and escalate to the model owner and validation, with a remediation plan "
                                    "before any further material change"),
    "warn": ("Medium", "Next review", "act by the next periodic review and monitor at every run"),
}
CAL = ("Restrict scores to ranking and recalibrate before they are read as probabilities ({band} band: {predicted} "
       "predicted, {observed} observed).")
TEMPLATE = {
    "Calibration": CAL, "Calibration gap": CAL,
    "Typology coverage": "Introduce a compensating control (targeted rules or manual review) for laundering outside the "
                         "named patterns, detected at {unnamed}; develop features for it.",
    "Payment-format coverage": "Introduce a compensating control (targeted rules or manual review) for {formats}, detected "
                               "at {lowest}; review the model's dependence on payment format.",
    "Feature PSI": "Maintain daily retraining; review the definition and source of {feature}, the most shifted input "
                   "(PSI {value} on {day}).",
    "Score PSI": "Re-set the cut-off on recent data; the score distribution shifted on {day} (PSI {value}).",
    "PR-AUC": "Revalidate the live model (PR-AUC {value} against {ref} at validation) and assess a retrain or challenger.",
    "Detection rate": "Revalidate the live model (detection {value} against {ref} at validation) and review the cut-off.",
    "Peak alert volume": "Review the cut-off against investigator capacity ({value} alerts on {day}, budget {budget}).",
    "Data quality": "Resolve at source ({names}) and re-run the affected checks.",
    "Unproductive baseline rules": "Retire or retune {rules} in the baseline rule set.",
    "Top-driver stability": "Model owner to review the change in the top five drivers from {prev} to {cur} ({out} replaced "
                            "by {new}) before the next release.",
}


def response_text(key: str, facts: dict) -> str:
    t = TEMPLATE.get(key, "Revalidate before further use ({result}).")
    return t.format_map(collections.defaultdict(str, facts))


def mitigation_status(key: str) -> tuple[tuple[str, str], str]:
    """Status, and the evidence that the mitigant is working where the data can show it; otherwise the finding is open."""
    if key == "Feature PSI" and vdays is not None:
        d = vdays.sort_values("date").iloc[-1]
        if d.live_psi < d.frozen_psi:
            return ("ok", "Action in place"), f"; on {day(d.date, False)} the retrained model is at {d.live_psi:.2f} against " \
                                                f"{d.frozen_psi:.2f} for v1.0 unchanged"
    return ("warn", "Open"), ""


def lead(label: str, text: str) -> str:
    """'Requirement: scores can ...': lower-cases the first letter unless it starts an acronym."""
    return f"{label}: {text[0].lower() + text[1:] if text[:2] != text[:2].upper() else text}" if text else ""


def test_facts(t) -> dict:
    facts = {"result": t.result}
    if t.test == "Calibration" and "Calibration gap" in CHECK_BY_NAME:
        facts.update(CHECK_BY_NAME["Calibration gap"].get("facts", {}))
    if t.test == "Typology coverage" and typ is not None:
        u = typ[typ.typology.isin(["Not in a named pattern", "UNATTRIBUTED"])]
        facts["unnamed"] = pct(u.model_recall.iloc[0]) if len(u) else ""
    return facts


def status_items() -> list[dict]:
    """Failed validation tests, then monitoring checks outside their limits (a failed test is not repeated as a check)."""
    failed = [] if vtests is None else [
        dict(key=t.test, name=TEST_NAME.get(t.test, t.test), kind="Validation test", status="breach", word="Failed",
             facts=test_facts(t),
             meaning=lead("Requirement", TEST_INFO.get(t.test, t.criterion)), result=t.result)
        for t in vtests.itertuples() if t.status == "fail"]
    same = {"Calibration gap": "Calibration"}
    tests_failed = {f["name"] for f in failed}
    checks = [dict(key=c["check"], facts=c.get("facts", {}), name=CHECK_NAME.get(c["check"], c["check"]),
                   kind="Monitoring check", status=c["status"],
                   word=STATUS_WORD[c["status"]], meaning=lead("Monitors", CHECK_INFO.get(c["check"], "")),
                   result=f"{c['value']} · {c['detail']}")
              for c in CHECKS if c["status"] != "ok" and same.get(c["check"]) not in tests_failed]
    return failed + checks


def findings_html(items: list[dict]) -> str:
    return "<div class='fc-find'>" + "".join(
        f"<div class='f' style='border-color:{STATUS[i['status']]}; background:{STATUS_TINT[i['status']]}'>"
        f"<div class='t'>{escape(i['name'])} · <span style='color:{STATUS[i['status']]}'>{escape(i['word'])}</span></div>"
        f"<div class='m'>{escape(i['meaning'])}</div><div class='r'>{escape(i['kind'])} · {escape(i['result'])}</div></div>"
        for i in items) + "</div>"


def table_html(headers: list[str], rows: list[list], bold: int = 0, status: int | tuple = (),
               widths: list[int] | None = None) -> str:
    """A plain HTML table; `status` columns hold (status key, word) and are coloured; `widths` in percent per column."""
    status = (status,) if isinstance(status, int) else status

    def td(k, v):
        if k in status:
            key, word = v
            return f"<td class='s' style='color:{STATUS[key]}'>{ICON[key]} {escape(word)}</td>"
        return f"<td class='n'>{escape(str(v))}</td>" if k == bold else f"<td>{escape(str(v))}</td>"
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(td(k, v) for k, v in enumerate(r)) + "</tr>" for r in rows)
    cols = "<colgroup>" + "".join(f"<col style='width:{w}%'>" for w in widths) + "</colgroup>" if widths else ""
    return f"<table class='fc-table'>{cols}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def progression_chart(metric: str, height: int, labels: bool = True) -> go.Figure:
    """Every version in order: the candidate (blue = promoted, grey = not) against the model it had to beat.
    Circle = new data (refresh), diamond = model change, star = launch. Shaded bands group each day."""
    st_ = steps.reset_index(drop=True)
    x = list(st_.version)
    live_col = "live_pr_auc" if metric == "pr_auc" else "live_psi"
    fig = go.Figure()
    for i, (dte, g) in enumerate(st_.groupby("date", sort=False)):
        x0, x1 = g.index.min() - 0.5, g.index.max() + 0.5
        if i % 2:
            fig.add_vrect(x0=x0, x1=x1, fillcolor="rgba(0,0,0,0.035)", line_width=0, layer="below")
        fig.add_annotation(x=(x0 + x1) / 2, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                           text=day(dte, False), font=dict(size=11, color=INK_2))
    fig.add_scatter(x=x, y=st_[live_col], name="Comparison model", mode="markers",
                    marker=dict(symbol="line-ew", size=16, line=dict(width=3, color=INK_2)),
                    hovertemplate="Comparison model: %{y:.3f}<extra></extra>")
    ok = st_.decision == "Adopted"
    fig.add_scatter(
        x=x, y=st_[metric], name="Candidate", mode="markers+text" if labels else "markers",
        marker=dict(size=13, symbol=[KIND[k][0] for k in st_.kind], color=[MODEL if o else RULES for o in ok],
                    line=dict(color="white", width=1.5)),
        text=[f"{v:.2f}" if pd.notna(v) else "" for v in st_[metric]], textposition="top center",
        customdata=np.stack([[KIND[k][1] for k in st_.kind], st_.change, st_.outcome], axis=-1),
        hovertemplate="%{x} · %{customdata[0]}<br>%{customdata[1]}<br>%{y:.3f} · %{customdata[2]}<extra></extra>")
    if metric == "psi":
        fig.add_hline(y=LIMITS["psi"][1], line=dict(color=INK_2, dash="dash", width=1), annotation_text=f"breach {LIMITS['psi'][1]}",
                      annotation_position="bottom right", annotation_font_color=INK_2)
    top = np.nanmax(np.r_[st_[metric].to_numpy(dtype=float), st_[live_col].to_numpy(dtype=float)])
    fig.update_yaxes(range=[0, top * 1.25])
    fig.update_xaxes(type="category")
    fig = style(fig, height, legend=False)
    fig.update_layout(margin=dict(t=24))
    return fig


def threshold_chart(height: int) -> go.Figure:
    s_ = op_launch[op_launch.method == "model"].sort_values("budget_per_day")
    f1 = 2 * s_.valid_precision * s_.valid_recall / (s_.valid_precision + s_.valid_recall)
    fig = go.Figure()
    for y_, name, dash in ((s_.valid_precision, "Precision", "dot"), (s_.valid_recall, "Recall", "solid"), (f1, "F1", "solid")):
        fig.add_scatter(x=s_.budget_per_day, y=y_, name=name, mode="lines+markers",
                        line=dict(color=MODEL if name != "F1" else "#0b0b0b", width=2.5 if name != "F1" else 2, dash=dash),
                        marker=dict(size=5), hovertemplate=f"{name}: %{{y:.1%}}<extra></extra>")
    best = s_[s_.budget_per_day == DEFAULT_BUDGET]
    fig.add_scatter(x=best.budget_per_day, y=f1[best.index], mode="markers", showlegend=False, hoverinfo="skip",
                    marker=dict(size=13, color="#0b0b0b", line=dict(color="white", width=2)))
    fig.add_vline(x=DEFAULT_BUDGET, line=dict(color=INK_2, dash="dash", width=1))
    fig.update_xaxes(type="log", tickvals=[5, 10, 30, 100, 300, 1000, 3000], title="Alerts per day (log scale)")
    fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
    return style(fig, height, hover="x unified")


@contextmanager
def panel(col, title: str, sub: str | None = None, link: tuple[str, str] | None = None):
    """One card: bordered, same height as the others in its row, optional Details link to another page."""
    with col, st.container(border=True, height="stretch"):
        card_head(title, sub)
        yield
        if link:
            details(*link)


def kpi_row(items: list[dict]) -> None:
    for c_, it in zip(st.columns(len(items)), items):
        c_.metric(it["label"], it["value"], it.get("delta"), delta_color=it.get("color", "normal"), border=True,
                  help=it.get("help"))


def section(title: str, sub: str) -> None:
    st.markdown(f"#### {title}")
    st.caption(sub)


CHECK = {c_["check"]: c_ for c_ in CHECKS}


# ---------- Introduction: what this is, the approach, the version story, and where each part is ----------
TAB_SUMMARY = {
    "Overview": "Headline performance against the baseline rules at the selected budget, with the key risk drivers, "
                "version history and open exceptions.",
    "Data": "The dataset by day and split, how the 33 features are engineered from the ledger, feature and score drift, "
            "and the data-quality checks.",
    "Insights": "What the analysis shows and the decision each supports (capacity, prioritisation, investigation, model "
                "development, retraining), control findings with their responses, and feature importance across versions.",
    "Alerts": "A sample alert queue; for each alert, the red flags that triggered it (grounds for suspicion) and its "
              "SHAP score breakdown.",
    "Documentation": "The version history with the criteria and outcome of every change, the threshold decision, "
                     "validation tests and monitoring checks, explainability, the model card and the baseline rules.",
}
SPLIT_USE = {"Burn-in": "Feature history only", "Train": "Model fitting", "Validation": "Threshold and tree count",
             "Test": "All reported results"}


def introduction() -> None:
    section("Purpose", "A transaction-monitoring model for anti-money laundering, built on synthetic bank transfers. It ranks "
                       "each day's transfers so investigators review the most likely laundering first, within a fixed daily "
                       "alert budget, and is compared against a rules-based baseline.")
    if days_ is not None:
        cards = []
        for role, g in days_.groupby("role", sort=False):
            span = period(f"{g.date.min()} to {g.date.max()}") if len(g) > 1 else day(g.date.iloc[0], False)
            cards.append(f"<div class='s'><div class='k'>{escape(role)}</div><div class='n'>{escape(span)}</div>"
                         f"<div class='v'>{short(g.transactions.sum())} transfers · {int(g.laundering.sum()):,} laundering</div>"
                         f"<div class='t'>{escape(SPLIT_USE.get(role, ''))}</div></div>")
        with st.container(border=True):
            card_head("Data", f"IBM AML HI-Small (synthetic) · {short(days_.transactions.sum())} transfers · about 1 in 1,000 "
                              "is laundering · every feature uses only earlier data")
            st.markdown(f"<div class='fc-flow'>{'<div class=a>→</div>'.join(cards)}</div>", unsafe_allow_html=True)

    a, b = st.columns(2)
    n_feat = int(ADOPTED.features) if ADOPTED is not None else len(sg)
    with panel(a, "Approach"):
        st.markdown(
            f"- **Model**: gradient boosting (scikit-learn), selected for simplicity of use; {n_feat} features describing "
            "the transfer, recent account activity and the payment network\n"
            f"- **Baseline**: {len(rules)} rules representative of current monitoring, thresholds tuned on the training days\n"
            "- **Alert threshold**: each live model's cut-off is set on the days it was last assessed on to produce the daily "
            "alert budget, then applied unchanged to the next day\n"
            "- **Explainability**: SHAP attributions and plain-language red flags for every alert\n"
            "- **Versioning**: after launch, each test day brings a scheduled retrain, which always goes live with its changes "
            "documented, and one model change, promoted only if it meets fixed criteria")
    with panel(b, "Key results", f"{'Live record' if LIVE_REC else 'Test days'} · {DEFAULT_BUDGET} alerts a day"):
        lines = [f"- **Detection**: {pct(kpis.model_recall)} of laundering, against {pct(kpis.rules_recall)} for the rules",
                 f"- **Precision**: {pct(kpis.model_precision)} of alerts are laundering, against {pct(kpis.rules_precision)}"]
        if vtests is not None:
            failed = ", ".join(t.lower() for t in vtests[vtests.status == "fail"].test)
            lines.append(f"- **Validation**: {N_PASS} of {len(vtests)} tests passed" + (f"; open findings: {failed}" if failed else ""))
        if steps is not None and vdays is not None:
            after = steps[steps.kind != "Launch"]
            diff = vdays[vdays.live_version != "v1.0"]
            better = int((diff.live_pr_auc > diff.frozen_pr_auc).sum())
            rt, mc = after[after.kind == "Data refresh"], after[after.kind == "Model change"]
            lines.append(f"- **Versioning**: {int((rt.outcome == 'Promoted').sum())} of {len(rt)} scheduled retrains and "
                         f"{int((mc.outcome == 'Promoted').sum())} of {len(mc)} model changes promoted; the updated model "
                         f"outperformed v1.0 left unchanged on {better} of {len(diff)} days")
        st.markdown("\n".join(lines))

    if steps is not None:
        lines = []
        for d, g in steps.groupby("date", sort=False):
            items = []
            for r in g.itertuples():
                if r.kind == "Launch":
                    items.append(f"{r.version} launched after full validation")
                    continue
                what = (f"Retrained on data from {period(r.trained_on)}" if r.kind == "Data refresh"
                        else f"Model change – {str(r.change).split(': ', 1)[-1]}")
                items.append(f"{what}: {r.version} promoted" if r.outcome == "Promoted" else
                             f"{what}: {r.version} not promoted; {r.compared_with} retained")
            lines.append(f"- **{day(d, False)}**\n" + "\n".join(f"  - {t}" for t in items))
        with panel(st.container(), "Version history",
                   "Each test day the live model is retrained on the latest four days and the retrain goes live, with what it "
                   "changed recorded. One model change is then tested and promoted only if it meets fixed criteria; otherwise "
                   "the live model is retained.",
                   ("Documentation", "intro_versions")):
            st.markdown("\n".join(lines + [f"- **Live**: {LIVE_VERSION}"]))

    for c_, (name, text) in zip(st.columns(len(TAB_SUMMARY)), TAB_SUMMARY.items()):
        with panel(c_, name, text, (name, f"intro_{name.lower()}", "Open →")):
            pass


# ---------- Overview: headline numbers and the main charts; each card opens its page ----------
def overview() -> None:
    fm, fr = fp_rate(m_row), fp_rate(r_row)
    kpi_row([
        dict(label="Alerts per day", value=num(m_row.test_alerts_per_day), color="inverse",
             delta=f"{m_row.test_alerts_per_day - r_row.test_alerts_per_day:+,.0f} vs baseline",
             help=f"Average over the test days. Baseline rules: {num(r_row.test_alerts_per_day)}."),
        dict(label="Detection rate", value=pct(m_row.recall), delta=f"{(m_row.recall - r_row.recall) * 100:+.0f} pts vs baseline",
             help=f"Share of laundering transfers that were alerted. Baseline rules: {pct(r_row.recall)}."),
        dict(label="False positive rate", value=pct(fm), color="inverse",
             delta=f"{(fm - fr) * 100:+.0f} pts vs baseline" if not (pd.isna(fm) or pd.isna(fr)) else None,
             help=f"Share of alerts that are not laundering. Baseline rules: {pct(fr)}."),
        dict(label="PR-AUC", value=f"{kpis.model_pr_auc:.2f}", delta=f"{kpis.model_pr_auc / kpis.rules_pr_auc:.0f}× baseline",
             help=f"Area under the precision-recall curve: ranking quality across all alert budgets (1 = perfect). "
                  f"Baseline rules {kpis.rules_pr_auc:.3f}; random ranking {kpis.baseline_pr_auc:.4f}."),
    ])
    a, b = st.columns([1.3, 1])
    with panel(a, "Detection rate by budget", f"{'Live record' if LIVE_REC else 'Test days'} · dashed line = selected budget",
               ("Insights", "performance")):
        show(budget_chart("recall", budget, 320), "ov_recall")
    with panel(b, "Alert outcomes", "Test days combined · blue = correct outcome", ("Alerts", "alerts")):
        outcomes_grid()
    a, b, c3 = st.columns(3)
    with panel(a, "Key risk drivers", f"{'Current model ' if LIVE_REC else ''}{CURRENT} · feature importance over 20,000 transfers",
               ("Documentation", "explain")):
        show(shap_bars(6, 360), "ov_shap")
    with panel(b, "Version history", f"PR-AUC when assessed · blue = promoted · live {LIVE_VERSION}", ("Documentation", "versions")):
        if steps is None:
            pending()
        else:
            show(progression_chart("pr_auc", 360, labels=False), "ov_versions")
    with panel(c3, "Status", "Failed validation tests and monitoring exceptions", ("Documentation", "status")):
        flagged = status_items()
        if not flagged:
            st.success("All validation tests passed and all monitoring checks are within limits.")
        else:
            st.markdown(findings_html(flagged), unsafe_allow_html=True)


# ---------- Data: the dataset, how features are engineered, distributions and drift, data quality ----------
FE_STEPS = [
    ("Ledger", "Time, sender, receiver, amounts, currencies, payment format"),
    ("Prepare", "Amounts converted to USD; 1 Sep kept as history; later days removed; quality checks"),
    ("Account histories", "Every account's payments in and out, in time order"),
    ("Time windows", "Counts and values in the last hour, 24 hours and so far"),
    ("Network", "First payment between a pair, counterparties, pass-through, PageRank"),
    ("Features", "33 per transfer, each from earlier data only"),
]
ALL = "All history since 1 Sep"
FEATURE_DOC = {  # definition, window, ledger fields
    "log_amount_usd": ("Amount converted to USD, log10 scale", "This transfer", "Amount, currency"),
    "fmt": ("Payment format: ACH, wire, cheque, credit card, cash, Bitcoin or reinvestment", "This transfer", "Payment format"),
    "cur_paid": ("Currency the sender paid in", "This transfer", "Payment currency"),
    "cur_recv": ("Currency the receiver was paid in", "This transfer", "Receiving currency"),
    "cross_currency": ("Paid and received currencies differ", "This transfer", "Payment and receiving currency"),
    "same_bank": ("Sender and receiver hold accounts at the same bank", "This transfer", "Sender and receiver bank"),
    "self_transfer": ("Sender and receiver are the same account", "This transfer", "Sender, receiver"),
    "hour": ("Hour of day of the transfer", "This transfer", "Timestamp"),
    "s_out_1h": ("Payments the sender made", "Last hour", "Sender, timestamp"),
    "s_out_24h": ("Payments the sender made", "Last 24 hours", "Sender, timestamp"),
    "s_out_sofar": ("Payments the sender made", ALL, "Sender, timestamp"),
    "s_in_24h": ("Payments the sender received", "Last 24 hours", "Sender, receiver, timestamp"),
    "s_in_sofar": ("Payments the sender received", ALL, "Sender, receiver, timestamp"),
    "s_sum_out_24h_log": ("Value the sender paid out, USD, log10", "Last 24 hours", "Sender, amount, timestamp"),
    "s_secs_since_prev_out": ("Time since the sender's previous payment", ALL, "Sender, timestamp"),
    "s_amt_vs_usual": ("This amount against the sender's average payment, log10 ratio", ALL, "Sender, amount"),
    "r_in_1h": ("Payments the receiver received", "Last hour", "Receiver, timestamp"),
    "r_in_24h": ("Payments the receiver received", "Last 24 hours", "Receiver, timestamp"),
    "r_in_sofar": ("Payments the receiver received", ALL, "Receiver, timestamp"),
    "r_out_24h": ("Payments the receiver made", "Last 24 hours", "Sender, receiver, timestamp"),
    "r_out_sofar": ("Payments the receiver made", ALL, "Sender, receiver, timestamp"),
    "r_sum_in_24h_log": ("Value the receiver received, USD, log10", "Last 24 hours", "Receiver, amount, timestamp"),
    "r_secs_since_prev_in": ("Time since the receiver's previous incoming payment", ALL, "Receiver, timestamp"),
    "first_pair": ("First payment from this sender to this receiver", ALL, "Sender, receiver"),
    "s_distinct_payees": ("Distinct accounts the sender has paid", ALL, "Sender, receiver"),
    "r_distinct_payers": ("Distinct accounts that have paid the receiver", ALL, "Sender, receiver"),
    "s_new_payees_24h": ("Accounts the sender paid for the first time", "Last 24 hours", "Sender, receiver, timestamp"),
    "r_new_payers_24h": ("Accounts that paid the receiver for the first time", "Last 24 hours", "Sender, receiver, timestamp"),
    "s_secs_since_prev_in": ("Time since the sender last received money", ALL, "Sender, receiver, timestamp"),
    "s_pass_ratio": ("Sender's payments out per payment in", ALL, "Sender, receiver"),
    "r_pass_ratio": ("Receiver's payments out per payment in", ALL, "Sender, receiver"),
    "s_pagerank": ("Sender's PageRank on the transfer network, log10 relative to the average account",
                   "Network before the day judged", "Sender, receiver"),
    "r_pagerank": ("Receiver's PageRank on the transfer network, log10 relative to the average account",
                   "Network before the day judged", "Sender, receiver"),
}
ROLE_COLORS = {"Burn-in": "#c3c2b7", "Train": "#6250d6", "Validation": "#eb6834", "Test": MODEL}
STEP_DIRECT, STEP_USD, STEP_WIN = "This transfer", "USD conversion", "Time windows (1 h, 24 h)"
STEP_HIST, STEP_PAIR, STEP_NET = "Running history (so far)", "First payments between accounts", "Network graph (PageRank)"
FE_MAP = {  # feature: (engineering step, ledger fields)
    "log_amount_usd": (STEP_USD, ["Amount", "Currency"]), "fmt": (STEP_DIRECT, ["Payment format"]),
    "cur_paid": (STEP_DIRECT, ["Currency"]), "cur_recv": (STEP_DIRECT, ["Currency"]), "cross_currency": (STEP_DIRECT, ["Currency"]),
    "same_bank": (STEP_DIRECT, ["Bank"]), "self_transfer": (STEP_DIRECT, ["Sender", "Receiver"]), "hour": (STEP_DIRECT, ["Timestamp"]),
    "s_out_1h": (STEP_WIN, ["Sender", "Timestamp"]), "s_out_24h": (STEP_WIN, ["Sender", "Timestamp"]),
    "s_in_24h": (STEP_WIN, ["Sender", "Timestamp"]), "r_in_1h": (STEP_WIN, ["Receiver", "Timestamp"]),
    "r_in_24h": (STEP_WIN, ["Receiver", "Timestamp"]), "r_out_24h": (STEP_WIN, ["Receiver", "Timestamp"]),
    "s_sum_out_24h_log": (STEP_WIN, ["Sender", "Amount", "Timestamp"]), "r_sum_in_24h_log": (STEP_WIN, ["Receiver", "Amount", "Timestamp"]),
    "s_out_sofar": (STEP_HIST, ["Sender", "Timestamp"]), "s_in_sofar": (STEP_HIST, ["Sender", "Timestamp"]),
    "r_in_sofar": (STEP_HIST, ["Receiver", "Timestamp"]), "r_out_sofar": (STEP_HIST, ["Receiver", "Timestamp"]),
    "s_secs_since_prev_out": (STEP_HIST, ["Sender", "Timestamp"]), "r_secs_since_prev_in": (STEP_HIST, ["Receiver", "Timestamp"]),
    "s_secs_since_prev_in": (STEP_HIST, ["Sender", "Timestamp"]), "s_amt_vs_usual": (STEP_HIST, ["Sender", "Amount"]),
    "s_pass_ratio": (STEP_HIST, ["Sender", "Timestamp"]), "r_pass_ratio": (STEP_HIST, ["Receiver", "Timestamp"]),
    "first_pair": (STEP_PAIR, ["Sender", "Receiver"]), "s_distinct_payees": (STEP_PAIR, ["Sender", "Receiver"]),
    "r_distinct_payers": (STEP_PAIR, ["Sender", "Receiver"]), "s_new_payees_24h": (STEP_PAIR, ["Sender", "Receiver", "Timestamp"]),
    "r_new_payers_24h": (STEP_PAIR, ["Sender", "Receiver", "Timestamp"]),
    "s_pagerank": (STEP_NET, ["Sender", "Receiver"]), "r_pagerank": (STEP_NET, ["Sender", "Receiver"]),
}
# drift by construction: features that depend on how much history exists, against pure time-window counts
HISTORY_DEPENDENT = {f for f, (st_, _) in FE_MAP.items() if st_ in (STEP_HIST, STEP_PAIR)}
PURE_WINDOW = {f for f, (st_, _) in FE_MAP.items() if st_ == STEP_WIN}


IV_BANDS = [(0.02, "weak"), (0.10, "medium"), (0.30, "strong")]   # information value bands, standard in model development


def iv_chart(height: int) -> go.Figure:
    t = fiv.copy()
    rank = dict(zip(sg.feature, sg["rank"]))
    t["name"] = t.feature.map(FEATURE_NAMES).fillna(t.label)
    t["grp"] = t.group.replace({"Graph": "Network"})
    t = t.sort_values("iv")
    fig = go.Figure()
    for g_, c_ in (("Transaction", GROUP_COLORS["Transaction"]), ("Velocity", GROUP_COLORS["Velocity"]),
                   ("Network", GROUP_COLORS["Graph"])):
        u = t[t.grp == g_]
        fig.add_bar(y=u.name, x=u.iv, orientation="h", name=g_, marker_color=c_,
                    text=[f"{v:.2f} · #{rank.get(f, '—')}" for v, f in zip(u.iv, u.feature)], textposition="outside",
                    cliponaxis=False, hovertemplate="%{y}: information value %{x:.3f}<extra></extra>")
    for v_, name in IV_BANDS:
        fig.add_vline(x=v_, line=dict(color=INK_2, dash="dot", width=1), annotation_text=name, annotation_position="top",
                      annotation_font_color=INK_2)
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(categoryorder="array", categoryarray=list(t.name), showgrid=False)
    fig.update_xaxes(title="Information value", range=[0, t.iv.max() * 1.25])
    return style(fig, height)


def woe_chart(feature: str, height: int) -> go.Figure:
    b = fwoe[fwoe.feature == feature].copy()
    cat = feature in ("fmt", "cur_paid", "cur_recv")
    b["name"] = b.bin if cat or b.lo.isna().all() else [
        "Missing" if pd.isna(lo) else (f"{lo:,.3g}" if lo == hi else f"{lo:,.3g} to {hi:,.3g}") for lo, hi in zip(b.lo, b.hi)]
    fig = go.Figure(go.Bar(x=b.name, y=b.woe, marker_color=[MODEL if w > 0 else RULES for w in b.woe],
                           customdata=np.stack([b.n, b.rate, b.laundering], axis=-1),
                           hovertemplate="%{x}: WoE %{y:+.2f}<br>%{customdata[0]:,} transfers · %{customdata[2]:,} laundering "
                                         "(%{customdata[1]:.3%})<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=INK_2, width=1))
    fig.update_xaxes(title="Bin" if cat else "Value range (training-day deciles)", type="category", tickangle=-30)
    fig.update_yaxes(title="Weight of evidence")
    return style(fig, height, legend=False)


def corr_chart(height: int) -> go.Figure:
    labels = list(dict.fromkeys(fcorr.l1))
    names = [FEATURE_NAMES.get(f, l_) for f, l_ in dict(zip(fcorr.f1, fcorr.l1)).items()]
    piv = fcorr.pivot_table(index="l1", columns="l2", values="rho").reindex(index=labels, columns=labels)
    fig = go.Figure(go.Heatmap(z=piv.to_numpy(), x=names, y=names, zmin=-1, zmax=1, xgap=1, ygap=1,
                               colorscale=[[0, "#eb6834"], [0.5, "#f1f0ec"], [1, MODEL]],
                               colorbar=dict(title="rho", thickness=10, len=0.6),
                               hovertemplate="%{y} · %{x}<br>Spearman %{z:+.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=10))
    fig.update_xaxes(showgrid=False, tickangle=-45, tickfont=dict(size=10))
    return style(fig, height, legend=False)


def volume_chart(height: int) -> go.Figure:
    d = days_.sort_values("date")
    fig = go.Figure()
    for role, g in d.groupby("role", sort=False):
        fig.add_bar(x=[day(v, False) for v in g.date], y=g.transactions, name=role, marker_color=ROLE_COLORS.get(role, RULES),
                    customdata=g.laundering, hovertemplate="%{x}: %{y:,} transfers · %{customdata} laundering<extra></extra>")
    fig.update_yaxes(title="Transfers")
    return style(fig, height)


def rate_chart(height: int) -> go.Figure:
    d = days_.sort_values("date").assign(rate=lambda x: x.laundering / x.transactions)
    fig = go.Figure()
    for role, g in d.groupby("role", sort=False):
        fig.add_bar(x=[day(v, False) for v in g.date], y=g.rate, name=role, marker_color=ROLE_COLORS.get(role, RULES),
                    hovertemplate="%{x}: %{y:.3%} of transfers are laundering<extra></extra>")
    fig.update_yaxes(title="Laundering rate", tickformat=".2%")
    return style(fig, height)


def format_mix_chart(height: int) -> go.Figure:
    pf = seg[seg.dimension == "Payment format"].copy()
    pf["t_share"] = pf.transactions / pf.transactions.sum()
    pf["l_share"] = pf.laundering / max(pf.laundering.sum(), 1)
    pf = pf.sort_values("t_share")
    fig = go.Figure()
    fig.add_bar(y=pf.segment, x=pf.t_share, orientation="h", name="Share of transfers", marker_color=RULES,
                hovertemplate="%{y}: %{x:.1%} of transfers<extra></extra>")
    fig.add_bar(y=pf.segment, x=pf.l_share, orientation="h", name="Share of laundering", marker_color=MODEL,
                hovertemplate="%{y}: %{x:.1%} of laundering<extra></extra>")
    fig.update_layout(barmode="group")
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(showgrid=False)
    return style(fig, height)


def pattern_chart(height: int) -> go.Figure:
    t = typ.assign(name=[("No named pattern" if x in ("Not in a named pattern", "UNATTRIBUTED") else typology_name(x))
                         for x in typ.typology]).sort_values("laundering_txns")
    fig = go.Figure(go.Bar(y=t.name, x=t.laundering_txns, orientation="h", marker_color=MODEL,
                           text=[f"{v:,}" for v in t.laundering_txns], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:,} laundering transfers<extra></extra>"))
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(title="Laundering transfers, test days")
    return style(fig, height, legend=False)


def drift_column(d_: str, v_: str, role: str) -> str:
    return f"{day(d_)} · {v_}" + (" (current)" if role == "current" else "")


def psi_heatmap(height: int) -> go.Figure:
    fd = fdrift.assign(col=[drift_column(d_, v_, r_) for d_, v_, r_ in zip(fdrift.date, fdrift.version, fdrift.role)],
                       o=(fdrift.role == "current").astype(int))
    cols = list(dict.fromkeys(fd.sort_values(["o", "date"]).col))
    order = fd.groupby("label").psi.max().sort_values(ascending=False).index.tolist()
    piv = fd.pivot_table(index="label", columns="col", values="psi").reindex(index=order, columns=cols)
    lo, hi = LIMITS["psi"]
    band = piv.map(lambda v: np.nan if pd.isna(v) else (0 if v < lo else 1 if v < hi else 2))
    fig = go.Figure(go.Heatmap(z=band.to_numpy(), x=cols, y=order, text=piv.map(lambda v: f"{v:.2f}").to_numpy(),
                               texttemplate="%{text}", textfont=dict(size=11, color="#0b0b0b"), zmin=0, zmax=2, showscale=False,
                               colorscale=[[0, "#e6f4e6"], [0.33, "#e6f4e6"], [0.34, "#fbe8bd"], [0.66, "#fbe8bd"],
                                           [0.67, "#f5c9c9"], [1, "#f5c9c9"]], xgap=2, ygap=2,
                               hovertemplate="%{y} · %{x}<br>PSI %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", showgrid=False)
    return style(fig, height, legend=False)


def bins_chart(feature_label: str, date: str, version: str, height: int) -> go.Figure:
    b = fbins[(fbins.label == feature_label) & (fbins.date == date) & (fbins.version == version)].sort_values("bin")
    rng_txt = [f"{lo:,.3g} to {hi:,.3g}" for lo, hi in zip(b.lo, b.hi)]
    fig = go.Figure()
    fig.add_bar(x=b.bin, y=b.ref_share, name="Reference (live model's training days)", marker_color=RULES,
                customdata=rng_txt, hovertemplate="Decile %{x} (%{customdata}): %{y:.1%}<extra></extra>")
    fig.add_bar(x=b.bin, y=b.cur_share, name=f"{day(date)} · {version}", marker_color=MODEL,
                customdata=np.stack([rng_txt, b.contribution], axis=-1),
                hovertemplate="Decile %{x} (%{customdata[0]}): %{y:.1%} · PSI contribution %{customdata[1]:.3f}<extra></extra>")
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Reference decile (feature value range in the hover)", dtick=1)
    fig.update_yaxes(title="Share of transfers", tickformat=".0%")
    return style(fig, height, hover="x unified")


def score_chart(date: str, height: int) -> go.Figure:
    b = sbins[sbins.date == date].sort_values("lo")
    mid = (b.lo + b.hi) / 2
    fig = go.Figure()
    fig.add_bar(x=mid, y=b.ref_share, width=0.24, name="Reference (days the cut-off was set on)", marker_color=RULES,
                hovertemplate="score 10^%{x:.2f}: %{y:.2%}<extra></extra>")
    fig.add_bar(x=mid, y=b.share, width=0.24, name=day(date), marker_color=MODEL, customdata=b.laundering,
                hovertemplate="score 10^%{x:.2f}: %{y:.2%} · %{customdata} laundering<extra></extra>")
    cutoff = daily.set_index("date").cutoff.get(date) if "cutoff" in daily.columns else None
    if cutoff is not None and pd.notna(cutoff):
        fig.add_vline(x=float(np.log10(max(cutoff, 1e-7))), line=dict(color=STATUS["breach"], dash="dash", width=1),
                      annotation_text=f"cut-off for {DEFAULT_BUDGET} a day", annotation_position="top left",
                      annotation_font_color=INK_2)
    fig.update_layout(barmode="overlay")
    fig.update_traces(opacity=0.8)
    fig.update_xaxes(title="Model score (log10)", tickvals=list(range(-7, 1)),
                     ticktext=["≤1e-7", "1e-6", "1e-5", "1e-4", "0.001", "0.01", "0.1", "1"])
    fig.update_yaxes(title="Share of transfers", type="log")
    return style(fig, height, hover="x unified")


def data_tab() -> None:
    n_pass = int((dq.status == "pass").sum())
    n_checked = int((dq.status != "info").sum())
    kpi_row([
        dict(label="Transfers", value=short(days_.transactions.sum()) if days_ is not None else "—",
             delta=period(f"{days_.date.min()} to {days_.date.max()}") if days_ is not None else None, color="off",
             help="IBM AML HI-Small, synthetic. Every transfer from 1 to 10 Sep 2022."),
        dict(label="Laundering rate", value=pct(days_.laundering.sum() / days_.transactions.sum()) if days_ is not None else "—",
             delta=f"{int(days_.laundering.sum()):,} laundering transfers" if days_ is not None else None, color="off",
             help="Share of all transfers labelled as laundering by the simulator."),
        dict(label="Features", value=str(len(sg)), delta="engineered from the ledger", color="off",
             help="Engineered per transfer from the ledger, each from earlier data only."),
        dict(label="Data checks", value=f"{n_pass} of {n_checked} pass", delta=f"{n_checked - n_pass} warnings", color="off",
             help="Checks run on the ledger before modelling."),
    ])
    section("Distributions and drift", "How the inputs and the scores shift from the days the live model learned from. PSI "
                                       "below 0.1 is stable, 0.1 to 0.25 is watch, above 0.25 is a breach.")
    a, b = st.columns([1.3, 1])
    with panel(a, "Feature drift by day", "PSI of every numeric feature against the training days of the model live that "
                                          "day, and of the current model on the last day · green = stable, amber = watch, "
                                          "red = breach"):
        show(psi_heatmap(60 + 21 * fdrift.label.nunique()), "dt_psi")
    with b:
        with panel(st.container(), "Largest drift: retrained against unchanged",
                   "Largest feature PSI each test day · live model retrained daily against v1.0 unchanged"):
            if vdays is None:
                pending()
            else:
                show(drift_chart(300), "dt_drift")
        with panel(st.container(), "Drift by construction",
                   "Features that depend on how much history exists grow as history accumulates, so they drift even when "
                   "behaviour does not; pure 1-hour and 24-hour counts do not"):
            hd = fdrift_live[fdrift_live.feature.isin(HISTORY_DEPENDENT)]
            pw = fdrift_live[fdrift_live.feature.isin(PURE_WINDOW)]
            if len(hd) and len(pw):
                h_, w_ = hd.loc[hd.psi.idxmax()], pw.loc[pw.psi.idxmax()]
                st.markdown(f"- **History-dependent** (running counts, first payments between accounts): largest PSI "
                            f"**{h_.psi:.2f}**, {h_.label}, {day(h_.date)}\n"
                            f"- **Pure time windows** (1-hour and 24-hour counts and values): largest PSI **{w_.psi:.2f}**, "
                            f"{w_.label}, {day(w_.date)}")
            else:
                pending()
    a, b = st.columns(2)
    with panel(a, "Feature distribution", "Pick a feature and a day · grey = reference (the live model's training days), "
                                          "blue = the day · PSI is the sum of the bin contributions"):
        if fbins is None:
            pending()
        else:
            labels = fbins.groupby("label").contribution.sum().sort_values(ascending=False).index.tolist()
            c1, c2 = st.columns(2)
            feat = c1.selectbox("Feature", labels, key="dt_feat", label_visibility="collapsed")
            role = fbins.role if "role" in fbins.columns else pd.Series("live", index=fbins.index)
            combos = (fbins.assign(role=role, o=(role == "current").astype(int))[["date", "version", "role", "o"]]
                      .drop_duplicates().sort_values(["o", "date"]))
            opts = [(r_.date, r_.version, r_.role) for r_ in combos.itertuples()]
            dsel, vsel, rsel = c2.selectbox("Day and model", opts, index=len([o for o in opts if o[2] == "live"]) - 1,
                                            key="dt_day", format_func=lambda o: drift_column(*o), label_visibility="collapsed")
            b_ = fbins[(fbins.label == feat) & (fbins.date == dsel) & (fbins.version == vsel)]
            st.caption(f"PSI {b_.contribution.sum():.2f} · {drift_column(dsel, vsel, rsel)}" if len(b_) else "")
            show(bins_chart(feat, dsel, vsel, 300), "dt_bins")
    with panel(b, "Score distribution", "Pick a day · grey = reference (the days its cut-off was set on), blue = the day · "
                                        "dashed = the cut-off for the default budget"):
        if sbins is None:
            pending()
        else:
            dts = sorted(sbins.date.unique())
            dsel = st.selectbox("Day", dts, index=len(dts) - 1, key="dt_sday", format_func=day, label_visibility="collapsed")
            show(score_chart(dsel, 330), "dt_scores")

    section("Feature engineering", "The engineered inputs, assessed on the training days: standalone predictive power, "
                                   "risk by value range, and redundancy. Every feature uses only transfers before it.")
    if fiv is None:
        pending()
    else:
        a, b = st.columns([1.15, 1])
        with panel(a, "Information value by feature", "Training days · standalone predictive power · dotted lines = weak, "
                                                      "medium and strong · label = value · rank in the current model"):
            show(iv_chart(60 + 20 * len(fiv)), "dt_iv")
        with b:
            with panel(st.container(), "Weight of evidence by bin",
                       "Training days · ln(share of laundering ÷ share of legitimate) per bin · above 0 = riskier than average"):
                order = fiv.sort_values("iv", ascending=False)
                feat = st.selectbox("Feature", list(order.feature), key="dt_woe", label_visibility="collapsed",
                                    format_func=lambda f: f"{FEATURE_NAMES.get(f, f)} · IV {order.set_index('feature').iv[f]:.2f}")
                show(woe_chart(feat, 300), "dt_woe_chart")
            with panel(st.container(), "Interpretation", "Standalone strength against contribution in the model"):
                strong = fiv[fiv.iv >= IV_BANDS[2][0]]
                weak = fiv.merge(sg[["feature", "rank"]], on="feature")
                weak = weak[(weak.iv < IV_BANDS[1][0]) & (weak["rank"] <= 10)]
                st.markdown(
                    f"- **{len(strong)} features are strong on their own** (information value above {IV_BANDS[2][0]}): "
                    + ", ".join(FEATURE_NAMES.get(f, f) for f in strong.sort_values("iv", ascending=False).feature) + ".\n"
                    + (f"- **{len(weak)} features rank in the model's top ten but are weak on their own**: "
                       + ", ".join(FEATURE_NAMES.get(f, f) for f in weak.feature)
                       + ". Their value comes from combinations with other features, which a tree model captures."
                       if len(weak) else "- Every top-ten feature in the model is also at least medium on its own."))
    if fcorr is not None:
        a, b = st.columns([1.6, 1])
        n_num = fcorr.f1.nunique()
        with panel(a, "Feature correlation", "Spearman correlation on 200,000 training transfers · numeric features"):
            show(corr_chart(120 + 18 * n_num), "dt_corr")
        with panel(b, "Redundant pairs", "Pairs with correlation of 0.8 or more · candidates to combine or drop at the next "
                                         "model change"):
            pairs = fcorr[(fcorr.f1 < fcorr.f2) & (fcorr.rho.abs() >= 0.8)].sort_values("rho", key=abs, ascending=False)
            if len(pairs):
                rows = [[FEATURE_NAMES.get(r.f1, r.l1), FEATURE_NAMES.get(r.f2, r.l2), f"{r.rho:+.2f}"] for r in pairs.itertuples()]
                st.markdown(table_html(["Feature", "Feature", "Spearman"], rows, widths=[42, 42, 16]), unsafe_allow_html=True)
            else:
                st.caption("No pair at 0.8 or more.")
    with panel(st.container(), "Feature catalogue", f"Every feature of the current model ({CURRENT}): transformation, "
                                                    "definition, window, source fields, information value and rank"):
        ivm = dict(zip(fiv.feature, fiv.iv)) if fiv is not None else {}
        cat = sg.sort_values("rank")
        rows = [[FEATURE_NAMES.get(r.feature, r.label), r.group.replace("Graph", "Network"),
                 FE_MAP.get(r.feature, ("", []))[0], *FEATURE_DOC.get(r.feature, ("", "", "")),
                 f"{ivm[r.feature]:.2f}" if r.feature in ivm else "—", f"#{r.rank}"] for r in cat.itertuples()]
        st.markdown(table_html(["Feature", "Group", "Transformation", "Definition", "Window", "Source fields", "IV", "Rank"],
                               rows, widths=[13, 8, 13, 26, 12, 14, 6, 8]), unsafe_allow_html=True)

    section("Dataset", "What comes in: volume and laundering by day, and the mix on the test days.")
    cols = st.columns(4)
    if days_ is not None:
        with panel(cols[0], "Transfers by day", "Colour = role in the split"):
            show(style(volume_chart(190), 190, legend=False), "dt_volume")
        with panel(cols[1], "Laundering rate by day", "Share of each day's transfers"):
            show(style(rate_chart(190), 190, legend=False), "dt_rate")
    with panel(cols[2], "Payment format mix", "Test days · grey = transfers, blue = laundering"):
        if seg is None:
            pending()
        else:
            show(style(format_mix_chart(190), 190, legend=False), "dt_formats")
    with panel(cols[3], "Laundering by pattern", "Test days · laundering transfers"):
        if typ is None:
            pending()
        else:
            show(pattern_chart(190), "dt_patterns")

    section("Data quality", "Checks run on the ledger before modelling.")
    with panel(st.container(), "Data checks", f"{n_pass} of {n_checked} pass · information rows describe the data"):
        word = {"pass": ("ok", "Pass"), "warn": ("warn", "Warning"), "info": ("info", "Information")}
        rows = [[str(r.check), num(r.value) if isinstance(r.value, (int, float, np.integer, np.floating)) else str(r.value),
                 word.get(r.status, ("info", str(r.status)))] for r in dq.itertuples()]
        st.markdown(table_html(["Check", "Result", "Status"], rows, status=2, widths=[60, 28, 12]), unsafe_allow_html=True)


# ---------- Insights: what the evidence shows and the decision taken on each finding ----------
def lineage_importance() -> dict | None:
    """Feature importance of each promoted version (mean absolute SHAP on the day it was assessed; v1.0 on the first test day)."""
    if steps is None or "importance" not in steps.columns:
        return None
    after = steps[steps.kind != "Launch"]
    out = {}
    if isinstance(after.iloc[0].live_importance, list):
        out[str(after.iloc[0].compared_with)] = dict(map(tuple, after.iloc[0].live_importance))
    for r in after[after.outcome == "Promoted"].itertuples():
        if isinstance(r.importance, list):
            out[r.version] = dict(map(tuple, r.importance))
    return out or None


def ranks(imp: dict) -> dict:
    return {v: {f: i + 1 for i, f in enumerate(sorted(d, key=d.get, reverse=True))} for v, d in imp.items()}


def importance_heatmap(imp: dict, height: int, moved: int = 10) -> go.Figure:
    """Every feature, in the current model's order; ↑/↓ marks a move of `moved`+ places since the previous version."""
    vers, rk = list(imp), ranks(imp)
    feats = sorted({f for v in vers for f in rk[v]}, key=lambda f: rk[vers[-1]].get(f, 99))
    z = [[imp[v].get(f, np.nan) for v in vers] for f in feats]

    def cell(f, k):
        r = rk[vers[k]].get(f)
        if r is None:
            return ""
        prev = rk[vers[k - 1]].get(f) if k else None
        arrow = (" ↑" if r < prev else " ↓") if prev is not None and abs(r - prev) >= moved else ""
        return f"#{r}{arrow}"
    text = [[cell(f, k) for k in range(len(vers))] for f in feats]
    fig = go.Figure(go.Heatmap(z=z, x=vers, y=[FEATURE_NAMES.get(f, f) for f in feats], text=text, texttemplate="%{text}",
                               textfont=dict(color="#0b0b0b", size=11), colorscale=[[0, "#f3f7fd"], [1, "#5b9be6"]],
                               showscale=False, xgap=2, ygap=2,
                               hovertemplate="%{y} · %{x}<br>mean absolute SHAP %{z:.3f} · rank %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", showgrid=False)
    return style(fig, height, legend=False)


def drift_chart(height: int) -> go.Figure:
    d = vdays.sort_values("date")
    x = [day(v) for v in d.date]
    fig = go.Figure()
    fig.add_bar(x=x, y=d.frozen_psi, name="v1.0 unchanged", marker_color=RULES, customdata=d.frozen_psi_feature,
                hovertemplate="v1.0 unchanged: %{y:.2f} · %{customdata}<extra></extra>")
    fig.add_bar(x=x, y=d.live_psi, name="Live model, retrained daily", marker_color=MODEL,
                customdata=np.stack([d.live_version, d.live_psi_feature], axis=-1),
                hovertemplate="%{customdata[0]}: %{y:.2f} · %{customdata[1]}<extra></extra>")
    fig.add_hline(y=LIMITS["psi"][1], line=dict(color=STATUS["breach"], dash="dash", width=1),
                  annotation_text=f"breach {LIMITS['psi'][1]}", annotation_position="top left", annotation_font_color=INK_2)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Largest feature PSI")
    return style(fig, height, hover="x unified")


def typology_chart(height: int) -> go.Figure:
    t = typ.assign(name=[("No named pattern" if x in ("Not in a named pattern", "UNATTRIBUTED") else typology_name(x))
                         for x in typ.typology]).sort_values("model_recall")
    fig = go.Figure()
    fig.add_bar(y=t.name, x=t.rules_recall, orientation="h", name="Baseline rules", marker_color=RULES,
                hovertemplate="Baseline rules: %{x:.0%}<extra></extra>")
    fig.add_bar(y=t.name, x=t.model_recall, orientation="h", name="Model", marker_color=MODEL, customdata=t.laundering_txns,
                hovertemplate="%{y}: %{x:.0%} of %{customdata} detected<extra></extra>")
    fig.add_vline(x=0.30, line=dict(color=INK_2, dash="dash", width=1), annotation_text="30% criterion",
                  annotation_position="bottom right", annotation_font_color=INK_2)
    fig.update_layout(barmode="group")
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    fig.update_yaxes(showgrid=False)
    return style(fig, height)


def findings() -> list[list]:
    """Every failed validation test and monitoring check outside its limits, with severity, urgency, response and status
    from the decision policy. High first."""
    rows = []
    for it in status_items():
        sev, urgency, _ = RESPONSE.get(it["status"], RESPONSE["warn"])
        status, evidence = mitigation_status(it["key"])
        rows.append([(it["status"], sev), it["name"], it["kind"], it["result"] + evidence, urgency,
                     response_text(it["key"], it.get("facts", {})), status])
    return sorted(rows, key=lambda r: r[0][0] != "breach")


# Analytical insights: what the analysis shows and the recommendation it supports, each following an established
# method. The recommendation rules are written once, like a tuning policy:
MAX_REVIEWS_PER_CASE = 5   # capacity: an extra block of alerts is worth staffing if it needs at most 5 reviews per case
PRIORITY_PRECISION = 0.90  # prioritisation: a band of alerts this precise is worked first
GUIDE_LIFT, GUIDE_SHARE = 3, 0.05  # investigator guidance: red flags 3x+ the base rate, present in 5%+ of laundering
CANDIDATE_RATIO, CANDIDATE_ALERTED = 10, 0.5  # model change candidate: a signal 10x+ the base rate, under half alerted


def capacity_steps() -> pd.DataFrame:
    """For each step up in budget: extra alerts and extra detections over the test days."""
    m = op[op.method == "model"].sort_values("budget_per_day").reset_index(drop=True)
    out = []
    for i_ in range(1, len(m)):
        a_, b_ = m.iloc[i_ - 1], m.iloc[i_]
        da, dc = b_.test_alerts - a_.test_alerts, b_.caught - a_.caught
        out.append(dict(frm=int(a_.budget_per_day), to=int(b_.budget_per_day), extra_alerts=da, extra_caught=dc,
                        share=dc / da if da else 0.0, reviews=da / dc if dc else np.inf,
                        det_from=a_.recall, det_to=b_.recall))
    return pd.DataFrame(out)


def recommended_budget() -> tuple[int, pd.DataFrame]:
    cs = capacity_steps()
    rec = DEFAULT_BUDGET
    for r in cs[cs.frm >= DEFAULT_BUDGET].itertuples():
        if r.reviews > MAX_REVIEWS_PER_CASE:
            break
        rec = r.to
    return rec, cs


def analytical_insights() -> list[list]:
    """Area, insight, recommendation, basis, evidence. Every figure is computed; the recommendation follows the rules
    above."""
    out = []
    n_days = int(kpis.test_days)
    rec, cs = recommended_budget()
    up = cs[cs.frm >= DEFAULT_BUDGET]
    if len(up):
        s1 = up.iloc[0]
        stop = up[up.frm >= rec].iloc[0] if (up.frm >= rec).any() else None
        insight = (f"Below the line: raising capacity from {s1.frm} to {s1.to} alerts a day adds {s1.extra_caught / n_days:.0f} "
                   f"detections a day ({pct(s1.det_from)} to {pct(s1.det_to)} of laundering); the extra alerts are "
                   f"{pct(s1.share)} productive, {s1.reviews:.1f} reviews per extra case")
        insight += (f"; from {stop.frm} to {stop.to} it takes {stop.reviews:.1f}." if stop is not None else ".")
        r_row = op[(op.method == "model") & (op.budget_per_day == rec)].iloc[0]
        decision = (f"Consider {rec} alerts a day if capacity allows: detection {pct(at_budget('model', DEFAULT_BUDGET).recall)} "
                    f"to {pct(r_row.recall)}. Beyond {rec}, each extra case needs more than {MAX_REVIEWS_PER_CASE} reviews."
                    if rec > DEFAULT_BUDGET else
                    f"Hold at {DEFAULT_BUDGET} alerts a day: the next block needs {s1.reviews:.1f} reviews per extra case, "
                    f"above the limit of {MAX_REVIEWS_PER_CASE}.")
        out.append(["Capacity", insight, decision, "Above/below-the-line tuning",
                    "Value of extra capacity"])
    m = op[op.method == "model"].set_index("budget_per_day")
    edges = [b_ for b_ in range(0, DEFAULT_BUDGET + 1, 100) if b_ == 0 or b_ in m.index]
    if len(edges) >= 3:
        bands = []
        for a_, b_ in zip(edges[:-1], edges[1:]):
            ca = m.loc[a_].caught if a_ else 0
            aa = m.loc[a_].test_alerts if a_ else 0
            bands.append((a_, b_, (m.loc[b_].caught - ca) / max(m.loc[b_].test_alerts - aa, 1)))
        parts = [f"{pct(p_)} in the {'first' if k == 0 else ('last' if k == len(bands) - 1 else 'next')} 100"
                 for k, (_, _, p_) in enumerate(bands)]
        top_n = sum(1 for *_, p_ in bands if p_ >= PRIORITY_PRECISION) * 100
        out.append(["Prioritisation", "Share of alerts that are laundering, in score order: " + "; ".join(parts) + " a day.",
                    (f"Work alerts in score order and review the first {top_n} a day first; " if top_n else
                     "Work alerts in score order; ") +
                    f"the last band ({pct(bands[-1][2])}) is the first to defer when capacity is short.",
                    "Risk-based alert prioritisation", "Value of extra capacity"])
    if ind is not None:
        g = ind[(ind.test_lift >= GUIDE_LIFT) & (ind.test_recall >= GUIDE_SHARE)].sort_values("test_lift", ascending=False)
        drivers = ", ".join(sg.sort_values("rank").head(3).label)
        if len(g):
            flags = "; ".join(f"{r.indicator} ({r.test_lift:.0f}x the base rate, in {pct(r.test_recall)} of laundering)"
                              for r in g.itertuples())
            out.append(["Investigation", f"Red flags most associated with laundering on the test days: {flags}. The current "
                        f"model weighs {drivers} most.",
                        f"Investigator guidance: review the {', '.join(g.indicator).lower()} evidence first, and check "
                        f"{drivers} on every alert.", "Typology red-flag indicators", "Red flags by lift"])
    if combos is not None and len(combos):
        top = combos.iloc[-1]
        base = float(kpis.laundering_rate_pct) / 100
        ratio = top.rate / base if base else 0
        out.append(["Model development", f"Transfers with {top.indicators} red flags are {pct(top.rate)} laundering, "
                    f"{ratio:.0f}x the average, yet the model alerts {pct(top.model_alerted)} of them (launch evaluation).",
                    "Candidate for the next model change: add the red-flag count as a feature, assessed as a challenger."
                    if ratio >= CANDIDATE_RATIO and top.model_alerted < CANDIDATE_ALERTED else
                    "No change: the model already reflects the concentration of red flags.",
                    "Champion–challenger", "Red flags by lift"])
    if vdays is not None:
        d = vdays[vdays.live_version != vdays.live_version.iloc[0]]
        if len(d):
            gain, base_ = int((d.live_caught - d.frozen_caught).sum()), int(d.frozen_caught.sum())
            out.append(["Retraining", f"On the days after the first retrain, the live model detected {gain} more laundering "
                        f"transfers than v1.0 left unchanged ({gain / base_:+.0%}, top {int(d.budget.iloc[0])} a day).",
                        "Keep daily retraining as the default, promoted on schedule." if gain > 0 else
                        "Review the retraining schedule: retraining did not improve detection.",
                        "Ongoing monitoring (SR 11-7)", "Feature drift, Data tab"])
    return out


def capacity_chart(height: int) -> go.Figure:
    rec, cs = recommended_budget()
    cs = cs[cs.frm >= 100]
    x = [f"{a_:,}→{b_:,}" for a_, b_ in zip(cs.frm, cs.to)]
    col = [MODEL if (b_ <= rec and a_ >= DEFAULT_BUDGET) else (MODEL_PALE if b_ <= DEFAULT_BUDGET else RULES)
           for a_, b_ in zip(cs.frm, cs.to)]
    fig = go.Figure(go.Bar(x=x, y=cs.share, marker_color=col, customdata=np.stack([cs.reviews, cs.extra_caught], axis=-1),
                           hovertemplate="%{x} a day: %{y:.0%} of the extra alerts are laundering<br>%{customdata[0]:.1f} "
                                         "reviews per extra case<extra></extra>"))
    fig.add_hline(y=1 / MAX_REVIEWS_PER_CASE, line=dict(color=INK_2, dash="dash", width=1),
                  annotation_text=f"limit: {MAX_REVIEWS_PER_CASE} reviews per case", annotation_position="top right",
                  annotation_font_color=INK_2)
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05], title="Extra alerts that are laundering")
    fig.update_xaxes(title="Budget step (alerts a day)", tickangle=-30)
    return style(fig, height, legend=False)


def redflag_chart(height: int) -> go.Figure:
    t = ind[ind.test_lift > 0].sort_values("test_lift")
    guide = (t.test_lift >= GUIDE_LIFT) & (t.test_recall >= GUIDE_SHARE)
    fig = go.Figure(go.Bar(y=t.indicator, x=t.test_lift, orientation="h", marker_color=[MODEL if g_ else RULES for g_ in guide],
                           customdata=t.test_recall, text=[f"{v:.1f}x" for v in t.test_lift], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x:.1f}x the base rate · in %{customdata:.0%} of laundering"
                                                           "<extra></extra>"))
    fig.add_vline(x=1, line=dict(color=INK_2, dash="dash", width=1))
    fig.update_xaxes(type="log", title="Laundering rate when the flag fires, against the base rate (log scale)")
    fig.update_yaxes(showgrid=False)
    return style(fig, height, legend=False)


def insights() -> None:
    rows_a = analytical_insights()
    rows = findings()
    n_high = sum(r[0][1] == "High" for r in rows)
    imp = lineage_importance()
    top = (CURRENT, sg.sort_values("rank").iloc[0].label) if len(sg) else None
    rec, _ = recommended_budget()
    kpi_row([
        dict(label="Recommended capacity", value=f"{rec:,} a day",
             delta=(f"{(at_budget('model', rec).recall - at_budget('model', DEFAULT_BUDGET).recall) * 100:+.0f} pts detection"
                    if rec != DEFAULT_BUDGET else "hold at current"), color="off",
             help=f"Below-the-line analysis: the highest budget where each extra block of alerts needs at most "
                  f"{MAX_REVIEWS_PER_CASE} reviews per extra case."),
        dict(label="Recommendations", value=str(len(rows_a)), help="Findings from the analysis, each with a recommendation."),
        dict(label="Control findings", value=str(len(rows)), delta=f"{n_high} high severity", color="off",
             help="Failed validation tests and monitoring checks outside their limits."),
        dict(label="Top risk driver", value=top[1] if top else "—", delta=f"current model {top[0]}" if top else None, color="off",
             help="The most important feature of the current model, by mean absolute SHAP."),
    ])
    with panel(st.container(), "Insights and recommendations",
               "What the analysis shows and what it recommends · each follows an established method"):
        st.markdown(table_html(["Area", "Insight", "Recommendation", "Basis", "Evidence"], rows_a,
                               widths=[10, 38, 30, 11, 11]), unsafe_allow_html=True)
        st.caption(f"**Recommendation rules**, set in advance like a tuning policy. Capacity (below-the-line productivity): "
                   f"staff an extra block of alerts only if it needs at most "
                   f"{MAX_REVIEWS_PER_CASE} reviews per extra case found. Prioritisation: bands at least "
                   f"{PRIORITY_PRECISION:.0%} laundering are worked first. Investigator guidance: red flags at least "
                   f"{GUIDE_LIFT}x the base rate and present in at least {GUIDE_SHARE:.0%} of laundering. Model change "
                   f"candidate: a signal at least {CANDIDATE_RATIO}x the base rate that the model alerts less than "
                   f"{CANDIDATE_ALERTED:.0%} of the time.")
    a, b = st.columns(2)
    with panel(a, "Value of extra capacity", f"{'Live record' if LIVE_REC else 'Test days'} · share of each extra block of "
               "alerts that is laundering · pale = within the current budget, blue = recommended step"):
        show(capacity_chart(330), "in_capacity")
    with panel(b, "Red flags by lift", "Test days · blue = flags in the investigator guidance"):
        if ind is None:
            pending()
        else:
            show(redflag_chart(330), "in_flags")
    with panel(st.container(), "Control findings and responses",
               "Every failed validation test and monitoring check outside its limits · severity, urgency and response follow "
               "the decision policy below"):
        st.markdown(table_html(["Severity", "Check", "Source", "Result", "Urgency", "Response", "Status"], rows, bold=1,
                               status=(0, 6), widths=[8, 13, 9, 20, 9, 32, 9]), unsafe_allow_html=True)
        st.caption(f"**Decision policy.** The rating sets the urgency. High (a failed test or a breach) is "
                   f"{RESPONSE['breach'][1]}: {RESPONSE['breach'][2]}. Medium (a warning) is {RESPONSE['warn'][1]}: "
                   f"{RESPONSE['warn'][2]}. The check sets the response, from a template per check type filled with the "
                   "finding's own figures. A finding stays open until the data shows the response working.")
    a, b = st.columns([1.2, 1])
    n_rows = len({f for rr in ranks(imp).values() for f in rr}) if imp else 0
    with panel(a, "Feature importance by version", "All features, in the current model's order · shade = mean absolute SHAP · "
               "# = rank · ↑↓ = moved 10+ places since the previous version"):
        if imp:
            show(importance_heatmap(imp, 60 + 21 * n_rows), "in_imp")
        else:
            pending()
    with panel(b, "Detection by laundering pattern", f"{'Live record' if LIVE_REC else 'Test days'} · "
               f"{DEFAULT_BUDGET} alerts per day · criterion 30% per pattern"):
        if typ is None:
            pending()
        else:
            show(typology_chart(max(320, 60 + 21 * n_rows)), "in_typ")


def validation_monitoring() -> None:
    with panel(st.container(), "Threshold decision",
               f"Validation days, v1.0 at launch · F1 is highest at {DEFAULT_BUDGET} alerts per day, set as the default"):
        show(threshold_chart(300), "doc_threshold")
    with panel(st.container(), "Validation tests",
               (f"{N_PASS} of {len(vtests)} passed · run once on v1.0 before launch · criteria are illustrative and would be "
                "agreed with model risk") if vtests is not None else None):
        if vtests is None:
            pending()
        else:
            rows = [[TEST_NAME.get(t.test, t.test), TEST_CAT.get(t.test, ""), TEST_INFO.get(t.test, ""),
                     TEST_METHOD.get(t.test, ""), t.criterion, t.result,
                     ("ok", "Pass") if t.status == "pass" else ("breach", "Fail")]
                    for t in vtests.sort_values("test", key=lambda c: c.map(lambda x: list(TEST_CAT).index(x)
                                                                             if x in TEST_CAT else 99)).itertuples()]
            st.markdown(table_html(["Test", "Category", "Purpose", "Method", "Criterion", "Result", "Outcome"], rows,
                                   status=6, widths=[12, 10, 19, 23, 16, 13, 7]), unsafe_allow_html=True)
    with panel(st.container(), "Monitoring checks",
               f"{N_BREACH} breach, {N_WARN} warnings · run on the {'live record' if LIVE_REC else 'test days'}, as they would "
               "be daily in production · limits are illustrative"):
        order = list(dict.fromkeys(CHECK_CAT.values()))
        rows = [[CHECK_NAME.get(c["check"], c["check"]), CHECK_CAT.get(c["check"], ""), CHECK_DEF.get(c["check"], ""),
                 CHECK_FREQ.get(c["check"], "Daily"), c.get("breakdown", ""), f"{c['value']} · {c['detail']}", c["limits"],
                 (c["status"], STATUS_WORD[c["status"]])]
                for c in sorted(CHECKS, key=lambda c: order.index(CHECK_CAT.get(c["check"], order[-1])))]
        st.markdown(table_html(["Check", "Category", "Definition", "Frequency", "Breakdown", "Value", "Limits", "Status"], rows,
                               status=7, widths=[10, 9, 22, 7, 17, 13, 14, 8]), unsafe_allow_html=True)


# ---------- Alerts: the queue and why each alert fired ----------
def alerts() -> None:
    fm, fr = fp_rate(m_row), fp_rate(r_row)
    kpi_row([
        dict(label="Detected", value=num(m_row.caught), delta=f"{m_row.caught - r_row.caught:+,.0f} vs baseline",
             help=f"Laundering transfers alerted over the test days at {budget:,} alerts per day. Baseline rules: {num(r_row.caught)}."),
        dict(label="Missed", value=num(m_row.missed), delta=f"{m_row.missed - r_row.missed:+,.0f} vs baseline", color="inverse",
             help=f"Laundering transfers not alerted. Baseline rules: {num(r_row.missed)}."),
        dict(label="False positives", value=num(m_row.false_alarms), color="inverse",
             delta=f"{m_row.false_alarms - r_row.false_alarms:+,.0f} vs baseline",
             help=f"Legitimate transfers alerted. Baseline rules: {num(r_row.false_alarms)}."),
        dict(label="Alert precision", value=pct(1 - fm) if not pd.isna(fm) else "—",
             delta=f"{((1 - fm) - (1 - fr)) * 100:+.0f} pts vs baseline" if not (pd.isna(fm) or pd.isna(fr)) else None,
             help="Share of alerts that are laundering."),
    ])
    q = queue.set_index("alert_id")
    ids = list(q.index)
    has_grounds = "grounds" in queue.columns
    a, b = st.columns([2, 1])
    with panel(a, "Alert queue", f"Sample of {len(q)} alerts from the {'live record' if LIVE_REC else 'test days'} · select a row "
               "to review"):
        view = pd.DataFrame({
            "Alert": ids,
            "Time": q.time.to_numpy(),
            **({"Model": q.version.to_numpy()} if "version" in q.columns else {}),
            "Amount": [f"${v:,.0f}" for v in q.amount_usd],
            "Score": q.score.to_numpy(),
            "Red flags": [len(g) for g in q.grounds] if has_grounds else [0] * len(q),
            "Primary driver": q.reason_1.to_numpy(),
            "Outcome": q.outcome.to_numpy(),
        })
        event = st.dataframe(
            view, hide_index=True, height=330, on_select="rerun", selection_mode="single-row", key="queue",
            column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f")},
        )
        try:
            sel = event.selection.rows
        except AttributeError:
            sel = []
        if sel and st.session_state.get("_qsel") != sel[0]:
            st.session_state["_qsel"] = sel[0]
            st.session_state["alert"] = ids[sel[0]]
    with panel(b, "Grounds for suspicion", "Red flags raised for the selected alert"):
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
                st.markdown(f"**Consistent with typologies:** {', '.join(cw)}")
        else:
            items = "".join(f"<li>{escape(str(qa[k])).replace('$', '&#36;')}</li>" for k in ("reason_1", "reason_2", "reason_3") if qa[k])
            st.markdown(f"<ul class='fc-grounds'>{items}</ul>", unsafe_allow_html=True)
        truth = qa["outcome"] + (f" · {qa['typology']}" if qa["typology"] and qa["typology"] != "—" else "")
        st.caption(f"Label (synthetic data): {truth}")
    with panel(st.container(), "Score breakdown", "Contribution of each feature to the selected alert's score (SHAP, log-odds)"):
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
                      annotation_text=f"base value {base:.1f}", annotation_position="top", annotation_font_color=INK_2)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(title=None, gridcolor=GRID)
        show(style(fig, 330, legend=False), "rev_wf")


# ---------- Documentation: versions (control), explainability, how the model works ----------
def documentation() -> None:
    if steps is not None and ADOPTED is not None:
        after = steps[steps.kind != "Launch"]
        n_ad = int((after.decision == "Adopted").sum())
        last = vdays.sort_values("date").iloc[-1] if vdays is not None else None
        kpi_row([
            dict(label="Live version", value=LIVE_VERSION, help=f"{KIND[LIVE.kind][1]}: {LIVE.change}"),
            dict(label="Candidates since launch", value=str(len(after)), delta=f"{n_ad} promoted, {len(after) - n_ad} not promoted", color="off",
                 help=f"{int((after.kind == 'Data refresh').sum())} scheduled retrains and {int((after.kind == 'Model change').sum())} model changes."),
            dict(label="PR-AUC, final test day", value=f"{last.live_pr_auc:.3f}" if last is not None else "—",
                 delta=f"{last.live_pr_auc - last.frozen_pr_auc:+.3f} vs v1.0 unchanged" if last is not None else None,
                 help="Final test day, scored by the model live that morning."),
            dict(label="Launch tests passed", value=f"{int(ADOPTED.tests_passed)}/{int(ADOPTED.tests_total)}",
                 help="Full validation of v1.0 before launch."),
        ])
    section("Version history", "After launch, each test day brings a scheduled retrain of the live model on the latest four days, "
                               "promoted on schedule with its changes recorded, and one model change on the same days, promoted "
                               "only if it meets its criteria against the live model. The live model scores the following day.")
    versions()
    section("Validation and monitoring", "The tests v1.0 passed or failed before launch, and the monitoring checks on the "
                                         + ("live record" if LIVE_REC else "test days") + ", each with its purpose and limits.")
    validation_monitoring()
    section("Explainability", "SHAP values measure each feature's contribution to a transfer's score, in log-odds; for each "
                              "transfer they sum exactly to the model's output.")
    explain_charts()
    section("Model", "How a transfer is scored and becomes an alert, and the model card.")
    how_it_works()
    section("Baseline rules", "A minimal rule set to illustrate how a current monitoring system might operate. It is the "
                              "baseline the model is compared with. Thresholds are tuned on the training days; the rules "
                              "play no part in training the model.")
    rules_table()


# Each rule's description and the model features / ledger fields it reads (see RULE_FAMILIES in the pipeline).
RULE_DOC = {
    "Fan-out": ("Funds dispersed from one account to many new counterparties in a short window.",
                "s_new_payees_24h", "Sender, Receiver, Timestamp"),
    "Fan-in": ("Funds aggregated into one account from many new counterparties in a short window.",
               "r_new_payers_24h", "Sender, Receiver, Timestamp"),
    "Rapid pass-through": ("Funds received and forwarded to a new counterparty shortly after.",
                           "s_secs_since_prev_in, first_pair", "Sender, Receiver, Timestamp"),
    "Large new payee": ("Unusually large first payment to a new counterparty.",
                        "first_pair, log_amount_usd", "Sender, Receiver, Amount, Currency"),
    "Dormant reactivation": ("Inactive account resumes activity with a payment to a new counterparty.",
                             "s_secs_since_prev_out, first_pair", "Sender, Receiver, Timestamp"),
    "Large cross-currency": ("High-value payment involving a currency conversion.",
                             "cross_currency, log_amount_usd", "Amount, Payment currency, Receiving currency"),
}


def rules_table() -> None:
    rank = dict(zip(sg.feature, sg["rank"]))

    def reads(codes: str) -> str:
        return ", ".join(f"{FEATURE_NAMES.get(c, c)} (#{rank[c]})" if c in rank else FEATURE_NAMES.get(c, c)
                         for c in codes.split(", "))

    tuning = load_opt("rule_tuning")
    tried = {}
    if tuning is not None:
        tuning["rule"] = tuning.rule.replace(RULE_RENAME)
        tried = {r: ", ".join(f"{k:g}" for k in g.k) for r, g in tuning.groupby("rule", sort=False)}
    doc = [RULE_DOC.get(r, ("", "", "")) for r in rules.rule]
    with st.container(border=True):
        card_head("Rule definitions and performance",
                  "Threshold: the most precise on the training days that flags at least 1 in 10,000 transfers · "
                  f"# = feature rank in the current model ({CURRENT}) · test figures with all rules active, no alert budget")
        view = pd.DataFrame({
            "Rule": rules.rule, "Description": [d[0] for d in doc], "Condition": rules.scenario,
            "Features": [reads(d[1]) for d in doc], "Fields": [d[2] for d in doc],
            "Thresholds": rules.rule.map(tried).fillna("—"),
            "Precision (train)": rules.train_precision.map(pct), "Volume": rules.test_hits_per_day.map(num),
            "Detected": rules.test_caught.map(num), "Precision (test)": rules.test_precision.map(pct),
            "Status": rules.status,
        })
        tc = st.column_config.TextColumn
        st.dataframe(view, hide_index=True, column_config={
            "Description": tc(width="large"), "Condition": tc(width="large"), "Features": tc(width="large"),
            "Fields": tc(help="Ledger columns the features are built from"),
            "Thresholds": tc(help="Candidate thresholds tested on the training days; the chosen one is in the condition"),
            "Precision (train)": tc(help="Share of the rule's alerts that were laundering, training days"),
            "Volume": tc(help="Alerts per day on the test days"),
            "Detected": tc(help="Laundering transfers flagged on the test days"),
            "Status": tc(help="Keep at a 2%+ test hit rate, tune at 0.5-2%, else a candidate to retire (illustrative)")})


def how_it_works() -> None:
    n_feat = int(ADOPTED.features) if ADOPTED is not None else len(sg)
    trees = f" · {int(ADOPTED.trees)} trees" if ADOPTED is not None and pd.notna(ADOPTED.get("trees")) else ""
    model_type = CARD.get("Model type", "LightGBM")
    flow = [
        ("Ledger", "Sender, receiver, amount, time"),
        ("Features", f"{n_feat} features: transaction, velocity, network"),
        ("Model", f"{model_type}{trees}"),
        ("Score", "Laundering probability per transfer"),
        ("Threshold", f"Set for {DEFAULT_BUDGET} alerts per day"),
        ("Explain", "SHAP and red flags per alert"),
        ("Monitor", f"{len(CHECKS)} monitoring checks"),
        ("Document", f"{len(steps)} versions logged" if steps is not None else "Version log"),
    ]
    with st.container(border=True):
        html = "<div class='a'>→</div>".join(
            f"<div class='s'><div class='k'>{i + 1}</div><div class='n'>{escape(n)}</div><div class='t'>{escape(v)}</div></div>"
            for i, (n, v) in enumerate(flow))
        st.markdown(f"<div class='fc-flow'>{html}</div>", unsafe_allow_html=True)
    with st.expander("Model card"):
        cols = st.columns(2)
        for i, r in enumerate(card.itertuples()):
            cols[i % 2].markdown(f"**{r.field}**  \n{md_safe(r.value)}")


def explain_charts() -> None:
    a, b = st.columns(2)
    with panel(a, "Feature importance", f"{'Current model ' if LIVE_REC else ''}{CURRENT} · mean absolute SHAP over 20,000 "
               "transfers · colour = feature group"):
        show(shap_bars(12, 420), "exp_bars")
    with panel(b, "SHAP summary", f"{CURRENT} · one dot per transfer · darker = higher feature value"):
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
        show(style(fig, 420, legend=False), "mod_swarm")


def story_strip() -> None:
    cards = []
    for r in steps.itertuples():
        adopted = r.decision == "Adopted"
        colour = STATUS["ok"] if adopted else RULES
        what = f"Retrained on {period(r.trained_on)}" if r.kind == "Data refresh" else str(r.change).split(": ", 1)[-1]
        score = (f"validation {r.pr_auc:.3f}" if r.kind == "Launch" else f"{r.pr_auc:.3f} vs {r.live_pr_auc:.3f}")
        cards.append(
            f"<div class='s' style='border-left:4px solid {colour}'><div class='k'>{escape(day(r.date, False))} · "
            f"{escape(KIND[r.kind][1])}</div><div class='n'>{escape(r.version)}</div><div class='t'>{escape(what)}</div>"
            f"<div class='v'>{escape(score)}</div><div class='t' style='color:{colour}; font-weight:600'>{escape(r.outcome)}</div></div>")
    with st.container(border=True):
        card_head("Version timeline", "One card per version: date, change, PR-AUC against the comparison model, and outcome")
        st.markdown(f"<div class='fc-flow'>{'<div class=a>→</div>'.join(cards)}</div>", unsafe_allow_html=True)


def versions() -> None:
    if steps is None:
        pending()
        return
    story_strip()
    a, b, c3 = st.columns(3)
    with panel(a, "Criterion 1: PR-AUC on the day", "Model changes must reach the comparison model (dash) within their allowance; "
               "retrains are promoted on schedule · ● retrain ◆ model change · blue = promoted"):
        show(progression_chart("pr_auc", 280), "ver_auc")
    with panel(b, "Criterion 2: feature drift", "Largest feature PSI on the day against the model's training days · a model change "
               "must not exceed the comparison model (dash) unless it stays below the breach line"):
        show(progression_chart("psi", 280), "ver_psi")
    with panel(c3, "Benefit of model updates", "Each test day: the model live that morning against v1.0 left unchanged"):
        if vdays is None:
            pending()
        else:
            d = vdays.sort_values("date")
            x = [day(v) for v in d.date]
            top = int(d.budget.iloc[0])
            fig = go.Figure()
            fig.add_bar(x=x, y=d.frozen_pr_auc, name="v1.0 unchanged", marker_color=RULES,
                        customdata=np.stack([d.frozen_caught, d.laundering], axis=-1),
                        hovertemplate=f"v1.0: %{{y:.3f}} · %{{customdata[0]}} of %{{customdata[1]}} detected in the top {top}<extra></extra>")
            fig.add_bar(x=x, y=d.live_pr_auc, name="Live model", marker_color=MODEL,
                        text=[f"{v:.2f}<br>{ver}" for v, ver in zip(d.live_pr_auc, d.live_version)], textposition="outside",
                        cliponaxis=False, customdata=np.stack([d.live_caught, d.laundering, d.live_version], axis=-1),
                        hovertemplate=f"%{{customdata[2]}}: %{{y:.3f}} · %{{customdata[0]}} of %{{customdata[1]}} detected in the top {top}<extra></extra>")
            fig.update_layout(barmode="group")
            fig.update_yaxes(range=[0, max(d.live_pr_auc.max(), d.frozen_pr_auc.max()) * 1.35])
            show(style(fig, 280, hover="x unified"), "ver_outcome")
    with st.container(border=True):
        card_head("Version log", "All versions in order, with training data and comparison model")
        view = pd.DataFrame({
            "Date": [day(v) for v in steps.date], "Type": [KIND[k][1] for k in steps.kind], "Version": steps.version,
            "Change": steps.change, "Trained on": [period(v) for v in steps.trained_on],
            "Compared with": steps.compared_with.fillna("—"),
            "PR-AUC": [f"{p_:.3f}" + (f" vs {q_:.3f}" if pd.notna(q_) else " (validation)") for p_, q_ in zip(steps.pr_auc, steps.live_pr_auc)],
            "Max PSI": [f"{p_:.2f} vs {q_:.2f}" if pd.notna(p_) else "—" for p_, q_ in zip(steps.psi, steps.live_psi)],
            "Outcome": steps.outcome,
        })
        st.dataframe(view, hide_index=True, column_config={"Change": st.column_config.TextColumn(width="large")})
    with st.container(border=True):
        card_head("Version detail", "Select a version to see what changed, the rationale, the outcome and the supporting evidence")
        by_v = steps.set_index("version")
        ver = st.selectbox("Version", list(steps.version)[::-1], key="step", label_visibility="collapsed",
                           format_func=lambda v_: f"{v_} · {KIND[by_v.loc[v_, 'kind']][1]} · {day(by_v.loc[v_, 'date'])} · {by_v.loc[v_, 'outcome']}")
        rr = by_v.loc[ver]
        l, r = st.columns([1.5, 1])
        with l:
            colour = STATUS["ok"] if rr["decision"] == "Adopted" else STATUS["breach"]
            st.markdown(
                f"<div class='fc-chk' style='border-color:{colour}; margin-bottom:8px'>"
                f"<div class='n'>{escape(ver)} · {escape(rr['kind'])} · <span style='color:{colour}'>{escape(rr['outcome'])}</span></div>"
                f"<div class='note'><b>Change</b> {escape(rr['change'])}<br><b>Rationale</b> {escape(rr['reason'])}"
                f"<br><b>Trained on</b> {escape(period(rr['trained_on']))}"
                f"<br><b>Outcome</b> {escape(rr['decision_note'])}</div></div>", unsafe_allow_html=True)
            pv = by_v.loc[rr["compared_with"]] if pd.notna(rr["compared_with"]) else None
            changes = []
            if pv is None:
                changes.append(("Initial version", f"{rr['model']}, {len(rr['feature_list'] or [])} features"))
            else:
                if rr["trained_on"] != pv["trained_on"]:
                    changes.append(("Data", f"{period(pv['trained_on'])} → {period(rr['trained_on'])}"))
                if rr["model"] != pv["model"]:
                    changes.append(("Model", f"{pv['model']} → {rr['model']}"))
                else:
                    p0, p1 = pv["params"] or {}, rr["params"] or {}
                    for k in sorted(set(p0) | set(p1)):
                        if p0.get(k) != p1.get(k):
                            changes.append(("Parameter", f"{k} {p0.get(k, '—')} → {p1.get(k, '—')}"))
                    if pd.notna(rr["trees"]) and rr["trees"] != pv["trees"]:
                        changes.append(("Trees", f"{pv['trees']:.0f} → {rr['trees']:.0f}"))
                f0, f1 = set(pv["feature_list"] or []), set(rr["feature_list"] or [])
                if f1 - f0:
                    changes.append(("Added", ", ".join(FEATURE_NAMES.get(f, f) for f in sorted(f1 - f0))))
                if f0 - f1:
                    changes.append(("Removed", ", ".join(FEATURE_NAMES.get(f, f) for f in sorted(f0 - f1))))
                if pd.notna(rr["live_pr_auc"]):
                    changes.append(("Performance", f"PR-AUC on {day(rr['date'], False)} {rr['live_pr_auc']:.3f} → {rr['pr_auc']:.3f}"))
                if pd.notna(rr["psi"]):
                    changes.append(("Drift", f"max feature PSI {rr['live_psi']:.2f} → {rr['psi']:.2f}"))
                sh = rr.get("shifts")
                changes += [("Importance", x_) for x_ in (sh if isinstance(sh, list) else [])]
            if changes:
                st.markdown("**What changed**" + (f" vs {rr['compared_with']}" if pv is not None else ""))
                st.markdown("<ul class='fc-grounds'>" + "".join(
                    f"<li><span class='i'>{escape(k)}</span>{escape(str(v))}</li>" for k, v in changes) + "</ul>",
                    unsafe_allow_html=True)
            if rr["kind"] == "Launch" and vtests is not None:
                rows = [[TEST_NAME.get(t.test, t.test), t.criterion, t.result,
                         ("ok", "Pass") if t.status == "pass" else ("breach", "Fail")] for t in vtests.itertuples()]
                st.markdown("**Launch validation**")
                st.markdown(table_html(["Test", "Criterion", "Result", "Outcome"], rows, status=3, widths=[26, 40, 22, 12]),
                            unsafe_allow_html=True)
        with r:
            srch = rr["search"]
            if isinstance(srch, list) and srch:
                d = pd.DataFrame(srch)
                d["setting"] = [f"lr {a_:g} · {b_} leaves · min {c_}" for a_, b_, c_ in
                                zip(d.learning_rate, d.max_leaf_nodes, d.min_samples_leaf)]
                st.markdown("**Parameter search** (PR-AUC on the final training day)")
                fig = go.Figure(go.Bar(
                    y=d.setting, x=d.valid_pr_auc, orientation="h",
                    marker_color=[MODEL if c_ else MODEL_PALE for c_ in d.chosen],
                    text=[f"{v:.3f}" + (" chosen" if c_ else "") for v, c_ in zip(d.valid_pr_auc, d.chosen)],
                    textposition="outside", cliponaxis=False, customdata=d.trees,
                    hovertemplate="%{y}<br>%{x:.3f} with %{customdata} trees<extra></extra>"))
                fig.update_yaxes(autorange="reversed", showgrid=False)
                fig.update_xaxes(range=[0, d.valid_pr_auc.max() * 1.3], showticklabels=False)
                show(style(fig, 230, legend=False), f"ver_search_{ver}")
            imp, ref = rr.get("importance"), rr.get("live_importance")
            if isinstance(imp, list) and isinstance(ref, list) and imp:
                cur, old = dict(map(tuple, imp)), dict(map(tuple, ref))
                feats = [f for f, _ in imp[:8]]
                lab = [FEATURE_NAMES.get(f, f) for f in feats]
                st.markdown(f"**Feature importance** vs {rr['compared_with']} (mean absolute contribution, {day(rr['date'], False)})")
                fig = go.Figure()
                fig.add_bar(y=lab, x=[old.get(f, 0.0) for f in feats], orientation="h", name=str(rr["compared_with"]),
                            marker_color=RULES, hovertemplate="%{y}: %{x:.3f}<extra></extra>")
                fig.add_bar(y=lab, x=[cur[f] for f in feats], orientation="h", name=ver, marker_color=MODEL,
                            hovertemplate="%{y}: %{x:.3f}<extra></extra>")
                fig.update_layout(barmode="group")
                fig.update_yaxes(autorange="reversed", showgrid=False)
                show(style(fig, 280), f"ver_imp_{ver}")
            rid = str(rr["report"])
            path = REPORTS / f"{rid}.md"
            if path.exists():
                text = path.read_text()
                what = "validation report" if rr["kind"] == "Launch" else "timeline report"
                st.download_button(f"Download {what} (.md)", text, file_name=f"{rid}.md", mime="text/markdown")
                with st.expander(f"Read the {what}"):
                    st.markdown(md_safe(text))
            else:
                st.caption("Report file not found.")


# ---------- layout ----------
view = st.segmented_control("View", VIEWS, key="view", on_change=keep, args=("view",), label_visibility="collapsed")
if view in ("Overview", "Data", "Insights", "Alerts"):
    st.caption(f"Live record {period(kpis.test_period)}: {LIVE_SEQ} · current model {CURRENT} · {budget:,} alerts a day"
               if LIVE_REC else f"Results for v1.0 at launch · test period {period(kpis.test_period)} · {budget:,} alerts a day")
{"Introduction": introduction, "Overview": overview, "Data": data_tab, "Insights": insights, "Alerts": alerts,
 "Documentation": documentation}[view]()
