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
roc = load_opt("roc_curve")           # ROC of the launch model on validation and test
sweep = load_opt("threshold_sweep")   # alerts, detection and precision at each probability threshold
fbatch = load_opt("feature_batches")  # each feature's distribution per batch (one day)
fbpsi = load_opt("feature_batch_psi") # drift of each batch against the previous batch
fbbins = load_opt("feature_batch_bins")  # each batch's share in the previous batch's deciles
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


def at_hist(budget: int) -> pd.Series:
    """Simulated historical baseline: v1.0, the best model trained before the period, left unchanged."""
    return op_launch[(op_launch.method == "model") & (op_launch.budget_per_day == budget)].iloc[0]


INDUSTRY_DEFAULT = 30   # simulated industry baseline: detection rate (%) at the same alert volume, set by the user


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
    series = [(op[op.method == "model"], "Model" + (" (live record)" if LIVE_REC else ""), MODEL),
              (op_launch[op_launch.method == "model"], "Historical baseline (v1.0 unchanged)", RULES)]
    for s, name, color in series:
        s = s.sort_values("budget_per_day")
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
    if metric == "recall":
        ind = st.session_state.get("industry_det", INDUSTRY_DEFAULT) / 100
        fig.add_hline(y=ind, line=dict(color="#eb6834", dash="dot", width=1.5),
                      annotation_text=f"industry baseline {ind:.0%}", annotation_position="bottom right",
                      annotation_font_color="#eb6834")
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
    _m, _r = at_budget("model", budget), at_hist(budget)
    st.caption("Alerts investigators can review per day.\n"
               + ("- Each live model's score cut-off is set on the days it was last assessed on (validation for v1.0, then "
                  "each retrain's assessment day) so that it yields this many alerts a day there.\n"
                  "- The cut-off is applied unchanged to the next day. At this budget the live models raise "
                  if LIVE_REC else
                  "- A score cut-off is set on the validation days so that it yields this many alerts a day.\n"
                  "- The same cut-off is applied unchanged to the test days. At this budget the model raises ") +
               f"{num(_m.test_alerts_per_day)} alerts a day and v1.0 unchanged {num(_r.test_alerts_per_day)}.\n"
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
             "**Baselines** simulated industry (user input) and historical (v1.0 unchanged)",
             "**Explainability** SHAP (TreeExplainer)"]
    st.caption("  \n".join(spec))

m_row, r_row, h_row = at_budget("model", budget), at_budget("rules", budget), at_hist(budget)
st.session_state.setdefault("industry_det", INDUSTRY_DEFAULT)

# ---------- header ----------
st.markdown("## Transaction Monitoring")


VIEWS = ["Introduction", "Model Details", "Data", "Model Tuning", "Alerts", "Documentation"]
st.session_state.setdefault("view_prev", VIEWS[0])
st.session_state.setdefault("view", st.session_state.view_prev)
if st.session_state.view not in VIEWS:   # a session opened before the tabs were renamed
    st.session_state.update(view=VIEWS[0], view_prev=VIEWS[0])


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
    fa, fa_r = m_row.false_alarms, h_row.false_alarms
    cells = [
        ("Detected", "ok", m_row.caught, m_row.recall, h_row.caught),
        ("Missed", "err", m_row.missed, m_row.missed / N_LAUND, h_row.missed),
        ("False positive", "err", fa, fa / N_NORMAL, fa_r),
        ("Cleared", "ok", N_NORMAL - fa, (N_NORMAL - fa) / N_NORMAL, N_NORMAL - fa_r),
    ]

    def fmt(v) -> str:
        return num(v) if v < 100_000 else short(v)

    def cell(label, cls, value, share, base) -> str:
        return (f"<div class='c {cls}'><div class='n'>{label}</div><div class='v'>{fmt(value)}</div>"
                f"<div class='l'>{pct(share)} of row</div><div class='r'>Historical {fmt(base)}</div></div>")

    st.markdown(
        "<div class='fc-grid fc-cm'><div></div><div class='h'>Alerted</div><div class='h'>Not alerted</div>"
        f"<div class='rh'>Laundering</div>{cell(*cells[0])}{cell(*cells[1])}"
        f"<div class='rh'>Legitimate</div>{cell(*cells[2])}{cell(*cells[3])}</div>",
        unsafe_allow_html=True,
    )


TEST_NAME = {"Beats current rules": "Outperforms rules benchmark"}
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


# ---------- Introduction: the dataset, the approach, and how the sample data simulates production ----------
TAB_SUMMARY = {
    "Model Details": "Results of the live model against a simulated industry baseline and a historical baseline, the key "
                     "risk drivers, the version history and the validation status.",
    "Data": "Feature distributions by batch and drift between batches, how each feature is engineered, the dataset, and "
            "the data-quality checks with the action taken on each.",
    "Model Tuning": "The ROC curve and the alert volume at each probability threshold, how the threshold was chosen, the "
                    "score distribution by batch, and the parameters that affect the model and the alert volume.",
    "Alerts": "Every alert of the live record, filterable by payment format, red flag, outcome and feature; for the "
              "selected alert, its grounds for suspicion and SHAP breakdown.",
    "Documentation": "Version history, validation tests, monitoring checks and control findings, explainability "
                     "(SHAP, information value, weight of evidence), the model card and the rules benchmark.",
}
SPLIT_USE = {"Burn-in": "Feature history only", "Train": "Model fitting", "Validation": "Threshold and tree count",
             "Test": "All reported results"}
RAW_FIELDS = [
    ("Timestamp", "Date and time of the transfer, to the minute"),
    ("From bank, From account", "Sender's bank and account"),
    ("To bank, To account", "Receiver's bank and account"),
    ("Amount paid, Payment currency", "Amount and currency sent"),
    ("Amount received, Receiving currency", "Amount and currency received"),
    ("Payment format", "ACH, wire, cheque, credit card, cash, Bitcoin or reinvestment"),
    ("Is Laundering", "Label: 1 if the transfer is part of a simulated laundering operation"),
]


def dq_value(prefix: str):
    r = dq[dq.check.astype(str).str.startswith(prefix)]
    return r.value.iloc[0] if len(r) else None


def introduction() -> None:
    section("Purpose", "A transaction-monitoring model for anti-money laundering. It ranks each day's transfers so "
                       "investigators review the most likely laundering first, within a fixed daily alert budget.")
    n_rows = int(days_.transactions.sum()) if days_ is not None else 0
    n_laund = int(days_.laundering.sum()) if days_ is not None else 0
    rate = n_laund / n_rows if n_rows else 0
    a, b = st.columns(2)
    with panel(a, "Dataset", "IBM Transactions for Anti Money Laundering, HI-Small: simulated multi-bank transfers "
                             "(Altman et al., NeurIPS 2023)"):
        st.markdown(
            "- **Source**: a simulated financial world in which some agents launder money through known patterns "
            "(fan-out, fan-in, cycles and others); every transfer is labelled.\n"
            + (f"- **Size**: {n_rows:,} transfers over {len(days_)} days ({period(f'{days_.date.min()} to {days_.date.max()}')}), "
               f"of which {n_laund:,} are laundering: {pct(rate)}, about 1 in {1 / rate:,.0f}.\n" if n_rows else "")
            + "- **Label**: Is Laundering. Synthetic ground truth; in a bank, labels come from investigations and suspicious "
            "matter reports, arrive late and cover only reviewed activity.\n"
            "- **Fields**: each row is one transfer between two accounts:")
        st.markdown(table_html(["Field", "Meaning"], [list(r) for r in RAW_FIELDS], widths=[38, 62]), unsafe_allow_html=True)
        n_grp = fiv.group.value_counts().to_dict() if fiv is not None and "group" in fiv.columns else {}
        n_feat = sum(n_grp.values()) if n_grp else 33
        st.markdown(
            f"- **Model inputs**: the fields are turned into {n_feat} engineered features per transfer, in three groups:\n"
            f"    - **Transaction** ({n_grp.get('Transaction', 8)}): the transfer itself: amount in USD, payment format, "
            "the two currencies, currency conversion, same bank, self-transfer and hour of day.\n"
            f"    - **Velocity** ({n_grp.get('Velocity', 15)}): recent activity of the sender and receiver: payments and "
            "values over the last hour, the last 24 hours and all history, time since previous activity, and the amount "
            "against the sender's usual.\n"
            f"    - **Network** ({n_grp.get('Graph', 10)}): the accounts' counterparties: first payment between the pair, "
            "distinct and new counterparties, pass-through ratios and PageRank centrality.\n"
            "- Each feature's definition is in the feature catalogue on the Data tab.")
    with panel(b, "Observations", "What stands out in the data, and how the approach handles it"):
        lines = [f"- **Severe class imbalance**: {pct(rate)} of transfers are laundering. Accuracy is uninformative, so the "
                 "model is judged by PR-AUC and by detection and precision at a fixed alert budget; no resampling is "
                 "needed because the budget, not a probability, sets the cut-off."]
        miss = dq_value("Rows with a missing field")
        if miss is not None:
            lines.append(f"- **No missing fields**: {num(miss)} rows with a missing field. Missing values appear only in "
                         "engineered features, when an account has no history yet, and the model handles them natively.")
        dup = dq_value("Exact duplicate rows")
        if dup is not None:
            lines.append(f"- **Duplicates**: {num(dup)} exact duplicate rows out of {n_rows:,}; kept, too few to affect results.")
        if seg is not None:
            pf = seg[seg.dimension == "Payment format"]
            ach = pf[pf.segment == "ACH"]
            if len(ach):
                lines.append(f"- **Laundering concentrated in one payment format**: {pct(ach.laundering.iloc[0] / pf.laundering.sum())} "
                             "of test laundering is paid by ACH, a quirk of the simulator and a shortcut risk; the model is "
                             "tested without payment format.")
        if typ is not None:
            u = typ[typ.typology.isin(["Not in a named pattern", "UNATTRIBUTED"])]
            if len(u):
                lines.append(f"- **Laundering outside the named patterns**: {pct(u.laundering_txns.iloc[0] / typ.laundering_txns.sum())} "
                             "of test laundering belongs to no pattern in the patterns file; it is the hardest to detect.")
        tail = dq_value("Days after")
        if tail is not None:
            lines.append(f"- **Trailing days removed**: the days after the last full day hold only the ends of laundering "
                         f"patterns and no normal traffic ({tail}).")
        if days_ is not None:
            lines.append(f"- **Uneven daily volume**: from {short(days_.transactions.min())} to {short(days_.transactions.max())} "
                         "transfers a day, so batches differ in size.")
        cur = dq_value("Currencies converted")
        if cur is not None:
            lines.append(f"- **{num(cur)} currencies**: every amount is converted to USD.")
        st.markdown("\n".join(lines))

    a, b = st.columns(2)
    with panel(a, "Feature engineering approach", "Summary; each technique is detailed on the Data tab"):
        st.markdown(
            "- **Normalisation**: amounts converted to USD at the median rate implied by the ledger's own payments between "
            "USD and each currency, then log-transformed, since amounts span several orders of magnitude.\n"
            "- **Categorical encoding**: payment format and the two currencies are kept as categories and split natively by "
            "the gradient-boosting model; categories are fixed on the training days and unseen ones treated as missing. No "
            "one-hot or target encoding (the logistic-regression challenger uses one-hot).\n"
            "- **Aggregation over time windows**: per-account counts and values over the last hour, the last 24 hours and "
            "all history.\n"
            "- **Recency and ratios**: time since previous activity, payments out per payment in, and the amount against the "
            "account's average.\n"
            "- **Relationship and network features**: first payment between two accounts, distinct and new counterparties, "
            "and PageRank on the transfer network.\n"
            "- **No scaling or binning for the model**: tree splits do not depend on scale; binning is used only to analyse "
            "features (weight of evidence, PSI).\n"
            "- **Grouping**: all 33 features kept; highly correlated pairs are listed as candidates to combine at the next "
            "model change.\n"
            "- **Leakage control**: every feature uses only transfers before the one being scored.")
    with panel(b, "From sample data to production", "How the ten days simulate a production cycle"):
        if days_ is not None:
            cards = []
            for role, g in days_.groupby("role", sort=False):
                span = period(f"{g.date.min()} to {g.date.max()}") if len(g) > 1 else day(g.date.iloc[0], False)
                cards.append(f"<div class='s'><div class='k'>{escape(role)}</div><div class='n'>{escape(span)}</div>"
                             f"<div class='t'>{escape(SPLIT_USE.get(role, ''))}</div></div>")
            st.markdown(f"<div class='fc-flow'>{'<div class=a>→</div>'.join(cards)}</div>", unsafe_allow_html=True)
        st.markdown(
            "- **Time-ordered split**: no random split; each stage follows the previous one in time, as in production.\n"
            "- **Batches**: each day is one batch of simulated historical data. In production a batch would be a week or a "
            "month; the same process applies.\n"
            "- **Training window**: each retrain uses the latest four batches, a sliding window: the newest batch is added "
            "and the oldest dropped. The model follows recent behaviour at a constant training cost. An expanding window "
            "(old and new batches together) is the alternative; it was not chosen because features that count from the "
            "start of the data drift as history grows.\n"
            "- **Cadence**: after launch, the model is retrained on every batch, assessed on the next batch before it goes "
            "live (walk-forward), and one design change is assessed per batch.\n"
            "- **Labels**: assumed known before the next batch. In production, investigation outcomes take weeks, so the "
            "training window would lag by that delay.")

    for c_, (name, text) in zip(st.columns(len(TAB_SUMMARY)), TAB_SUMMARY.items()):
        with panel(c_, name, text, (name, f"intro_{name.lower().replace(' ', '_')}", "Open →")):
            pass


# ---------- Model Details: results against the two baselines, drivers, versions and the validation status ----------
CRITICAL_TESTS = {"Out-of-time performance", "Beats current rules", "Sampling uncertainty", "No leakage",
                  "Daily stability", "Within capacity"}
CONDITION = {"Calibration": "scores used for ranking only", "Typology coverage": "compensating control for unnamed patterns"}


def status_verdict() -> tuple[str, str, str]:
    """Passed: every test passed and no monitoring breach. Passed with conditions: only non-critical tests failed, or a
    monitoring limit is breached, each with an action. Failed: a critical test failed."""
    failed = list(vtests[vtests.status == "fail"].test) if vtests is not None else []
    breaches = [c_ for c_ in CHECKS if c_["status"] == "breach"]
    if any(t in CRITICAL_TESTS for t in failed):
        return "breach", "Failed", "A critical validation test failed"
    if failed or breaches:
        return "warn", "Passed with conditions", f"{len(failed)} non-critical test{'s' if len(failed) != 1 else ''} failed, " \
                                                  f"{len(breaches)} monitoring breach{'es' if len(breaches) != 1 else ''}, each with an action"
    return "ok", "Passed", "Every validation test passed and every monitoring check is within limits"


def status_html() -> str:
    key, word, why = status_verdict()
    rows = []
    if vtests is not None:
        for t in vtests.itertuples():
            ok = t.status == "pass"
            tail = "" if ok else f" · condition: {CONDITION.get(t.test, 'remediation required')}"
            rows.append(("ok" if ok else "breach", f"{TEST_NAME.get(t.test, t.test)}{tail}"))
    for c_ in CHECKS:
        if c_["status"] != "ok":
            rows.append((c_["status"], f"{CHECK_NAME.get(c_['check'], c_['check'])}: {STATUS_WORD[c_['status']].lower()}"))
    items = "".join(f"<div style='font-size:0.8rem; padding:1px 0'><span style='color:{STATUS[k_]}; font-weight:700'>"
                    f"{ICON[k_]}</span> {escape(t_)}</div>" for k_, t_ in rows)
    return (f"<div style='border-left:4px solid {STATUS[key]}; background:{STATUS_TINT[key]}; border-radius:6px; "
            f"padding:8px 12px; margin-bottom:8px'><div style='font-weight:700; color:{STATUS[key]}'>{escape(word)}</div>"
            f"<div style='font-size:0.8rem; color:#52514e'>{escape(why)}</div></div>"
            f"<div style='height:270px; overflow-y:auto'>{items}</div>")


def model_details() -> None:
    ind = st.session_state.get("industry_det", INDUSTRY_DEFAULT) / 100
    pm, ph = 1 - fp_rate(m_row), 1 - fp_rate(h_row)
    kpi_row([
        dict(label="Detection rate", value=pct(m_row.recall), delta=f"{(m_row.recall - h_row.recall) * 100:+.0f} pts vs historical",
             help=f"Share of laundering transfers alerted at {budget:,} alerts a day. Historical baseline: {pct(h_row.recall)}."),
        dict(label="Alert precision", value=pct(pm), delta=f"{(pm - ph) * 100:+.0f} pts vs historical",
             help=f"Share of alerts that are laundering. Historical baseline: {pct(ph)}."),
        dict(label="PR-AUC", value=f"{kpis.model_pr_auc:.3f}",
             delta=f"{kpis.model_pr_auc - kpis_launch.model_pr_auc:+.3f} vs historical",
             help=f"Ranking quality across all alert budgets (1 = perfect). Historical baseline {kpis_launch.model_pr_auc:.3f}; "
                  f"random ranking {kpis.baseline_pr_auc:.4f}."),
        dict(label="Against industry baseline", value=f"{(m_row.recall - ind) * 100:+.0f} pts",
             delta=f"detection vs {ind:.0%}", color="off",
             help="Detection rate against the simulated industry baseline set below."),
    ])
    with panel(st.container(), "Baselines", "What the model is compared with"):
        c1, c2 = st.columns([4, 1])
        c1.markdown(
            "- **Simulated industry baseline**: the detection rate a typical rules-based monitoring system achieves at the "
            "same alert volume. Published figures vary by institution, so it is an input; the default is 30%.\n"
            "- **Simulated historical baseline**: the best model trained before the current period, v1.0 at launch, scored on "
            "the same days at the same budget without any retraining. It shows what monitoring would have achieved without "
            "the updates since launch.\n"
            "- A rules benchmark (six scenarios) is documented on the Documentation tab.")
        c2.number_input("Industry detection rate (%)", min_value=1, max_value=100, step=1, key="industry_det")
    a, b = st.columns([1.3, 1])
    with panel(a, "Detection rate by budget", f"{'Live record' if LIVE_REC else 'Test days'} · dashed line = selected budget · "
               "dotted line = industry baseline", ("Model Tuning", "performance")):
        show(budget_chart("recall", budget, 320), "ov_recall")
    with panel(b, "Alert outcomes", "Test days combined · blue = correct outcome · historical baseline below each count",
               ("Alerts", "alerts")):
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
    with panel(c3, "Status", "Validation tests and monitoring exceptions", ("Documentation", "status")):
        st.markdown(status_html(), unsafe_allow_html=True)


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


FE_TECHNIQUES = [
    ["Currency normalisation", "Amounts and 24-hour values", "Converted to USD at the median rate implied by the ledger's own "
     "payments between USD and each currency", "One scale across all currencies"],
    ["Log transform", "Amount and 24-hour values (3)", "log10(1 + amount in USD)", "Amounts span several orders of magnitude"],
    ["Categorical encoding", "Payment format, payment and receiving currency (3)", "Native categorical splits in gradient "
     "boosting; categories fixed on the training days, unseen ones treated as missing; one-hot for the logistic-regression "
     "challenger", "No expansion into many columns and no target leakage"],
    ["Flags from the transfer", "Currency conversion, same bank, self-transfer, hour (4)", "Direct comparisons of the "
     "transfer's own fields", "Signals available at payment time"],
    ["Time-window aggregation", "Counts and values per account (12)", "Payments in and out over the last hour, the last 24 "
     "hours and all history, from earlier transfers only", "Bursts and build-up of activity"],
    ["Recency", "Time since previous activity (3)", "Seconds since the account's previous payment or receipt",
     "Dormancy and rapid pass-through"],
    ["Ratios", "Pass-through and unusual amounts (3)", "Payments out per payment in; amount against the account's average "
     "payment", "Accounts used only to move money on"],
    ["Relationship features", "Counterparties (5)", "First payment between two accounts; distinct and new payees and "
     "payers", "New counterparties, fan-in and fan-out"],
    ["Network features", "PageRank of sender and receiver (2)", "PageRank on the transfer network built from history before "
     "the period judged", "Central accounts in laundering networks"],
    ["Missing values", "History-based features", "Left missing when an account has no history; handled natively by the "
     "model", "Missing history is itself informative"],
    ["Scaling and binning", "None for the model", "Tree splits do not depend on scale; deciles are used only for weight of "
     "evidence and PSI", "Keeps full resolution"],
    ["Grouping and selection", "All 33 features", "All kept; correlation reviewed, pairs at 0.8 or more listed as "
     "candidates to combine", "Trees tolerate correlated inputs; combination deferred to a model change"],
    ["Leakage control", "All features", "Only transfers before the one scored; network from earlier history; validation "
     "and test never used for fitting", "Honest out-of-time results"],
]
DQ_ACTION = [  # check prefix, action taken
    ("Rows loaded", "Information"), ("Rows with a missing field", "None needed"),
    ("Exact duplicate rows", "Kept: too few to affect results"), ("Non-positive amounts", "None needed"),
    ("Pattern-file transactions matched", "None needed: every pattern transfer found in the ledger"),
    ("Days after", "Removed from all modelling and evaluation"), ("Laundering rate", "Information"),
    ("Test receivers not seen", "Handled: network features are missing for them and the model treats that natively"),
    ("Currencies converted", "Converted at rates taken from the ledger"),
]
BATCH_NOTE = "One batch is one day of transfers, the unit the model is retrained on (in production, a week or a month)."


def dq_action(check: str) -> str:
    return next((a_ for p_, a_ in DQ_ACTION if str(check).startswith(p_)), "")


def role_spans() -> list[tuple[str, int, int]]:
    """Role of each batch as index ranges on a per-day category axis."""
    if days_ is None:
        return []
    d = days_.sort_values("date").reset_index(drop=True)
    out = []
    for role, g in d.groupby("role", sort=False):
        out.append((role, int(g.index.min()), int(g.index.max())))
    return out


def shade_roles(fig: go.Figure) -> None:
    for k_, (role, a_, b_) in enumerate(role_spans()):
        if k_ % 2:
            fig.add_vrect(x0=a_ - 0.5, x1=b_ + 0.5, fillcolor="rgba(0,0,0,0.04)", line_width=0, layer="below")
        fig.add_annotation(x=(a_ + b_) / 2, y=1.0, yref="paper", yanchor="bottom", showarrow=False, text=role,
                           font=dict(size=11, color=INK_2))


def batch_fan_chart(feature: str, logy: bool, height: int) -> go.Figure:
    b = fbatch[fbatch.feature == feature].sort_values("date")
    x = list(range(len(b)))
    fig = go.Figure()
    fig.add_scatter(x=x, y=b.p95, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=b.p05, fill="tonexty", fillcolor="rgba(42,120,214,0.14)", line=dict(width=0),
                    name="5th to 95th percentile", hoverinfo="skip")
    fig.add_scatter(x=x, y=b.p75, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=b.p25, fill="tonexty", fillcolor="rgba(42,120,214,0.34)", line=dict(width=0),
                    name="25th to 75th percentile", hoverinfo="skip")
    fig.add_scatter(x=x, y=b.p50, mode="lines+markers", line=dict(color=MODEL, width=2), name="Median",
                    customdata=np.stack([b.p05, b.p25, b.p75, b.p95, b.missing.fillna(0)], axis=-1),
                    hovertemplate="median %{y:,.3g}<br>5th %{customdata[0]:,.3g} · 25th %{customdata[1]:,.3g} · 75th "
                                  "%{customdata[2]:,.3g} · 95th %{customdata[3]:,.3g}<br>missing %{customdata[4]:.1%}<extra></extra>")
    shade_roles(fig)
    fig.update_xaxes(tickvals=x, ticktext=[day(d_, False) for d_ in b.date])
    if logy:
        fig.update_yaxes(type="log")
    fig.update_layout(margin=dict(t=40))
    return style(fig, height)


def batch_cat_chart(feature: str, height: int) -> go.Figure:
    b = fbatch[fbatch.feature == feature]
    dates = sorted(b.date.unique())
    fig = go.Figure()
    palette = [MODEL, "#eb6834", "#1baf7a", "#6250d6", "#c3c2b7", "#e09b00", "#5b9be6", "#a3a29c"]
    for k_, (cat, g) in enumerate(b.groupby("category", sort=False)):
        g = g.set_index("date").reindex(dates)
        fig.add_bar(x=[day(d_, False) for d_ in dates], y=g.share.fillna(0), name=str(cat),
                    marker_color=palette[k_ % len(palette)], hovertemplate=f"{cat}: %{{y:.1%}}<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    return style(fig, height)


def batch_psi_heatmap(height: int) -> go.Figure:
    fd = fbpsi.assign(label=fbpsi.feature.map(FEATURE_NAMES).fillna(fbpsi.label))
    dates = sorted(fd.date.unique())
    order = fd.groupby("label").psi.max().sort_values(ascending=False).index.tolist()
    piv = fd.pivot_table(index="label", columns="date", values="psi").reindex(index=order, columns=dates)
    lo, hi = LIMITS["psi"]
    band = piv.map(lambda v: np.nan if pd.isna(v) else (0 if v < lo else 1 if v < hi else 2))
    fig = go.Figure(go.Heatmap(z=band.to_numpy(), x=[day(d_, False) for d_ in dates], y=order,
                               text=piv.map(lambda v: "" if pd.isna(v) else f"{v:.2f}").to_numpy(), texttemplate="%{text}",
                               textfont=dict(size=10, color="#0b0b0b"), zmin=0, zmax=2, showscale=False, xgap=2, ygap=2,
                               colorscale=[[0, "#e6f4e6"], [0.33, "#e6f4e6"], [0.34, "#fbe8bd"], [0.66, "#fbe8bd"],
                                           [0.67, "#f5c9c9"], [1, "#f5c9c9"]],
                               hovertemplate="%{y} · %{x} against the previous batch<br>PSI %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=10))
    fig.update_xaxes(side="top", showgrid=False)
    return style(fig, height, legend=False)


def batch_bins_chart(feature: str, date: str, height: int) -> go.Figure:
    b = fbbins[(fbbins.feature == feature) & (fbbins.date == date)].sort_values("bin")
    rng_txt = [f"{lo:,.3g} to {hi:,.3g}" for lo, hi in zip(b.lo, b.hi)]
    prev = b.previous.iloc[0] if len(b) else ""
    fig = go.Figure()
    fig.add_bar(x=b.bin, y=b.ref_share, name=f"Previous batch ({day(prev, False)})" if prev else "Previous batch",
                marker_color=RULES, customdata=rng_txt, hovertemplate="Decile %{x} (%{customdata}): %{y:.1%}<extra></extra>")
    fig.add_bar(x=b.bin, y=b.cur_share, name=f"Batch {day(date, False)}", marker_color=MODEL,
                customdata=np.stack([rng_txt, b.contribution], axis=-1),
                hovertemplate="Decile %{x} (%{customdata[0]}): %{y:.1%} · PSI contribution %{customdata[1]:.3f}<extra></extra>")
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Decile of the previous batch (value range in the hover)", dtick=1)
    fig.update_yaxes(title="Share of transfers", tickformat=".0%")
    return style(fig, height, hover="x unified")


def data_tab() -> None:
    n_pass = int((dq.status == "pass").sum())
    n_checked = int((dq.status != "info").sum())
    kpi_row([
        dict(label="Transfers", value=short(days_.transactions.sum()) if days_ is not None else "—",
             delta=period(f"{days_.date.min()} to {days_.date.max()}") if days_ is not None else None, color="off",
             help="IBM AML HI-Small, synthetic. Every transfer from the first to the last full day."),
        dict(label="Laundering rate", value=pct(days_.laundering.sum() / days_.transactions.sum()) if days_ is not None else "—",
             delta=f"{int(days_.laundering.sum()):,} laundering transfers" if days_ is not None else None, color="off",
             help="Share of all transfers labelled as laundering."),
        dict(label="Features", value=str(len(sg)), delta="engineered from the ledger", color="off",
             help="Each built from transfers before the one scored; see Feature engineering."),
        dict(label="Data quality checks", value=f"{n_pass} of {n_checked} passed", delta=f"{n_checked - n_pass} warnings, action taken",
             color="off", help="Checks on the ledger before modelling: missing fields, duplicates, non-positive amounts, pattern "
                               "matching, trailing days, currency conversion. Each check and the action taken are listed at the "
                               "bottom of this tab."),
    ])

    section("Distributions by batch", BATCH_NOTE + " Each feature's distribution is drawn per batch; the selected batch is "
                                                   "then compared with the batch before it.")
    if fbatch is None or fbpsi is None:
        pending()
    else:
        order = fbpsi.groupby("feature").psi.max().sort_values(ascending=False).index.tolist()
        c1, c2 = st.columns([3, 1])
        feat = c1.selectbox("Feature", order, key="dt_bfeat", label_visibility="collapsed",
                            format_func=lambda f: f"{FEATURE_NAMES.get(f, f)} · largest batch drift "
                                                  f"{fbpsi[fbpsi.feature == f].psi.max():.2f}")
        is_cat = "category" in fbatch.columns and fbatch[fbatch.feature == feat].category.notna().any()
        logy = c2.toggle("Log scale", key="dt_blog", disabled=is_cat)
        a, b = st.columns([1.3, 1])
        with panel(a, "Distribution by batch", "Share of each category per batch" if is_cat else
                   "5th to 95th percentile (light), 25th to 75th (dark), median (line) · labels = role of each batch"):
            show(batch_cat_chart(feat, 320) if is_cat else batch_fan_chart(feat, logy, 320), "dt_fan")
        with panel(b, "Batch against the previous batch", "Share of the batch in each decile of the previous batch (10% each "
                   "when nothing changes) · PSI is the sum of the bin contributions"):
            if fbbins is None or not (fbbins.feature == feat).any():
                st.caption("Category shares are compared directly; see the chart on the left." if is_cat else "No data.")
            else:
                dts = sorted(fbbins[fbbins.feature == feat].date.unique())
                dsel = st.selectbox("Batch", dts, index=len(dts) - 1, key="dt_bday", format_func=day, label_visibility="collapsed")
                v_ = fbpsi[(fbpsi.feature == feat) & (fbpsi.date == dsel)].psi
                st.caption(f"PSI {v_.iloc[0]:.2f} against the previous batch" if len(v_) and pd.notna(v_.iloc[0]) else "")
                show(batch_bins_chart(feat, dsel, 270), "dt_bbins")

    section("Drift between batches", "PSI of each feature in each batch against the previous batch: below 0.1 stable, 0.1 to "
                                     "0.25 watch, above 0.25 a breach. Drift of the live model against its own training days "
                                     "is monitored on the Documentation tab.")
    if fbpsi is None:
        pending()
    else:
        a, b = st.columns([1.3, 1])
        with panel(a, "Batch drift", "Each batch against the previous one · green = stable, amber = watch, red = breach"):
            show(batch_psi_heatmap(60 + 20 * fbpsi.feature.nunique()), "dt_bpsi")
        with b:
            with panel(st.container(), "Drift by construction",
                       "Features that depend on how much history exists grow every batch, so they drift even when behaviour "
                       "does not; pure 1-hour and 24-hour counts do not"):
                hd = fbpsi[fbpsi.feature.isin(HISTORY_DEPENDENT)].dropna(subset=["psi"])
                pw = fbpsi[fbpsi.feature.isin(PURE_WINDOW)].dropna(subset=["psi"])
                if len(hd) and len(pw):
                    st.markdown(f"- **History-dependent** (running counts, first payments between accounts): median batch "
                                f"PSI **{hd.psi.median():.2f}**, largest {hd.psi.max():.2f}\n"
                                f"- **Pure time windows** (1-hour and 24-hour counts and values): median batch PSI "
                                f"**{pw.psi.median():.2f}**, largest {pw.psi.max():.2f}\n"
                                "- The first batch after the history day shows the largest jumps, because every account's "
                                "history starts there.")
            with panel(st.container(), "Largest batch drifts", "The five largest, excluding the first batch after the history day"):
                first = sorted(fbpsi.date.unique())[0]
                top = fbpsi[fbpsi.date != first].dropna(subset=["psi"]).sort_values("psi", ascending=False).head(5)
                rows = [[FEATURE_NAMES.get(r.feature, r.label), day(r.date, False), f"{r.psi:.2f}"] for r in top.itertuples()]
                st.markdown(table_html(["Feature", "Batch", "PSI"], rows, widths=[60, 22, 18]), unsafe_allow_html=True)

    section("Feature engineering", "How each of the 33 inputs is built from the ledger. Every feature uses only transfers "
                                   "before the one being scored.")
    with panel(st.container(), "Techniques", "Each technique, the features it produces, the method and the reason"):
        st.markdown(table_html(["Technique", "Applied to", "Method", "Rationale"], FE_TECHNIQUES, widths=[15, 22, 39, 24]),
                    unsafe_allow_html=True)
    if fcorr is not None:
        a, b = st.columns([1.6, 1])
        with panel(a, "Feature correlation", "Spearman correlation on 200,000 training transfers · numeric features · "
                                             "informs which features could be combined"):
            show(corr_chart(120 + 18 * fcorr.f1.nunique()), "dt_corr")
        with panel(b, "Redundant pairs", "Correlation of 0.8 or more · candidates to combine at the next model change"):
            pairs = fcorr[(fcorr.f1 < fcorr.f2) & (fcorr.rho.abs() >= 0.8)].sort_values("rho", key=abs, ascending=False)
            if len(pairs):
                rows = [[FEATURE_NAMES.get(r.f1, r.l1), FEATURE_NAMES.get(r.f2, r.l2), f"{r.rho:+.2f}"] for r in pairs.itertuples()]
                st.markdown(table_html(["Feature", "Feature", "Spearman"], rows, widths=[42, 42, 16]), unsafe_allow_html=True)
            else:
                st.caption("No pair at 0.8 or more.")
    with panel(st.container(), "Feature catalogue", f"Every feature of the current model ({CURRENT}): group, technique, "
                                                    "definition, window, source fields and rank"):
        cat = sg.sort_values("rank")
        rows = [[FEATURE_NAMES.get(r.feature, r.label), r.group.replace("Graph", "Network"),
                 FE_MAP.get(r.feature, ("", []))[0], *FEATURE_DOC.get(r.feature, ("", "", "")), f"#{r.rank}"]
                for r in cat.itertuples()]
        st.markdown(table_html(["Feature", "Group", "Technique", "Definition", "Window", "Source fields", "Rank"], rows,
                               widths=[14, 8, 14, 28, 13, 15, 8]), unsafe_allow_html=True)

    section("Dataset", "Volume and laundering by batch, and the mix on the test days.")
    cols = st.columns(4)
    if days_ is not None:
        with panel(cols[0], "Transfers by batch", "Colour = role in the split"):
            show(style(volume_chart(190), 190, legend=False), "dt_volume")
        with panel(cols[1], "Laundering rate by batch", "Share of each batch's transfers"):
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

    section("Data quality", "Checks run on the ledger before modelling, and the action taken on each.")
    with panel(st.container(), "Data quality checks", f"{n_pass} of {n_checked} passed · information rows describe the data"):
        word = {"pass": ("ok", "Pass"), "warn": ("warn", "Warning"), "info": ("info", "Information")}
        rows = [[str(r.check), num(r.value) if isinstance(r.value, (int, float, np.integer, np.floating)) else str(r.value),
                 word.get(r.status, ("info", str(r.status))), dq_action(r.check)] for r in dq.itertuples()]
        st.markdown(table_html(["Check", "Result", "Status", "Action"], rows, status=2, widths=[42, 20, 11, 27]),
                    unsafe_allow_html=True)


# ---------- Shared evidence: importance across versions, drift, coverage, control findings ----------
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

# ---------- Model Tuning: threshold selection, score distribution, parameters ----------
def chosen_threshold() -> float | None:
    if sweep is not None and sweep.chosen.any():
        return float(sweep[sweep.chosen].threshold.iloc[0])
    r = op_launch[(op_launch.method == "model") & (op_launch.budget_per_day == DEFAULT_BUDGET)]
    return float(r.threshold.iloc[0]) if len(r) and "threshold" in r.columns else None


def roc_chart(height: int) -> go.Figure:
    thr = chosen_threshold()
    fig = go.Figure()
    for split, name, color in (("valid", "Validation days", RULES), ("test", "Test days", MODEL)):
        r = roc[roc.split == split].sort_values("fpr")
        r = r[r.fpr > 0]
        fig.add_scatter(x=r.fpr, y=r.tpr, mode="lines", name=name, line=dict(color=color, width=2.5),
                        customdata=r.threshold, hovertemplate=f"{name}: false-positive rate %{{x:.2e}} · detection %{{y:.1%}}"
                                                              "<br>threshold %{customdata:.4f}<extra></extra>")
        if thr is not None and len(r):
            k_ = (r.threshold - thr).abs().idxmin()
            fig.add_scatter(x=[r.fpr[k_]], y=[r.tpr[k_]], mode="markers", showlegend=False, hoverinfo="skip",
                            marker=dict(size=12, color=color, line=dict(color="white", width=2)))
    fig.update_xaxes(type="log", title="False-positive rate (log scale)", range=[-6, 0])
    fig.update_yaxes(title="Detection rate (true-positive rate)", range=[0, 1.02], tickformat=".0%")
    return style(fig, height, hover="closest")


def volume_threshold_chart(height: int) -> go.Figure:
    thr = chosen_threshold()
    sw = sweep.sort_values("threshold")
    fig = go.Figure()
    for split, name, color in (("valid", "Validation days", RULES), ("test", "Test days", MODEL)):
        fig.add_scatter(x=sw.threshold, y=sw[f"{split}_alerts_per_day"], mode="lines", name=name,
                        line=dict(color=color, width=2.5), customdata=np.stack([sw[f"{split}_recall"]], axis=-1),
                        hovertemplate=f"{name}: %{{y:,.0f}} alerts a day at threshold %{{x:.4f}} · detection "
                                      "%{customdata[0]:.1%}<extra></extra>")
    fig.add_hline(y=DEFAULT_BUDGET, line=dict(color=INK_2, dash="dash", width=1), annotation_text=f"budget {DEFAULT_BUDGET} a day",
                  annotation_position="top right", annotation_font_color=INK_2)
    if thr is not None:
        fig.add_vline(x=thr, line=dict(color=STATUS["breach"], dash="dash", width=1), annotation_text=f"chosen {thr:.4f}",
                      annotation_position="top left", annotation_font_color=INK_2)
    fig.update_xaxes(type="log", title="Probability threshold (log scale)")
    fig.update_yaxes(type="log", title="Alerts per day (log scale)")
    return style(fig, height, hover="x unified")


def search_chart(srch: list, height: int) -> go.Figure:
    d = pd.DataFrame(srch)
    d["setting"] = [f"lr {a_:g} · {b_} leaves · min {c_}" for a_, b_, c_ in zip(d.learning_rate, d.max_leaf_nodes, d.min_samples_leaf)]
    fig = go.Figure(go.Bar(y=d.setting, x=d.valid_pr_auc, orientation="h",
                           marker_color=[MODEL if c_ else MODEL_PALE for c_ in d.chosen],
                           text=[f"{v:.3f}" + (" chosen" if c_ else "") for v, c_ in zip(d.valid_pr_auc, d.chosen)],
                           textposition="outside", cliponaxis=False, customdata=d.trees,
                           hovertemplate="%{y}<br>%{x:.3f} with %{customdata} trees<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[0, d.valid_pr_auc.max() * 1.3], showticklabels=False)
    return style(fig, height, legend=False)


def tuning_rows(thr: float | None) -> list[list]:
    prm = (ADOPTED.params if ADOPTED is not None and isinstance(ADOPTED.get("params"), dict) else {}) or {}
    trees = int(ADOPTED.trees) if ADOPTED is not None and pd.notna(ADOPTED.get("trees")) else None
    ind = "Indirect: changes how scores are spread, so the same threshold gives a different volume"
    search = "Starting setting; the parameter search (v1.2) found no better one"
    return [
        ["Alert budget", f"{DEFAULT_BUDGET} a day", "None", "Sets the daily volume directly",
         "Highest F1 on the validation days (threshold decision chart)"],
        ["Probability threshold", f"{thr:.4f}" if thr is not None else "—", "None: applied after scoring",
         "Higher threshold, fewer alerts", "Set on the validation days to give the budget; reset at each retrain on its "
         "assessment day"],
        ["Learning rate", f"{prm.get('learning_rate', '—')}", "Size of each tree's step; lower generalises better", ind, search],
        ["Maximum leaves per tree", f"{prm.get('max_leaf_nodes', '—')}", "Complexity of each tree", ind, search],
        ["Minimum transfers per leaf", f"{prm.get('min_samples_leaf', '—')}", "Stops a tree learning from a handful of cases",
         ind, search],
        ["L2 regularisation", f"{prm.get('l2_regularization', '—')}", "Shrinks leaf values", ind, "Starting setting"],
        ["Number of trees", f"{trees}" if trees else "—", "More trees fit the training days more closely", ind,
         "Chosen on validation PR-AUC, checked every 10 trees"],
        ["Training window", "4 batches, sliding", "How recent the learned behaviour is", ind, "Set in advance; an expanding "
         "window is the alternative"],
        ["Retraining frequency", "Every batch", "Keeps features and scores current", "Threshold reset at each retrain",
         "Set in advance; retrains are promoted on schedule"],
        ["Class imbalance", "No resampling or class weights", "Scores stay on the true base rate (about 0.1%)",
         "Volume controlled by the threshold", "The budget sets the cut-off, so resampling is not needed"],
    ]


def model_tuning() -> None:
    thr = chosen_threshold()
    ch = sweep[sweep.chosen].iloc[0] if sweep is not None and sweep.chosen.any() else None
    kpi_row([
        dict(label="Probability threshold", value=f"{thr:.4f}" if thr is not None else "—", delta="chosen on validation",
             color="off", help="Transfers scoring at or above this are alerted. Set to give the default budget on the "
                               "validation days."),
        dict(label="Alerts per day at threshold", value=f"{ch.valid_alerts_per_day:,.0f}" if ch is not None else "—",
             delta=f"test days {ch.test_alerts_per_day:,.0f}" if ch is not None else None, color="off",
             help="Validation days (where the threshold was set) and test days (unchanged threshold)."),
        dict(label="ROC-AUC", value=f"{kpis_launch.model_roc_auc:.3f}", delta="test days, v1.0", color="off",
             help="Area under the ROC curve. High at a 0.1% base rate even for weak models, so the alert volume and "
                  "precision decide the threshold, not the ROC-AUC."),
        dict(label="Trees", value=str(int(ADOPTED.trees)) if ADOPTED is not None else "—", delta="chosen on validation",
             color="off", help="Number of boosting trees, chosen where validation PR-AUC was highest."),
    ])
    section("Threshold selection", "The probability threshold turns scores into alerts. It is read off two charts: the ROC "
                                   "curve, which shows the detection and false-positive rates a threshold gives, and the alert "
                                   "volume at each threshold. The threshold that gives the daily budget on the validation days, "
                                   "where F1 is highest, is chosen.")
    if roc is None or sweep is None:
        pending()
    else:
        a, b = st.columns(2)
        with panel(a, "ROC curve", "Launch model · false-positive rate on a log scale, where an alert budget operates · dot = "
                                   "chosen threshold"):
            show(roc_chart(330), "mt_roc")
        with panel(b, "Alert volume by probability threshold", "Launch model · alerts per day at each threshold · dashed = "
                                                               "budget and chosen threshold"):
            show(volume_threshold_chart(330), "mt_volume")
    a, b = st.columns([1.2, 1])
    with panel(a, "Threshold decision", f"Validation days · precision, recall and F1 at each budget · F1 is highest at "
                                        f"{DEFAULT_BUDGET} a day"):
        show(threshold_chart(300), "mt_threshold")
    with panel(b, "Selected threshold", "What the chosen threshold gives"):
        if ch is not None:
            m_ = op_launch[(op_launch.method == "model") & (op_launch.budget_per_day == DEFAULT_BUDGET)].iloc[0]
            f1 = 2 * m_.valid_precision * m_.valid_recall / (m_.valid_precision + m_.valid_recall)
            st.markdown(
                f"- **Threshold**: {thr:.4f}\n"
                f"- **Validation days**: {ch.valid_alerts_per_day:,.0f} alerts a day, detection {pct(ch.valid_recall)}, "
                f"precision {pct(ch.valid_precision)}, false-positive rate {ch.valid_fpr:.3%}\n"
                f"- **Test days**, threshold unchanged: {ch.test_alerts_per_day:,.0f} alerts a day, detection "
                f"{pct(ch.test_recall)}, precision {pct(ch.test_precision)}\n"
                f"- **Why**: F1 on the validation days is highest at {DEFAULT_BUDGET} alerts a day ({f1:.2f}); a higher "
                "threshold would miss more laundering, a lower one would add alerts that are mostly legitimate.\n"
                "- **After launch**: each retrain resets the threshold on its assessment day so that the volume stays at "
                "the budget.")
        else:
            pending()
    section("Score distribution by batch", BATCH_NOTE + " How each batch's scores sit against the cut-off explains why the "
                                                        "daily alert volume moves.")
    with panel(st.container(), "Score distribution", "Pick a batch · grey = the days the live model's threshold was set on, "
                                                    "blue = the batch · dashed = threshold for the default budget"):
        if sbins is None:
            pending()
        else:
            dts = sorted(sbins.date.unique())
            dsel = st.selectbox("Batch", dts, index=len(dts) - 1, key="mt_sday", format_func=day, label_visibility="collapsed")
            show(score_chart(dsel, 320), "mt_scores")
    section("Tuning parameters", "Parameters that affect the model and the alert volume, their values, and how each was set.")
    with panel(st.container(), "Parameters", "Current values and their effect"):
        st.markdown(table_html(["Parameter", "Value", "Effect on the model", "Effect on alert volume", "How it was set"],
                               tuning_rows(thr), widths=[16, 13, 24, 22, 25]), unsafe_allow_html=True)
    srch = None
    if steps is not None and "search" in steps.columns:
        s_ = steps[steps.search.apply(lambda x: isinstance(x, list) and len(x) > 0)]
        srch = s_.search.iloc[0] if len(s_) else None
    if srch:
        with panel(st.container(), "Parameter search", "v1.2 · each setting trained on the first three days of its window and "
                                                       "scored on the fourth (PR-AUC)"):
            show(search_chart(srch, 240), "mt_search")


def validation_monitoring() -> None:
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
    rows = findings()
    with panel(st.container(), "Control findings and responses",
               "Every failed validation test and monitoring check outside its limits · severity, urgency and response follow "
               "the decision policy below"):
        if rows:
            st.markdown(table_html(["Severity", "Check", "Source", "Result", "Urgency", "Response", "Status"], rows, bold=1,
                                   status=(0, 6), widths=[8, 13, 9, 20, 9, 32, 9]), unsafe_allow_html=True)
        else:
            st.success("No open findings.")
        st.caption(f"**Decision policy.** The rating sets the urgency. High (a failed test or a breach) is "
                   f"{RESPONSE['breach'][1]}: {RESPONSE['breach'][2]}. Medium (a warning) is {RESPONSE['warn'][1]}: "
                   f"{RESPONSE['warn'][2]}. The check sets the response, from a template per check type filled with the "
                   "finding's own figures. A finding stays open until the data shows the response working.")
    a, b = st.columns([1.3, 1])
    with panel(a, "Model drift", "PSI of every numeric feature against the training days of the model live that day, and of "
                                 "the current model on the last day · green = stable, amber = watch, red = breach"):
        show(psi_heatmap(60 + 21 * fdrift.label.nunique()), "doc_psi")
    with b:
        with panel(st.container(), "Largest drift: retrained against unchanged",
                   "Largest feature PSI each test day · live model retrained daily against v1.0 unchanged"):
            if vdays is None:
                pending()
            else:
                show(drift_chart(300), "doc_drift")
        with panel(st.container(), "Detection by laundering pattern", f"{'Live record' if LIVE_REC else 'Test days'} · "
                   f"{DEFAULT_BUDGET} alerts per day · criterion 30% per pattern"):
            if typ is None:
                pending()
            else:
                show(typology_chart(300), "doc_typ")


# ---------- Alerts: the queue, filters, and why each alert fired ----------
def alert_feature_chart(q: pd.DataFrame, feature: str, height: int) -> go.Figure:
    col = f"f_{feature}"
    fig = go.Figure()
    for outcome, color in (("Laundering", MODEL), ("Not laundering", RULES)):
        v = pd.to_numeric(q[q.outcome == outcome][col], errors="coerce").dropna()
        fig.add_histogram(x=v, name="Actual: laundering" if outcome == "Laundering" else "Actual: legitimate",
                          marker_color=color, opacity=0.75, nbinsx=30,
                          hovertemplate="%{x}: %{y} alerts<extra></extra>")
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title=FEATURE_NAMES.get(feature, feature))
    fig.update_yaxes(title="Alerts")
    return style(fig, height)


def alerts() -> None:
    fm, fh = fp_rate(m_row), fp_rate(h_row)
    kpi_row([
        dict(label="Detected", value=num(m_row.caught), delta=f"{m_row.caught - h_row.caught:+,.0f} vs historical",
             help=f"Laundering transfers alerted over the test days at {budget:,} alerts a day. Historical baseline: {num(h_row.caught)}."),
        dict(label="Missed", value=num(m_row.missed), delta=f"{m_row.missed - h_row.missed:+,.0f} vs historical", color="inverse",
             help=f"Laundering transfers not alerted. Historical baseline: {num(h_row.missed)}."),
        dict(label="False positives", value=num(m_row.false_alarms), color="inverse",
             delta=f"{m_row.false_alarms - h_row.false_alarms:+,.0f} vs historical",
             help=f"Legitimate transfers alerted. Historical baseline: {num(h_row.false_alarms)}."),
        dict(label="Alert precision", value=pct(1 - fm) if not pd.isna(fm) else "—",
             delta=f"{((1 - fm) - (1 - fh)) * 100:+.0f} pts vs historical" if not (pd.isna(fm) or pd.isna(fh)) else None,
             help="Share of alerts that are laundering."),
    ])
    st.caption(f"Alerts are raised per transfer, at the default budget of {DEFAULT_BUDGET} a day. In production, alerts on "
               "the same account would be grouped into one case for review.")
    q = queue.copy()
    feats = [c_[2:] for c_ in q.columns if c_.startswith("f_") and pd.to_numeric(q[c_], errors="coerce").notna().mean() > 0.5]
    flags = sorted({f_ for g_ in q.get("indicators", pd.Series(dtype=object)) if isinstance(g_, list) for f_ in g_})
    with st.container(border=True):
        card_head("Filters", None)
        c1, c2, c3, c4 = st.columns(4)
        fmt_sel = c1.multiselect("Payment format", sorted(q.format.dropna().unique()), key="al_fmt")
        flag_sel = c2.multiselect("Red flag", flags, key="al_flag")
        out_sel = c3.segmented_control("Actual outcome", ["All", "Laundering", "Legitimate"], default="All", key="al_out")
        ver_sel = c4.multiselect("Model", sorted(q.version.dropna().unique()), key="al_ver") if "version" in q.columns else []
        fsel, frange = None, None
        if feats:
            order = [f_ for f_ in sg.sort_values("rank").feature if f_ in feats] + [f_ for f_ in feats if f_ not in set(sg.feature)]
            d1, d2 = st.columns([1, 2])
            fsel = d1.selectbox("Feature", order, key="al_feat", format_func=lambda f: FEATURE_NAMES.get(f, f))
            vals = pd.to_numeric(q[f"f_{fsel}"], errors="coerce").dropna()
            if len(vals) and vals.min() < vals.max():
                lo_, hi_ = float(vals.min()), float(vals.max())
                frange = d2.slider(f"{FEATURE_NAMES.get(fsel, fsel)} range", lo_, hi_, (lo_, hi_), key=f"al_rng_{fsel}")
    m = pd.Series(True, index=q.index)
    if fmt_sel:
        m &= q.format.isin(fmt_sel)
    if flag_sel:
        m &= q.indicators.apply(lambda g_: isinstance(g_, list) and any(f_ in g_ for f_ in flag_sel))
    if out_sel == "Laundering":
        m &= q.outcome == "Laundering"
    elif out_sel == "Legitimate":
        m &= q.outcome != "Laundering"
    if ver_sel:
        m &= q.version.isin(ver_sel)
    if fsel and frange:
        v_ = pd.to_numeric(q[f"f_{fsel}"], errors="coerce")
        m &= v_.between(frange[0], frange[1]) | (v_.isna() & (frange[0] <= v_.min()))
    qf = q[m].reset_index(drop=True)
    has_grounds = "grounds" in qf.columns
    a, b = st.columns([2, 1])
    with panel(a, "Alert queue", f"{len(qf):,} of {len(q):,} alerts from the {'live record' if LIVE_REC else 'test days'} · "
               "select a row to see its grounds and score breakdown"):
        view = pd.DataFrame({
            "Alert": qf.alert_id,
            "Time": qf.time,
            **({"Model": qf.version} if "version" in qf.columns else {}),
            "Amount": [f"${v:,.0f}" for v in qf.amount_usd],
            "Score": qf.score,
            "Predicted": "Suspicious",
            "Actual": qf.outcome.map({"Laundering": "Laundering"}).fillna("Legitimate"),
            "Red flags": [len(g_) if isinstance(g_, list) else 0 for g_ in qf.grounds] if has_grounds else 0,
            "Primary driver": qf.reason_1,
        })
        event = st.dataframe(view, hide_index=True, height=330, on_select="rerun", selection_mode="single-row", key="queue",
                             column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0,
                                                                                     format="%.2f")})
        try:
            sel = event.selection.rows
        except AttributeError:
            sel = []
    if not len(qf):
        with b:
            st.info("No alert matches the filters.")
        return
    qa = qf.iloc[sel[0] if sel and sel[0] < len(qf) else 0]
    alert = qa.alert_id
    with panel(b, "Grounds for suspicion", f"{alert} · red flags raised for the selected alert"):
        chips = [qa["time"], qa["format"], f"${qa['amount_usd']:,.0f}", f"score {qa['score']:.3f}"]
        if "version" in qa:
            chips.append(f"model {qa['version']}")
        if has_grounds and pd.notna(qa.get("top_pct")):
            chips.append(f"top {pct(qa['top_pct'])} of the day")
        st.markdown("<div class='fc-chips'>" + "".join(f"<span>{escape(str(x)).replace('$', '&#36;')}</span>" for x in chips if x)
                    + "</div>", unsafe_allow_html=True)
        if has_grounds and isinstance(qa["grounds"], list) and len(qa["grounds"]):
            items = "".join(f"<li>{escape(g_).replace('$', '&#36;')}<span class='i'>{escape(i_)}</span></li>"
                            for g_, i_ in zip(qa["grounds"], qa["indicators"]))
            st.markdown(f"<ul class='fc-grounds'>{items}</ul>", unsafe_allow_html=True)
            cw = [typology_name(x) for x in qa["consistent_with"]]
            if cw:
                st.markdown(f"**Consistent with typologies:** {', '.join(cw)}")
        else:
            items = "".join(f"<li>{escape(str(qa[k])).replace('$', '&#36;')}</li>" for k in ("reason_1", "reason_2", "reason_3") if qa[k])
            st.markdown(f"<ul class='fc-grounds'>{items}</ul>", unsafe_allow_html=True)
        truth = ("Laundering" if qa["outcome"] == "Laundering" else "Legitimate") + (
            f" · {typology_name(qa['typology'])}" if qa["typology"] and qa["typology"] != "—" else "")
        st.caption(f"Predicted: suspicious · Actual (synthetic label): {truth}")
    a, b = st.columns([1.2, 1])
    with panel(a, "Score breakdown", f"{alert} · contribution of each feature to the score (SHAP, log-odds)"):
        s_ = sl[sl.alert_id == alert].sort_values("rank")
        if not len(s_):
            pending()
        else:
            base, fin = float(s_.base_value.iloc[0]), float(s_.score_logit.iloc[0])
            names = [f"{lab}: {value_text(f_, v)}" if value_text(f_, v) else lab for f_, lab, v in zip(s_.feature, s_.label, s_.value)]
            fig = go.Figure(go.Waterfall(
                orientation="h", base=base, y=names + ["Score"], x=list(s_.shap) + [0],
                measure=["relative"] * len(s_) + ["total"],
                increasing=dict(marker=dict(color=MODEL)), decreasing=dict(marker=dict(color="#c3c2b7")),
                totals=dict(marker=dict(color="#3a3936")),
                text=[f"{v:+.1f}" for v in s_.shap] + [f"{fin:.1f}"], textposition="outside", cliponaxis=False,
                connector=dict(line=dict(color=GRID)), hovertemplate="%{y}<br>%{x:+.2f} log-odds<extra></extra>"))
            fig.add_vline(x=base, line=dict(color=INK_2, dash="dash", width=1),
                          annotation_text=f"base value {base:.1f}", annotation_position="top", annotation_font_color=INK_2)
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(title=None, gridcolor=GRID)
            show(style(fig, 330, legend=False), "rev_wf")
    with panel(b, "Feature distribution among alerts", (f"{FEATURE_NAMES.get(fsel, fsel)} across the {len(qf):,} filtered "
                                                         "alerts, by actual outcome") if fsel else "Feature values"):
        if fsel:
            show(alert_feature_chart(qf, fsel, 330), "al_dist")
        else:
            st.caption("Feature values appear after the next pipeline run.")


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
    section("Explainability", "SHAP values measure each feature's contribution to a transfer's score, in log-odds, and sum "
                              "exactly to the model's output. Information value and weight of evidence measure each feature's "
                              "standalone relationship with laundering on the training days.")
    explain_charts()
    section("Model", "How a transfer is scored and becomes an alert, and the model card.")
    how_it_works()
    section("Rules benchmark", "A minimal rule set illustrating how a current rules-based monitoring system might operate, "
                               "kept as a benchmark. Thresholds are tuned on the training days; the rules play no part in "
                               "training the model.")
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
    if fiv is not None:
        a, b = st.columns([1.15, 1])
        with panel(a, "Information value by feature", "Training days · standalone predictive power of each feature · dotted "
                                                      "lines = weak, medium and strong · label = value · rank in the current model"):
            show(iv_chart(60 + 20 * len(fiv)), "exp_iv")
        with b:
            with panel(st.container(), "Weight of evidence by bin",
                       "Training days · ln(share of laundering ÷ share of legitimate) per bin · above 0 = riskier than average"):
                order = fiv.sort_values("iv", ascending=False)
                feat = st.selectbox("Feature", list(order.feature), key="exp_woe", label_visibility="collapsed",
                                    format_func=lambda f: f"{FEATURE_NAMES.get(f, f)} · IV {order.set_index('feature').iv[f]:.2f}")
                show(woe_chart(feat, 300), "exp_woe_chart")
            with panel(st.container(), "Interpretation", "Standalone strength against contribution in the model"):
                strong = fiv[fiv.iv >= IV_BANDS[2][0]]
                weak = fiv.merge(sg[["feature", "rank"]], on="feature")
                weak = weak[(weak.iv < IV_BANDS[1][0]) & (weak["rank"] <= 10)]
                st.markdown(
                    f"- **{len(strong)} features are strong on their own** (information value above {IV_BANDS[2][0]}): "
                    + ", ".join(FEATURE_NAMES.get(f, f) for f in strong.sort_values("iv", ascending=False).feature) + ".\n"
                    + (f"- **{len(weak)} features rank in the model's top ten but are weak on their own**: "
                       + ", ".join(FEATURE_NAMES.get(f, f) for f in weak.feature)
                       + ". Their value comes from combinations with other features, which SHAP captures and information "
                         "value does not."
                       if len(weak) else "- Every top-ten feature in the model is also at least medium on its own."))
    imp = lineage_importance()
    if imp:
        n_rows = len({f for rr in ranks(imp).values() for f in rr})
        with panel(st.container(), "Feature importance by version", "All features, in the current model's order · shade = "
                   "mean absolute SHAP · # = rank · ↑↓ = moved 10+ places since the previous version"):
            show(importance_heatmap(imp, 60 + 21 * n_rows), "exp_imp")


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
if view in ("Model Details", "Data", "Model Tuning", "Alerts"):
    st.caption(f"Live record {period(kpis.test_period)}: {LIVE_SEQ} · current model {CURRENT} · {budget:,} alerts a day"
               if LIVE_REC else f"Results for v1.0 at launch · test period {period(kpis.test_period)} · {budget:,} alerts a day")
{"Introduction": introduction, "Model Details": model_details, "Data": data_tab, "Model Tuning": model_tuning,
 "Alerts": alerts, "Documentation": documentation}[view]()
