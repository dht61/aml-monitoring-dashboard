"""Laundering-transaction ranker on IBM's synthetic AML data (HI-Small).

Builds time-aware velocity and graph features, trains a scikit-learn model on the early days, picks
thresholds on the next 2 days, evaluates on the last 3 full days, compares against a rules
engine tuned on the training days, and writes the dashboard datasets as JSON ({rows, meta}).
Each run also scores red-flag indicators, runs a validation test suite, appends to the run
log and writes a validation report. That is the launch version, v1.0.
--timeline then plays the test days forward: each day, once its labels are in, the live recipe is retrained on
the newest days (data refresh) and one change to the recipe is tried (model change). Each is judged on that day
against the live model; the live model scores the next day.

    python pipeline/pipeline.py
    python pipeline/pipeline.py --timeline
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import shap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve
from sklearn.preprocessing import StandardScaler

DAY, HOUR = 86400, 3600

BASE_PARAMS = dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0)
GRID = [  # v1.2 search; the first point is the current setting
    BASE_PARAMS,
    dict(learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0),
    dict(learning_rate=0.1, max_leaf_nodes=127, min_samples_leaf=200, l2_regularization=1.0),
    dict(learning_rate=0.1, max_leaf_nodes=127, min_samples_leaf=1000, l2_regularization=1.0),
    dict(learning_rate=0.1, max_leaf_nodes=255, min_samples_leaf=500, l2_regularization=1.0),
]
# The launch version, fully validated. Everything after it happens in the timeline (--timeline).
VERSIONS = {
    "v1.0": dict(model="gboost", window=None, params=BASE_PARAMS, change="Launch: gradient boosting",
                 reason="Gradient boosting on transaction, velocity and graph features, with starting settings."),
}
# Model changes tried in the timeline, one per new day, each on top of whatever is live.
# (version, change, reason, PR-AUC it must gain on the new day; negative = allowed fall)
CHANGES = [
    ("v1.1", "Features: 'so far' counts replaced by 72-hour windows",
     "Counts that run from day one grow with time by construction, so they drift however often the model is refreshed.", -0.01),
    ("v1.2", "Parameters: tree size and learning rate tuned",
     "The starting settings were never tuned. A small grid, each setting scored on the last training day.", 0.005),
    ("v1.3", "Model: logistic regression instead of gradient boosting",
     "A simpler, fully linear model is preferred if it is nearly as good (within 0.01).", -0.01),
]
# Day of week is never used: only 4 training days, and Thursday appears in test but never in training.
DROP = ["dow"]
ap_ = argparse.ArgumentParser()
ap_.add_argument("--timeline", action="store_true", help="after launch: each test day, a data refresh then one model change")
ARGS = ap_.parse_args()

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("AML_RAW", ROOT / "data" / "raw"))
RESULTS = ROOT / "results"
LIVE = None
if ARGS.timeline:  # starts from the launch version
    LIVE = [r for r in map(json.loads, open(RESULTS / "run_log.jsonl")) if r["decision"] == "Adopted"][-1]
VERSION = "v1.0"
CFG = VERSIONS[VERSION]
GENERATED = datetime.now(timezone.utc).isoformat(timespec="seconds")
RUN_ID = f"{'timeline' if LIVE else VERSION}-{datetime.now(timezone.utc):%Y%m%d-%H%M}"
OUT = RESULTS / "runs" / RUN_ID
OUT.mkdir(parents=True, exist_ok=True)
CODE = Path(__file__).read_text()
CODE_SHA = hashlib.sha256(CODE.encode()).hexdigest()
NCPU = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
SEED = 0
BIG = np.int64(10**8)          # separates accounts in a sorted (account, time) key
np.random.seed(SEED)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def clean(o):
    """JSON-safe: numpy -> python, NaN/inf -> None."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return o


def write_dataset(name, rows, note):
    meta = [
        {"label": "Run", "value": RUN_ID},
        {"label": "Code SHA-256", "value": CODE_SHA[:16]},
        {"label": "Input", "value": "IBM Transactions for Anti Money Laundering (Kaggle: ealtman2019), HI-Small_Trans.csv + HI-Small_Patterns.txt"},
        {"label": "What this is", "value": note},
        {"label": "Generated (UTC)", "value": GENERATED},
    ]
    with open(OUT / f"{name}.json", "w") as f:
        json.dump(clean({"rows": rows, "meta": meta}), f, separators=(",", ":"))
    log("wrote", name, len(rows), "rows")


# ----------------------------------------------------------------------------- load
log("loading")
trans_path = RAW / "HI-Small_Trans.csv"
pat_path = RAW / "HI-Small_Patterns.txt"
raw = pd.read_csv(trans_path, dtype=str)
raw.columns = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amt_recv", "cur_recv",
               "amt_paid", "cur_paid", "fmt", "y"]
n_raw = len(raw)
log("rows", n_raw)

dq = []  # data-quality checks
dq.append({"check": "Rows loaded", "value": n_raw, "status": "info"})
null_any = int(raw.isna().any(axis=1).sum())
dq.append({"check": "Rows with a missing field", "value": null_any, "status": "pass" if null_any == 0 else "warn"})
dup = int(raw.duplicated().sum())
dq.append({"check": "Exact duplicate rows", "value": dup, "status": "pass" if dup == 0 else "warn"})

df = raw.copy()
df["ts"] = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
for c in ["amt_recv", "amt_paid"]:
    df[c] = df[c].astype(float)
df["y"] = df["y"].astype(int)
df["from_bank"] = df["from_bank"].astype(int).astype(str)
df["to_bank"] = df["to_bank"].astype(int).astype(str)
nonpos = int((df["amt_paid"] <= 0).sum())
dq.append({"check": "Non-positive amounts", "value": nonpos, "status": "pass" if nonpos == 0 else "warn"})

# --- typology labels from the patterns file
recs, cur = [], None
with open(pat_path) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            m = re.search(r"BEGIN LAUNDERING ATTEMPT\s*-\s*([A-Z][A-Z\-]*)", line)
            cur = m.group(1) if m else "OTHER"
            continue
        if line.startswith("END LAUNDERING ATTEMPT"):
            cur = None
            continue
        if cur is None:
            continue
        p = line.split(",")
        if len(p) < 11:
            continue
        recs.append((p[0].strip(), str(int(p[1])), p[2].strip(), str(int(p[3])), p[4].strip(),
                     f"{float(p[7]):.2f}", p[9].strip(), cur))
pat = pd.DataFrame(recs, columns=["ts_s", "from_bank", "from_acct", "to_bank", "to_acct", "amt_s", "fmt", "typology"])
pat["k"] = pat[["ts_s", "from_bank", "from_acct", "to_bank", "to_acct", "amt_s", "fmt"]].agg("|".join, axis=1)
pat = pat.drop_duplicates("k")
log("pattern transactions", len(pat), pat["typology"].value_counts().to_dict())
df["k"] = (df["ts"].dt.strftime("%Y/%m/%d %H:%M") + "|" + df["from_bank"] + "|" + df["from_acct"] + "|" + df["to_bank"]
           + "|" + df["to_acct"] + "|" + df["amt_paid"].map(lambda v: f"{v:.2f}") + "|" + df["fmt"])
df = df.merge(pat[["k", "typology"]], on="k", how="left")
df.loc[(df["y"] == 1) & df["typology"].isna(), "typology"] = "UNATTRIBUTED"
matched = int(df["typology"].notna().sum() - ((df["y"] == 1) & (df["typology"] == "UNATTRIBUTED")).sum())
dq.append({"check": "Pattern-file transactions matched to the ledger", "value": f"{matched} of {len(pat)}",
           "status": "pass" if matched >= 0.9 * len(pat) else "warn"})
df = df.drop(columns=["k"])

# ----------------------------------------------------------------------------- order + split by day
# Normal traffic stops after ~10 days; the days after hold only the ends of laundering patterns
# (a simulator artefact), so they are dropped. Split: last 3 full days test, 2 before valid, rest train.
df = df.sort_values("ts", kind="mergesort").reset_index(drop=True)
df["date"] = df["ts"].dt.strftime("%Y-%m-%d")
vol = df.groupby("date").size()
log("daily volume / laundering", {d: (int(vol[d]), int(df.loc[df["date"] == d, "y"].sum())) for d in vol.index})
last_full = vol[vol >= 0.1 * vol.max()].index.max()
tail = (df["date"] > last_full).to_numpy()
dq.append({"check": f"Days after {last_full} removed (only the ends of laundering patterns, no normal traffic)",
           "value": f"{int(tail.sum()):,} transfers, {int(df.loc[tail, 'y'].sum()):,} laundering", "status": "warn"})
df = df[~tail].reset_index(drop=True)
days = sorted(df["date"].unique())
# Day 1 is history only (burn-in): every pair is "new" on the first day, so counterparty and
# "so far" features are inflated there. It feeds the features and the graph but is not trained on.
N_TEST, N_VALID, BURN_IN = 3, 2, 1
test_days, valid_days = days[-N_TEST:], days[-N_TEST - N_VALID:-N_TEST]
burn_days = days[:BURN_IN]
split = np.where(df["date"].isin(test_days), "test", np.where(df["date"].isin(valid_days), "valid",
                 np.where(df["date"].isin(burn_days), "burnin", "train"))).astype(object)
df["split"] = split
t0 = df["ts"].min()
t = ((df["ts"] - t0).dt.total_seconds()).astype(np.int64).to_numpy()
n = len(df)
log("split", {s: int((split == s).sum()) for s in ["burnin", "train", "valid", "test"]},
    "dates", df.groupby("split")["date"].agg(["min", "max"]).to_dict())
ROLE = {"burnin": "Burn-in", "train": "Train", "valid": "Validation", "test": "Test"}
write_dataset("days", [{"date": d, "role": ROLE[g["split"].iloc[0]], "transactions": len(g), "laundering": int(g["y"].sum())}
                       for d, g in df.groupby("date")], "Transactions and laundering per day, with each day's role in the split.")

# --- accounts
s_key = df["from_bank"] + "_" + df["from_acct"]
r_key = df["to_bank"] + "_" + df["to_acct"]
codes, uniq = pd.factorize(pd.concat([s_key, r_key], ignore_index=True))
S = codes[:n].astype(np.int64)
R = codes[n:].astype(np.int64)
NACC = len(uniq)
log("accounts", NACC)

# --- USD conversion from the ledger's own cross-currency payments
rate = {"US Dollar": 1.0}
cc = df[df["cur_paid"] != df["cur_recv"]]
for c in sorted(set(df["cur_paid"]) | set(df["cur_recv"])):
    if c in rate:
        continue
    a = cc[(cc["cur_paid"] == "US Dollar") & (cc["cur_recv"] == c)]
    if len(a):
        rate[c] = float(np.median(a["amt_paid"] / a["amt_recv"]))
        continue
    b = cc[(cc["cur_recv"] == "US Dollar") & (cc["cur_paid"] == c)]
    rate[c] = float(np.median(b["amt_recv"] / b["amt_paid"])) if len(b) else 1.0
log("usd rates", {k: round(v, 4) for k, v in rate.items()})
amt_usd = (df["amt_paid"] * df["cur_paid"].map(rate)).to_numpy()


# ----------------------------------------------------------------------------- feature helpers
def count_events(ev_acct, ev_t, q_acct, q_t, window=None):
    """Events of ev_acct strictly before q_t (and within window seconds) for each query."""
    key = np.sort(ev_acct * BIG + ev_t)
    hi = np.searchsorted(key, q_acct * BIG + q_t, side="left")
    lo = np.searchsorted(key, q_acct * BIG + ((q_t - window) if window else 0), side="left")
    return (hi - lo).astype(np.float64)


def sum_events(ev_acct, ev_t, ev_v, q_acct, q_t, window=None):
    o = np.lexsort((ev_t, ev_acct))
    key = ev_acct[o] * BIG + ev_t[o]
    cs = np.concatenate([[0.0], np.cumsum(ev_v[o])])
    hi = np.searchsorted(key, q_acct * BIG + q_t, side="left")
    lo = np.searchsorted(key, q_acct * BIG + ((q_t - window) if window else 0), side="left")
    return cs[hi] - cs[lo]


def secs_since_last(ev_acct, ev_t, q_acct, q_t):
    o = np.lexsort((ev_t, ev_acct))
    key = ev_acct[o] * BIG + ev_t[o]
    hi = np.searchsorted(key, q_acct * BIG + q_t, side="left")
    lo = np.searchsorted(key, q_acct * BIG, side="left")
    out = np.full(len(q_acct), np.nan)
    ok = hi > lo
    out[ok] = q_t[ok] - (key[hi[ok] - 1] - q_acct[ok] * BIG)
    return out


def pagerank_log(rows):
    """log10(PageRank x accounts) on the transfer graph of the given rows (0 = average account); NaN if not in it."""
    A = sp.csr_matrix((np.ones(rows.sum()), (S[rows], R[rows])), shape=(NACC, NACC))
    A.data[:] = 1.0
    A.sum_duplicates()
    A.data[:] = 1.0
    outdeg = np.asarray(A.sum(axis=1)).ravel()
    inv = np.divide(1.0, outdeg, out=np.zeros_like(outdeg), where=outdeg > 0)
    P = sp.diags(inv) @ A
    pr = np.full(NACC, 1.0 / NACC)
    d = 0.85
    for _ in range(50):
        dangling = pr[outdeg == 0].sum()
        pr_new = d * (P.T @ pr) + (d * dangling + 1 - d) / NACC
        if np.abs(pr_new - pr).sum() < 1e-10:
            pr = pr_new
            break
        pr = pr_new
    seen = np.zeros(NACC, bool)
    seen[S[rows]] = True
    seen[R[rows]] = True
    return np.where(seen, np.log10(pr * NACC), np.nan)


def psi(ref, cur, bins=10):
    e = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(e) < 3:
        return 0.0
    e[0], e[-1] = -np.inf, np.inf
    a = np.histogram(ref, e)[0] / len(ref)
    b = np.histogram(cur, e)[0] / max(len(cur), 1)
    a, b = np.clip(a, 1e-6, None), np.clip(b, 1e-6, None)
    return float(np.sum((b - a) * np.log(b / a)))


def psi_bins(ref, cur, bins=10):
    """The bins psi() uses (reference deciles): each side's share and each bin's contribution to the PSI."""
    q = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:
        return []
    e = q.copy()
    e[0], e[-1] = -np.inf, np.inf
    a = np.histogram(ref, e)[0] / len(ref)
    b = np.histogram(cur, e)[0] / max(len(cur), 1)
    ac, bc = np.clip(a, 1e-6, None), np.clip(b, 1e-6, None)
    return [dict(bin=k + 1, lo=float(q[k]), hi=float(q[k + 1]), ref_share=float(a[k]), cur_share=float(b[k]),
                 contribution=float((bc[k] - ac[k]) * np.log(bc[k] / ac[k]))) for k in range(len(a))]


log("features")
log_amt = np.log10(amt_usd + 1.0)
hour_all, dow_all = df["ts"].dt.hour.to_numpy(), df["ts"].dt.day_of_week.to_numpy()
tr = split == "train"
hist = tr | (split == "burnin")
pr_log = pagerank_log(hist)   # PageRank on the graph before validation (past only for valid/test)
CAT = ["fmt", "cur_paid", "cur_recv"]
CALENDAR = {"hour", "dow"}


def build_features(W):
    """Model inputs. W=None counts history 'so far' (v1.0); otherwise within the last W seconds."""
    F = pd.DataFrame(index=df.index)
    F["log_amount_usd"] = log_amt
    F["fmt"] = df["fmt"]
    F["cur_paid"] = df["cur_paid"]
    F["cur_recv"] = df["cur_recv"]
    F["cross_currency"] = (df["cur_paid"] != df["cur_recv"]).astype(int).to_numpy()
    F["same_bank"] = (df["from_bank"] == df["to_bank"]).astype(int).to_numpy()
    F["self_transfer"] = (S == R).astype(int)
    F["hour"] = hour_all
    F["dow"] = dow_all
    SUF = "sofar" if W is None else f"{W // HOUR}h"
    # sender: outgoing (own role) and incoming history
    F["s_out_1h"] = count_events(S, t, S, t, HOUR)
    F["s_out_24h"] = count_events(S, t, S, t, DAY)
    F[f"s_out_{SUF}"] = count_events(S, t, S, t, W)
    F["s_in_24h"] = count_events(R, t, S, t, DAY)
    F[f"s_in_{SUF}"] = count_events(R, t, S, t, W)
    F["s_sum_out_24h_log"] = np.log10(sum_events(S, t, amt_usd, S, t, DAY) + 1.0)
    F["s_secs_since_prev_out"] = secs_since_last(S, t, S, t)
    s_mean = sum_events(S, t, log_amt, S, t, W) / np.maximum(F[f"s_out_{SUF}"].to_numpy(), 1)
    F["s_amt_vs_usual"] = np.where(F[f"s_out_{SUF}"].to_numpy() > 0, log_amt - s_mean, np.nan)
    # receiver: incoming (own role) and outgoing history
    F["r_in_1h"] = count_events(R, t, R, t, HOUR)
    F["r_in_24h"] = count_events(R, t, R, t, DAY)
    F[f"r_in_{SUF}"] = count_events(R, t, R, t, W)
    F["r_out_24h"] = count_events(S, t, R, t, DAY)
    F[f"r_out_{SUF}"] = count_events(S, t, R, t, W)
    F["r_sum_in_24h_log"] = np.log10(sum_events(R, t, amt_usd, R, t, DAY) + 1.0)
    F["r_secs_since_prev_in"] = secs_since_last(R, t, R, t)
    # graph: counterparties, first-time pair, pass-through, PageRank
    first = ~pd.Series(S * NACC + R).duplicated().to_numpy()
    F["first_pair"] = first.astype(int)
    F["s_distinct_payees" if W is None else f"s_new_payees_{SUF}"] = count_events(S[first], t[first], S, t, W)
    F["r_distinct_payers" if W is None else f"r_new_payers_{SUF}"] = count_events(R[first], t[first], R, t, W)
    F["s_new_payees_24h"] = count_events(S[first], t[first], S, t, DAY)
    F["r_new_payers_24h"] = count_events(R[first], t[first], R, t, DAY)
    F["s_secs_since_prev_in"] = secs_since_last(R, t, S, t)
    F["s_pass_ratio"] = F[f"s_out_{SUF}"] / (F[f"s_in_{SUF}"] + 1.0)
    F["r_pass_ratio"] = F[f"r_out_{SUF}"] / (F[f"r_in_{SUF}"] + 1.0)
    F["s_pagerank"] = pr_log[S]
    F["r_pagerank"] = pr_log[R]
    for c in CAT:
        F[c] = pd.Categorical(F[c], categories=sorted(F.loc[tr, c].unique()))
    return F.drop(columns=DROP)


W = CFG["window"]
F = build_features(W)
FEATURES = list(F.columns)
log("version", VERSION, "n features", len(FEATURES))

LABEL = {
    "log_amount_usd": "Amount (USD, log10)", "fmt": "Payment format", "cur_paid": "Payment currency",
    "cur_recv": "Receiving currency", "cross_currency": "Currency conversion", "same_bank": "Same bank",
    "self_transfer": "Self transfer", "hour": "Hour of day", "dow": "Day of week",
    "s_out_1h": "Sender payments, last hour", "s_out_24h": "Sender payments, last 24h",
    "s_out_sofar": "Sender payments so far", "s_in_24h": "Sender received, last 24h",
    "s_in_sofar": "Sender received so far", "s_sum_out_24h_log": "Sender value out, last 24h (log10 USD)",
    "s_secs_since_prev_out": "Time since sender's previous payment", "s_amt_vs_usual": "Amount vs sender's usual",
    "r_in_1h": "Receiver payments in, last hour", "r_in_24h": "Receiver payments in, last 24h",
    "r_in_sofar": "Receiver payments in so far", "r_out_24h": "Receiver paid out, last 24h",
    "r_out_sofar": "Receiver paid out so far", "r_sum_in_24h_log": "Receiver value in, last 24h (log10 USD)",
    "r_secs_since_prev_in": "Time since receiver's previous incoming", "first_pair": "First payment between the pair",
    "s_distinct_payees": "Sender's distinct payees so far", "r_distinct_payers": "Receiver's distinct payers so far",
    "s_pass_ratio": "Sender pass-through ratio", "r_pass_ratio": "Receiver pass-through ratio",
    "s_new_payees_24h": "Sender's new payees, last 24h", "r_new_payers_24h": "Receiver's new payers, last 24h",
    "s_secs_since_prev_in": "Time since sender last received money",
    "s_pagerank": "Sender network centrality (PageRank)", "r_pagerank": "Receiver network centrality (PageRank)",
    "s_out_72h": "Sender payments, last 72h", "s_in_72h": "Sender received, last 72h",
    "r_in_72h": "Receiver payments in, last 72h", "r_out_72h": "Receiver paid out, last 72h",
    "s_new_payees_72h": "Sender's new payees, last 72h", "r_new_payers_72h": "Receiver's new payers, last 72h",
}
GROUP = {f: ("Graph" if f in {"first_pair", "s_distinct_payees", "r_distinct_payers", "s_pass_ratio", "r_pass_ratio",
                              "s_new_payees_24h", "r_new_payers_24h", "s_new_payees_72h", "r_new_payers_72h",
                              "s_secs_since_prev_in", "s_pagerank", "r_pagerank"}
             else "Velocity" if f.startswith(("s_", "r_")) else "Transaction") for f in FEATURES}


def feature_matrix(cols, frame=None):
    frame = F if frame is None else frame
    X = np.empty((n, len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        if c in CAT:
            v = frame[c].cat.codes.to_numpy().astype(np.float32)
            v[v < 0] = np.nan
        else:
            v = frame[c].to_numpy(dtype=np.float32)
        X[:, j] = v
    return X


def dur(s):
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return "no earlier payment"
    s = float(s)
    if s < 3600:
        return f"{s / 60:.0f} min"
    if s < 86400:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} days"


def reason(f, v, row):
    if f == "r_in_24h": return f"Receiver got {v:.0f} payments in the previous 24 hours (fan-in)"
    if f == "r_in_1h": return f"Receiver got {v:.0f} payments in the previous hour"
    if f == "s_out_24h": return f"Sender made {v:.0f} payments in the previous 24 hours (fan-out)"
    if f == "s_out_1h": return f"Sender made {v:.0f} payments in the previous hour"
    if f == "first_pair": return "First ever payment from this sender to this receiver" if v == 1 else "Repeat payment between these two accounts"
    if f == "r_pass_ratio": return f"Receiver passes money on: {v:.2f} payments out for every one in so far"
    if f == "s_pass_ratio": return f"Sender pays out {v:.2f} payments for every one received so far"
    if f == "fmt": return f"Payment format: {v}"
    if f == "cur_paid": return f"Paid in {v}"
    if f == "cur_recv": return f"Received in {v}"
    if f == "cross_currency": return "Payment converts between currencies" if v == 1 else "No currency conversion"
    if f == "same_bank": return "Sender and receiver at the same bank" if v == 1 else "Payment crosses to another bank"
    if f == "log_amount_usd": return f"Amount about ${row['amount_usd']:,.0f}"
    if f == "s_amt_vs_usual": return f"Amount is {10 ** v:.1f}x the sender's usual" if v is not None and not math.isnan(v) else "Sender has no payment history"
    if f == "s_distinct_payees": return f"Sender has paid {v:.0f} different accounts so far"
    if f == "r_distinct_payers": return f"Receiver has been paid by {v:.0f} different accounts so far"
    if f == "s_secs_since_prev_out": return f"Sender's previous payment: {dur(v)} earlier"
    if f == "s_secs_since_prev_in": return f"Sender last received money {dur(v)} earlier" if not (isinstance(v, float) and math.isnan(v)) else "Sender has never received money"
    if f == "s_new_payees_24h": return f"Sender paid {v:.0f} new payees in the previous 24 hours"
    if f == "r_new_payers_24h": return f"Receiver was paid by {v:.0f} new payers in the previous 24 hours"
    if f == "r_secs_since_prev_in": return f"Receiver's previous incoming payment: {dur(v)} earlier"
    if f in ("s_pagerank", "r_pagerank"):
        who = "Sender" if f[0] == "s" else "Receiver"
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return f"{who} not seen in the training period (new account)"
        x = 10 ** v
        if x < 1:
            return f"{who} is on the edge of the payment network ({x:.1f}x average centrality)"
        return f"{who} is a hub in the payment network ({x:.1f}x average centrality)"
    if f == "hour": return f"Made at {int(v):02d}:00"
    if f.endswith("_72h"): return f"{LABEL[f]}: {v:.0f}"
    return f"{LABEL.get(f, f)} = {v}"


# ----------------------------------------------------------------------------- rules engine (champion)
# Typology-aligned scenarios. Each threshold is tuned on the training days (best precision with at
# least MIN_HITS hits), the way a bank tunes scenarios below the line. An alert's rule score is the
# training precision of the best rule it trips, so the engine can be ranked against the same budget.
y = df["y"].to_numpy()
va = split == "valid"
te = split == "test"
Fv = lambda c: F[c].to_numpy()
first_v = Fv("first_pair") == 1
amt_cut = lambda pct: log_amt >= np.quantile(log_amt[tr], 1 - pct / 100)
RULE_FAMILIES = [
    ("Fan-out", "Sender paid {k}+ new payees in the last 24 hours", "FAN-OUT, SCATTER-GATHER",
     lambda k: Fv("s_new_payees_24h") >= k, [2, 3, 4, 5, 6, 8, 10, 15]),
    ("Fan-in", "Receiver was paid by {k}+ new payers in the last 24 hours", "FAN-IN, GATHER-SCATTER",
     lambda k: Fv("r_new_payers_24h") >= k, [2, 3, 4, 5, 6, 8, 10, 15]),
    ("Rapid pass-through", "Sender received money in the last {k} h and pays a new payee", "STACK, CYCLE",
     lambda k: (Fv("s_secs_since_prev_in") <= k * HOUR) & first_v, [1, 2, 4, 8, 24]),
    ("Large first payment", "First payment to a new payee, in the top {k}% of amounts", "Any",
     lambda k: first_v & amt_cut(k), [0.5, 1, 2, 5, 10]),
    ("Dormant then active", "Sender idle {k}+ days, then pays a new payee", "Any",
     lambda k: (Fv("s_secs_since_prev_out") >= k * DAY) & first_v, [1, 2, 3, 4]),
    ("Large cross-currency", "Currency-converting payment, in the top {k}% of amounts", "Any",
     lambda k: (Fv("cross_currency") == 1) & amt_cut(k), [0.5, 1, 2, 5, 10]),
]
MIN_HITS = int(1e-4 * tr.sum())
days_tr, days_va0 = df.loc[tr, "date"].nunique(), df.loc[va, "date"].nunique()
RULES, rule_train, tune_rows = [], [], []
for name, tmpl, typ, fn, grid in RULE_FAMILIES:
    best = None
    for k in grid:
        h = fn(k)
        nh = int(h[tr].sum())
        prec = y[tr & h].sum() / nh if nh else 0.0
        nv = int(h[va].sum())
        tune_rows.append({"rule": name, "k": float(k), "setting": tmpl.format(k=f"{k:g}"), "train_hits_per_day": nh / days_tr,
                          "train_precision": prec if nh else None, "train_caught": int(y[tr & h].sum()),
                          "valid_hits_per_day": nv / days_va0,
                          "valid_precision": y[va & h].sum() / nv if nv else None, "eligible": nh >= MIN_HITS})
        if nh >= MIN_HITS and (best is None or prec > best[1]):
            best = (k, prec, nh, h)
    if best is None:  # nothing reaches the minimum: take the loosest setting
        k = grid[0]
        h = fn(k)
        nh = int(h[tr].sum())
        best = (k, y[tr & h].sum() / nh if nh else 0.0, nh, h)
    k, prec, nh, h = best
    for row in tune_rows:
        if row["rule"] == name:
            row["chosen"] = row["k"] == float(k)
    kk = f"{k:g}"
    RULES.append((name, tmpl.format(k=kk), typ, h, prec, nh))
    log("rule", name, "k =", kk, "train hits", nh, "train precision", round(prec, 4))
rule_hits = np.vstack([r[3] for r in RULES]).T
rule_prec = np.array([r[4] for r in RULES])
rule_score = (rule_hits * rule_prec).max(axis=1) + 1e-3 * rule_hits.sum(axis=1) \
    + 1e-5 * (log_amt - log_amt.min()) / (log_amt.max() - log_amt.min() + 1e-9)

# ----------------------------------------------------------------------------- model (challenger)
class LogReg:
    """Logistic regression: signed-log numerics, median fill + missing flags, one-hot categoricals, standardised."""
    name = "Logistic regression"

    def __init__(self, cols, yy, frame=None, train=None):
        self.cols = list(cols)
        frame = F if frame is None else frame
        tr_ = self.train = tr if train is None else train
        num = [c for c in cols if c not in CAT]
        Xn = frame[num].to_numpy(dtype=np.float64)
        Xn = np.sign(Xn) * np.log1p(np.abs(Xn))
        miss = np.isnan(Xn)
        Xn = np.where(miss, np.nan_to_num(np.nanmedian(Xn[tr_], axis=0)), Xn)
        mcols = np.where(miss[tr_].any(axis=0))[0]
        parts, cmap = [Xn, miss[:, mcols].astype(np.float64)], num + [num[j] for j in mcols]
        for c in [c for c in cols if c in CAT]:
            d = pd.get_dummies(frame[c]).to_numpy(dtype=np.float64)
            parts.append(d)
            cmap += [c] * d.shape[1]
        X = np.hstack(parts)
        del Xn, miss, parts
        self.sc = StandardScaler().fit(X[tr_])
        self.X = self.sc.transform(X).astype(np.float32)
        del X
        self.cmap = np.array(cmap)
        self.m = LogisticRegression(max_iter=1000).fit(self.X[tr_], yy[tr_])
        self.trees = None
        self.params = {"C": 1.0, "max_iter": 1000}
        self.search = None

    def proba(self, rows=slice(None)):
        return self.m.predict_proba(self.X[rows])[:, 1]

    def contrib(self, rows):
        # exact for a linear model: weight x standardised value (training mean is 0), base = intercept
        c = self.X[rows].astype(np.float64) * self.m.coef_[0]
        out = np.column_stack([c[:, self.cmap == f].sum(axis=1) for f in self.cols])
        return out, float(self.m.intercept_[0])

    def dump(self):
        return pickle.dumps((self.m, self.sc))


class GBoost:
    """sklearn HistGradientBoosting; tree count picked on the validation days; SHAP from shap.TreeExplainer."""
    name = "Gradient boosting"

    def __init__(self, cols, yy, params=None, n_iter=None, frame=None, train=None, valid=None):
        self.cols = list(cols)
        self.params = dict(BASE_PARAMS if params is None else params)
        self.search = None
        self.train = tr if train is None else train
        self.valid = va if valid is None else valid
        X = feature_matrix(cols, frame)
        self.X = self.raw = X
        if n_iter is None:
            n_iter, best_ap = self.pick_trees(self.params, yy)
            log("trees chosen on validation", n_iter, "PR-AUC", round(best_ap, 4))
        self.m = HistGradientBoostingClassifier(**self.params, max_iter=n_iter, early_stopping=False,
                                                random_state=SEED).fit(X[self.train], yy[self.train])
        self.trees = int(self.m.n_iter_)

    def pick_trees(self, prm, yy):
        cap = 600 if prm["learning_rate"] <= 0.05 else 300
        m = HistGradientBoostingClassifier(**prm, max_iter=cap, early_stopping=False,
                                           random_state=SEED).fit(self.X[self.train], yy[self.train])
        best, best_ap = 10, -1.0
        for i, pp in enumerate(m.staged_predict_proba(self.X[self.valid])):
            if (i + 1) % 10 == 0:
                a = average_precision_score(y[self.valid], pp[:, 1])
                if a > best_ap:
                    best, best_ap = i + 1, a
        return best, best_ap

    @classmethod
    def tuned(cls, cols, yy, grid, **kw):
        """Fit each grid point, keep the best validation PR-AUC, and record the search."""
        tmp = cls(cols, yy, params=grid[0], **kw)
        rows = [dict(grid[0], trees=tmp.trees, valid_pr_auc=average_precision_score(y[tmp.valid], tmp.proba(tmp.valid)))]
        for g in grid[1:]:
            k, a = tmp.pick_trees(g, yy)
            rows.append(dict(g, trees=k, valid_pr_auc=a))
            log("grid", g, "trees", k, "PR-AUC", round(a, 4))
        best = max(range(len(rows)), key=lambda i: rows[i]["valid_pr_auc"])
        for i, r in enumerate(rows):
            r["chosen"] = i == best
        if best == 0:
            out = tmp
        else:
            del tmp
            out = cls(cols, yy, params=grid[best], n_iter=rows[best]["trees"], **kw)
        out.search = rows
        return out

    def proba(self, rows=slice(None)):
        return self.m.predict_proba(self.X[rows])[:, 1]

    def contrib(self, rows):
        ex = shap.TreeExplainer(self.m)
        sv = ex.shap_values(self.X[rows])
        sv = np.asarray(sv[-1] if isinstance(sv, list) else sv)
        if sv.ndim == 3:
            sv = sv[..., -1]
        base = float(np.atleast_1d(ex.expected_value)[-1])
        k = min(200, len(rows))
        err = np.abs(sv[:k].sum(axis=1) + base - self.m.decision_function(self.X[rows][:k])).max()
        log("shap additivity check, max error", float(err))
        return sv.astype(np.float64), base

    def dump(self):
        return pickle.dumps(self.m)


# ----------------------------------------------------------------------------- indicators: typology -> red flag -> ledger fields
# Red flags from typology guidance, each written as a yes/no test on the ledger. Evidence is measured on the
# training days (analysis) and checked again on the test days.
NAMED = ["FAN-OUT", "FAN-IN", "GATHER-SCATTER", "SCATTER-GATHER", "STACK", "CYCLE", "BIPARTITE", "RANDOM"]
s_out72 = count_events(S, t, S, t, 3 * DAY)
s_in72 = count_events(R, t, S, t, 3 * DAY)
s_cnt = count_events(S, t, S, t)
s_avg = sum_events(S, t, log_amt, S, t) / np.maximum(s_cnt, 1)
secs_in = np.nan_to_num(Fv("s_secs_since_prev_in"), nan=np.inf)
secs_out = np.nan_to_num(Fv("s_secs_since_prev_out"), nan=0.0)
r_pr = np.nan_to_num(pr_log[R], nan=-np.inf)
big_amt = np.quantile(log_amt[tr], 0.99)
INDICATORS = [  # name, test, ledger fields, flag, typologies it points to, model feature that carries it
    ("Fan-out", "Sender paid 4+ new payees in the last 24h", ["Sender", "Receiver", "Timestamp"],
     Fv("s_new_payees_24h") >= 4, ["FAN-OUT", "SCATTER-GATHER", "BIPARTITE"], "s_new_payees_24h"),
    ("Fan-in", "Receiver paid by 4+ new payers in the last 24h", ["Sender", "Receiver", "Timestamp"],
     Fv("r_new_payers_24h") >= 4, ["FAN-IN", "GATHER-SCATTER", "BIPARTITE"], "r_new_payers_24h"),
    ("Rapid pass-through", "Sender received money in the last 24h", ["Sender", "Timestamp"],
     secs_in <= DAY, ["STACK", "CYCLE", "SCATTER-GATHER", "GATHER-SCATTER", "RANDOM"], "s_secs_since_prev_in"),
    ("Pass-through account", "Sender's 72h outflows within 0.5-2x inflows, 2+ each", ["Sender", "Timestamp"],
     (s_in72 >= 2) & (s_out72 >= 2) & (s_out72 <= 2 * s_in72) & (2 * s_out72 >= s_in72), ["STACK", "CYCLE", "RANDOM"],
     "s_pass_ratio"),
    ("New payee", "First payment from sender to receiver", ["Sender", "Receiver"], first_v, NAMED, "first_pair"),
    ("High velocity", "Sender made 5+ payments in the last hour", ["Sender", "Timestamp"],
     Fv("s_out_1h") >= 5, ["FAN-OUT"], "s_out_1h"),
    ("Network hub", "Receiver PageRank 10x average or more", ["Sender", "Receiver"],
     r_pr >= 1, ["FAN-IN", "GATHER-SCATTER"], "r_pagerank"),
    ("Night-time", "Made between 23:00 and 06:00", ["Timestamp"], (hour_all >= 23) | (hour_all < 6), [], "hour"),
    ("Large amount", "Top 1% of amounts (USD)", ["Amount", "Currency"], log_amt >= big_amt, [], "log_amount_usd"),
    ("Unusual for sender", "10x the sender's average payment, 3+ earlier payments", ["Amount", "Currency", "Sender"],
     (s_cnt >= 3) & (log_amt - s_avg >= 1), [], "s_amt_vs_usual"),
    ("Dormant reactivation", "Sender idle 3+ days before this payment", ["Sender", "Timestamp"],
     secs_out >= 3 * DAY, [], "s_secs_since_prev_out"),
    ("Cross-currency", "Paid and received currencies differ", ["Currency"], Fv("cross_currency") == 1, [], "cross_currency"),
    ("Cross-bank", "Sender and receiver at different banks", ["Bank"], Fv("same_bank") == 0, [], "same_bank"),
]
IND = np.vstack([i[3] for i in INDICATORS]).T.astype(bool)
IND_NAMES = [i[0] for i in INDICATORS]

def ground_text(name, i):
    if name == "Fan-out": return f"Sender paid {Fv('s_new_payees_24h')[i]:.0f} new payees in the 24h before"
    if name == "Fan-in": return f"Receiver was paid by {Fv('r_new_payers_24h')[i]:.0f} new payers in the 24h before"
    if name == "Rapid pass-through": return f"Sender received money {dur(secs_in[i])} before paying out"
    if name == "Pass-through account": return f"Sender moved {s_out72[i]:.0f} payments out and {s_in72[i]:.0f} in over 72h"
    if name == "New payee": return "First payment from this sender to this receiver"
    if name == "High velocity": return f"Sender made {Fv('s_out_1h')[i]:.0f} payments in the hour before"
    if name == "Network hub": return f"Receiver is a network hub ({10 ** r_pr[i]:.0f}x average PageRank)"
    if name == "Night-time": return f"Made at {df.at[i, 'ts']:%H:%M}"
    if name == "Large amount": return f"${amt_usd[i]:,.0f}, in the top 1% of amounts"
    if name == "Unusual for sender": return f"{10 ** (log_amt[i] - s_avg[i]):.0f}x the sender's average payment"
    if name == "Dormant reactivation": return f"Sender idle {dur(secs_out[i])} before this payment"
    if name == "Cross-currency": return f"Paid in {df.at[i, 'cur_paid']}, received in {df.at[i, 'cur_recv']}"
    if name == "Cross-bank": return "Sender and receiver at different banks"
    return name


TYP_SIGNS = {ty: {i[0] for i in INDICATORS if ty in i[4]} - {"New payee"} for ty in NAMED}

BUDGETS = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000, 3000]


# ----------------------------------------------------------------------------- version timeline
# One progression from the launch version. Each test day, once its labels are in:
#   1. scheduled retrain: the live recipe on the 4 days before that day. Data is assumed clean, so it always goes live;
#      what it changed (performance and drift on the day, feature importance) is recorded against the model it replaces;
#   2. model change: the next change in CHANGES, on top of the live recipe, trained on the same 4 days, judged on that
#      day against the live model and promoted only if it meets its criteria.
# The live model then scores the next day. The graph (PageRank) uses every day before the day judged.
if LIVE:
    WINDOW_DAYS, PSI_LIMIT = 4, 0.25
    budget = int(json.load(open(RESULTS / "dashboard" / "kpis.json"))["rows"][0]["default_budget_per_day"])
    dates = df["date"].to_numpy()
    DATA_SHA = sha256_file(trans_path)

    # the launch model as saved, scored with the graph it was built on
    pkl = RESULTS / "runs" / LIVE["run_id"] / "model.pkl"
    assert sha256_file(pkl)[:16] == LIVE["model_sha"], "launch model file does not match the run log"
    launch = GBoost.__new__(GBoost)
    launch.m, launch.cols, launch.train = pickle.loads(pkl.read_bytes()), FEATURES, tr
    launch.X = launch.raw = feature_matrix(FEATURES)
    frames = {None: F, 3 * DAY: build_features(3 * DAY)}

    def set_graph(rows):
        prl = pagerank_log(rows)
        for fr in frames.values():
            fr["s_pagerank"], fr["r_pagerank"] = prl[S], prl[R]

    def fit(rc, rows):
        fr = frames[rc["window"]]
        cols = list(fr.columns)
        if rc["model"] == "logreg":
            m = LogReg(cols, y, frame=fr, train=rows)
            m.raw = feature_matrix(cols, fr)
            return m
        return GBoost(cols, y, params=rc["params"], n_iter=rc["trees"], frame=fr, train=rows)

    def day_stats(m, d):
        rows = dates == d
        s_ = m.proba(rows)
        yy = y[rows]
        worst, every, binned = (0.0, ""), [], []
        for j, c in enumerate(m.cols):
            if c in CAT or c in CALENDAR:
                continue
            ref, cur = m.raw[m.train, j], m.raw[rows, j]
            ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
            if len(ref) and len(cur):
                v = psi(ref, cur)
                every.append((c, v))
                binned.append((c, psi_bins(ref, cur)))
                worst = max(worst, (v, LABEL[c]))
        return dict(pr_auc=average_precision_score(yy, s_), caught=int(yy[np.argsort(-s_, kind="stable")[:budget]].sum()),
                    psi=worst[0], psi_feature=worst[1], psi_all=every, bins_all=binned)

    def importance(m, d):
        """Mean |contribution| of each feature on a fixed sample of day d, largest first."""
        idx = np.flatnonzero(dates == d)
        idx = np.sort(np.random.default_rng(SEED).choice(idx, min(5000, len(idx)), replace=False))
        sv, _ = m.contrib(idx)
        v = np.abs(sv).mean(axis=0)
        return [[m.cols[j], float(v[j])] for j in np.argsort(-v, kind="stable")]

    def shifts(imp, ref, n=4):
        """The largest rank moves among each model's top 10, plus features added or removed."""
        r1 = {f: i + 1 for i, (f, _) in enumerate(imp)}
        r0 = {f: i + 1 for i, (f, _) in enumerate(ref)}
        top = [f for f in r1 if r1[f] <= 10 or r0.get(f, 99) <= 10]
        moved = sorted((f for f in top if f in r0 and r0[f] != r1[f]), key=lambda f: -abs(r0[f] - r1[f]))[:n]
        out = [f"{LABEL[f]} #{r0[f]} to #{r1[f]}" for f in moved]
        out += [f"{LABEL[f]} new at #{r1[f]}" for f in top if f not in r0][:2]
        return out

    live, frozen, live_ver = launch, launch, "v1.0"
    tries = {}   # refresh attempts per recipe, so names never repeat
    live_rc = dict(name="v1.0", model="gboost", window=None, params=LIVE["params"], trees=int(LIVE["trees"]),
                   trained_on=f"{days[BURN_IN]} to {days[-N_TEST - N_VALID - 1]}")
    steps = [{"step": 0, "date": valid_days[-1], "kind": "Launch", "version": "v1.0", "change": CFG["change"],
              "reason": CFG["reason"], "trained_on": live_rc["trained_on"], "judged_on": f"{valid_days[0]} to {valid_days[-1]}",
              "compared_with": None, "pr_auc": LIVE["valid_pr_auc"], "live_pr_auc": None, "caught": None, "live_caught": None,
              "psi": None, "psi_name": None, "live_psi": None, "live_psi_name": None, "rule": "full validation",
              "decision": "Adopted", "decision_note": f"Launched after full validation: {LIVE['tests_passed']} of "
              f"{LIVE['tests_total']} tests passed, validation PR-AUC {LIVE['valid_pr_auc']:.3f}. See its report.",
              "model": "Gradient boosting", "params": live_rc["params"], "trees": live_rc["trees"], "features": len(FEATURES),
              "feature_list": FEATURES, "search": None, "model_sha": LIVE["model_sha"], "report": LIVE["run_id"]}]

    def judge(kind, version, rc, m, d, a, a_imp, change, why, gain=None, search=None):
        """Candidate vs the live model on day d; logs the step. gain None = scheduled retrain, always promoted."""
        c = day_stats(m, d)
        imp = importance(m, d)
        moved = shifts(imp, a_imp)
        if gain is None:
            decision, rule = "Adopted", "scheduled retrain"
            note = (f"Scheduled retrain, promoted. On {d}: PR-AUC {c['pr_auc']:.3f} vs {a['pr_auc']:.3f} for {live_ver}; "
                    f"max feature PSI {c['psi']:.2f} vs {a['psi']:.2f}.")
        else:
            ok1, ok2 = c["pr_auc"] >= a["pr_auc"] + gain, c["psi"] <= max(a["psi"], PSI_LIMIT)
            decision = "Adopted" if ok1 and ok2 else "Rejected"
            rule = "must not be lower" if gain == 0 else f"needs +{gain:g}" if gain > 0 else f"may fall {-gain:g}"
            note = (f"PR-AUC on {d} {c['pr_auc']:.3f} vs {a['pr_auc']:.3f} for {live_ver} ({rule}): {'ok' if ok1 else 'not enough'}. "
                    f"Max feature PSI {c['psi']:.2f} vs {a['psi']:.2f}: {'ok' if ok2 else 'worse'}.")
        mp = OUT / f"model_{version}.pkl"
        mp.write_bytes(m.dump())
        steps.append({"step": len(steps), "date": d, "kind": kind, "version": version, "change": change, "reason": why,
                      "trained_on": rc["trained_on"], "judged_on": d, "compared_with": live_ver,
                      "pr_auc": c["pr_auc"], "live_pr_auc": a["pr_auc"], "caught": c["caught"], "live_caught": a["caught"],
                      "psi": c["psi"], "psi_name": c["psi_feature"], "live_psi": a["psi"], "live_psi_name": a["psi_feature"],
                      "rule": rule, "decision": decision, "decision_note": note, "model": m.name, "params": rc["params"],
                      "trees": rc["trees"], "features": len(m.cols), "feature_list": m.cols, "search": search,
                      "importance": imp, "live_importance": a_imp, "shifts": moved,
                      "model_sha": sha256_file(mp)[:16], "report": RUN_ID})
        log("step", version, kind, decision, note, "importance shifts:", moved)
        return decision == "Adopted", c, imp

    todo, day_rows = list(CHANGES), []
    live_p, cut, record, live_ref = np.full(n, np.nan), {}, {}, va

    def kth(scores, k):
        s_ = np.sort(scores)[::-1]
        return s_[min(max(int(k), 1), len(s_)) - 1]
    for d in test_days:
        a = day_stats(live, d)   # the morning: the live model scores the day
        a_imp = importance(live, d)
        b = a if frozen is live else day_stats(frozen, d)
        day_rows.append({"date": d, "live_version": live_ver, "transactions": int((dates == d).sum()),
                         "laundering": int(y[dates == d].sum()), "budget": budget,
                         **{f"live_{k_}": v for k_, v in a.items() if k_ not in ("psi_all", "bins_all")},
                         **{f"frozen_{k_}": v for k_, v in b.items() if k_ not in ("psi_all", "bins_all")}})
        # the live record: every transfer of the day scored by the model live that morning, with that model's cut-off
        # for each budget set on the days it was last assessed on (validation for v1.0, its assessment day after that)
        rd = dates == d
        live_p[rd] = live.proba(rd)
        ref_p = live.proba(live_ref)
        n_ref = len(np.unique(dates[live_ref]))
        cut[d] = {b_: kth(ref_p, b_ * n_ref) for b_ in BUDGETS}
        record[d] = dict(model=live, version=live_ver, ref_scores=ref_p, psi_all=a["psi_all"], bins_all=a["bins_all"])
        log("day", d, live_ver, a, "never changed", b)
        k = days.index(d)
        tdays = days[k - WINDOW_DAYS:k]
        rows = np.isin(dates, tdays)
        set_graph(dates < d)
        # 1. scheduled retrain: same recipe, newer days; always promoted
        tries[live_rc["name"]] = tries.get(live_rc["name"], 0) + 1
        ver = f"{live_rc['name']}.{tries[live_rc['name']]}"
        rc = dict(live_rc, trained_on=f"{tdays[0]} to {tdays[-1]}")
        why = f"Scheduled daily retrain on the latest {WINDOW_DAYS} days."
        if a["psi"] >= PSI_LIMIT:
            why += f" The live model's drift was at breach ({a['psi_feature']} PSI {a['psi']:.2f})."
        m = fit(rc, rows)
        _, c, imp = judge("Data refresh", ver, rc, m, d, a, a_imp, f"Retrained on {tdays[0]} to {tdays[-1]}", why)
        live, live_rc, live_ver, a, a_imp, live_ref = m, rc, ver, c, imp, dates == d
        # 2. model change: the next one on the list, on top of the live recipe, same days
        if not todo:
            continue
        ver, change, why, gain = todo.pop(0)
        rc = dict(live_rc, name=ver, trained_on=f"{tdays[0]} to {tdays[-1]}")
        search = None
        if ver == "v1.1":
            rc["window"] = 3 * DAY
        elif ver == "v1.2":   # each setting trained on the first 3 days, scored on the 4th; the best refit on all 4
            assert rc["model"] == "gboost"
            fr = frames[rc["window"]]
            grid = [rc["params"]] + [g for g in GRID if g != rc["params"]]
            s_ = GBoost.tuned(list(fr.columns), y, grid, frame=fr, train=np.isin(dates, tdays[:-1]), valid=dates == tdays[-1])
            rc["params"], rc["trees"], search = s_.params, s_.trees, s_.search
            del s_
        elif ver == "v1.3":
            rc.update(model="logreg", params=None, trees=None)
        m = fit(rc, rows)
        ok, c, imp = judge("Model change", ver, rc, m, d, a, a_imp, change, why, gain, search)
        if ok:
            live, live_rc, live_ver, a, a_imp, live_ref = m, rc, ver, c, imp, dates == d
        del m

    # ---- the live record, evaluated the way the launch was
    n_va = len(valid_days)
    launch_kpi = json.load(open(RESULTS / "dashboard" / "kpis.json"))["rows"][0]

    def live_flags(b_):
        f_ = np.zeros(n, bool)
        for d_ in test_days:
            rd_ = dates == d_
            f_[rd_] = live_p[rd_] >= cut[d_][b_]
        return f_

    def outcome(flag, m_):
        yy, fl = y[m_], flag[m_]
        tp = int((fl & (yy == 1)).sum()); fp = int((fl & (yy == 0)).sum()); fn = int((~fl & (yy == 1)).sum())
        return dict(alerts=int(fl.sum()), tp=tp, fp=fp, fn=fn, tn=int(len(yy) - tp - fp - fn),
                    precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None)

    op_rows = []
    for b_ in BUDGETS:
        for meth, fl in (("model", live_flags(b_)), ("rules", rule_score >= kth(rule_score[va], b_ * n_va))):
            r_ = outcome(fl, te)
            op_rows.append({"method": meth, "budget_per_day": b_,
                            "test_alerts_per_day": r_["alerts"] / len(test_days), "test_alerts": r_["alerts"],
                            "precision": r_["precision"], "recall": r_["recall"], "caught": r_["tp"], "missed": r_["fn"],
                            "false_alarms": r_["fp"]})
    write_dataset("live_operating_points", op_rows, "The live record (each test day scored by the model live that morning, "
                  "with that model's cut-off set on the days it was last assessed on) at each daily budget, and the baseline "
                  "rules with their cut-off set on validation.")
    flag_l = live_flags(budget)
    flag_rl = rule_score >= kth(rule_score[va], budget * n_va)
    ol = outcome(flag_l, te)
    kpi_l = dict(launch_kpi)
    kpi_l.update({"model_alerts": ol["alerts"], "model_alerts_per_day": ol["alerts"] / len(test_days),
                  "model_precision": ol["precision"], "model_recall": ol["recall"], "model_caught": ol["tp"],
                  "model_missed": ol["fn"], "model_false_alarms": ol["fp"], "model_true_negatives": ol["tn"],
                  "model_pr_auc": average_precision_score(y[te], live_p[te]), "model_roc_auc": roc_auc_score(y[te], live_p[te]),
                  "launch_pr_auc": launch_kpi["model_pr_auc"], "live_versions": [record[d_]["version"] for d_ in test_days],
                  "current_version": live_ver})
    write_dataset("live_kpis", [kpi_l], "Headline numbers for the live record at the default budget; baseline rules as at launch.")
    log("live record", {k_: kpi_l[k_] for k_ in ("model_alerts_per_day", "model_recall", "model_precision", "model_pr_auc")})

    daily_l, drift_l = [], []
    for d_ in test_days:
        rd_ = dates == d_
        yy, fm_, fr_ = y[rd_], flag_l[rd_], flag_rl[rd_]
        tp = int((fm_ & (yy == 1)).sum())
        daily_l.append({"date": d_, "period": "Test (live)", "version": record[d_]["version"], "transactions": int(rd_.sum()),
                        "laundering": int(yy.sum()), "model_alerts": int(fm_.sum()), "model_caught": tp,
                        "model_precision": tp / fm_.sum() if fm_.sum() else None, "model_recall": tp / yy.sum() if yy.sum() else None,
                        "rules_alerts": int(fr_.sum()), "rules_recall": int((fr_ & (yy == 1)).sum()) / yy.sum() if yy.sum() else None,
                        "score_psi": psi(record[d_]["ref_scores"], live_p[rd_]), "cutoff": float(cut[d_][budget])})
        drift_l += [{"date": d_, "feature": c_, "label": LABEL[c_], "psi": v_, "version": record[d_]["version"], "role": "live"}
                    for c_, v_ in record[d_]["psi_all"]]
    # the current model has no live day yet; its drift on the last test day (its assessment day, not in its training days)
    cur_stats = day_stats(live, test_days[-1])
    drift_l += [{"date": test_days[-1], "feature": c_, "label": LABEL[c_], "psi": v_, "version": live_ver, "role": "current"}
                for c_, v_ in cur_stats["psi_all"]]
    bins_l = [{"date": d_, "version": record[d_]["version"], "role": "live", "feature": c_, "label": LABEL[c_], **b_}
              for d_ in test_days for c_, bl in record[d_]["bins_all"] for b_ in bl]
    bins_l += [{"date": test_days[-1], "version": live_ver, "role": "current", "feature": c_, "label": LABEL[c_], **b_}
               for c_, bl in cur_stats["bins_all"] for b_ in bl]
    write_dataset("live_feature_bins", bins_l, "Live record: for each numeric feature and test day, the reference deciles (the "
                  "live model's training days), each side's share and each bin's contribution to the PSI.")
    edges_s = np.arange(-7.0, 0.001, 0.25)
    score_l = []
    for d_ in test_days:
        rd_ = dates == d_
        cur_ = np.log10(np.clip(live_p[rd_], 1e-7, 1.0))
        ref_ = np.log10(np.clip(record[d_]["ref_scores"], 1e-7, 1.0))
        hc, hr = np.histogram(cur_, edges_s)[0], np.histogram(ref_, edges_s)[0]
        hl = np.histogram(cur_[y[rd_] == 1], edges_s)[0]
        score_l += [{"date": d_, "version": record[d_]["version"], "lo": float(edges_s[k_]), "hi": float(edges_s[k_ + 1]),
                     "share": hc[k_] / len(cur_), "ref_share": hr[k_] / len(ref_), "laundering": int(hl[k_])}
                    for k_ in range(len(edges_s) - 1)]
    write_dataset("live_score_bins", score_l, "Live record: distribution of log10 model scores each test day against the scores "
                  "on the days the live model's cut-off was set, with the laundering transfers in each bin.")
    write_dataset("live_daily", daily_l, "Live record per test day: the model live that morning, volume, alerts, detection, and "
                  "drift of its scores against the days its cut-off was set on.")
    write_dataset("live_feature_drift", drift_l, "Live record: PSI of each numeric feature per test day, against the training days "
                  "of the model live that morning (role 'live'); and for the current model on the last test day (role 'current').")
    pt_, yt_ = live_p[te], y[te]
    edges = np.array([0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 + 1e-9])
    idx_ = np.clip(np.searchsorted(edges, pt_, side="right") - 1, 0, len(edges) - 2)
    cal_l = [{"bin": f"{edges[b_]:g} to {min(edges[b_ + 1], 1):g}", "mean_predicted": pt_[idx_ == b_].mean(),
              "observed_rate": yt_[idx_ == b_].mean(), "n": int((idx_ == b_).sum()), "laundering": int(yt_[idx_ == b_].sum())}
             for b_ in range(len(edges) - 1) if (idx_ == b_).any()]
    write_dataset("live_calibration", cal_l, "Live record calibration: transfers grouped by predicted probability; mean prediction "
                  "vs the share that really was laundering.")
    lab_ = df["typology"].fillna("").to_numpy()
    typ_l = []
    for ty in sorted(set(lab_[te & (y == 1)])):
        m_ = te & (y == 1) & (lab_ == ty)
        typ_l.append({"typology": ty.replace("UNATTRIBUTED", "Not in a named pattern"), "laundering_txns": int(m_.sum()),
                      "model_caught": int((m_ & flag_l).sum()), "model_recall": (m_ & flag_l).sum() / m_.sum(),
                      "rules_caught": int((m_ & flag_rl).sum()), "rules_recall": (m_ & flag_rl).sum() / m_.sum()})
    typ_l.sort(key=lambda r_: -r_["laundering_txns"])
    write_dataset("live_typology_coverage", typ_l, "Live record: test laundering by typology and how many each method flags at the default budget.")
    seg_l = []
    for dim, col in {"Payment format": df["fmt"].astype(str).to_numpy(),
                     "Bank": np.where(df["from_bank"] == df["to_bank"], "Same bank", "Cross bank"),
                     "Currency": np.where(df["cur_paid"] != df["cur_recv"], "Cross-currency", "Single currency")}.items():
        for segv in sorted(set(col[te])):
            m_ = te & (col == segv)
            yy, fm_ = y[m_], flag_l[m_]
            tp = int((fm_ & (yy == 1)).sum())
            seg_l.append({"dimension": dim, "segment": segv, "transactions": int(m_.sum()), "laundering": int(yy.sum()),
                          "alerts": int(fm_.sum()), "caught": tp, "precision": tp / fm_.sum() if fm_.sum() else None,
                          "recall": tp / yy.sum() if yy.sum() else None})
    write_dataset("live_segments", seg_l, "Live record performance by segment at the default budget.")

    # the current model's explanations: SHAP on 20,000 transfers of the last test day (not in its training days)
    rng_ = np.random.default_rng(SEED)
    last = np.flatnonzero(dates == test_days[-1])
    smp = np.sort(rng_.choice(last, size=min(20000, len(last)), replace=False))
    phi_, _ = live.contrib(smp)
    mabs = np.abs(phi_).mean(axis=0)
    order_ = np.argsort(-mabs)
    glob_l = [{"feature": live.cols[j], "label": LABEL[live.cols[j]], "group": GROUP.get(live.cols[j], "Velocity"),
               "mean_abs_shap": float(mabs[j]), "rank": r_ + 1} for r_, j in enumerate(order_)]
    write_dataset("live_shap_global", glob_l, f"Feature importance of the current model {live_ver}: mean |SHAP value| (log-odds) "
                  f"over 20,000 transfers of {test_days[-1]}.")
    sub_ = rng_.choice(len(smp), size=min(400, len(smp)), replace=False)
    pts_l = []
    for j in order_[:8]:
        vals = live.raw[smp[sub_], j].astype(float)
        rk_ = pd.Series(vals).rank(pct=True).to_numpy()
        pts_l += [{"feature": live.cols[j], "label": LABEL[live.cols[j]], "value_pct": None if np.isnan(vals[k_]) else rk_[k_],
                   "shap": float(phi_[sub_[k_], j])} for k_ in range(len(sub_))]
    write_dataset("live_shap_points", pts_l, f"Beeswarm data for the current model {live_ver}: per top-8 feature, 400 transfers' "
                  "SHAP value and the feature value's percentile.")

    # alert queue: every alert of the live record at the default budget, each explained by the model live on its day
    al = np.where(te & flag_l)[0]
    q_idx = al[np.argsort(-live_p[al], kind="stable")]
    day_sorted = {d_: np.sort(live_p[dates == d_]) for d_ in test_days}
    phi_q = {}
    for d_ in test_days:
        ii_ = q_idx[dates[q_idx] == d_]
        if len(ii_):
            ph_, bs_ = record[d_]["model"].contrib(ii_)
            for k_, ii in enumerate(ii_):
                phi_q[ii] = (ph_[k_], bs_)

    def raw_value(mod, ii, j):
        c_ = mod.cols[j]
        if c_ in CAT:
            return F[c_].iloc[ii]
        v_ = float(mod.raw[ii, j])
        return float("nan") if np.isnan(v_) else v_

    queue_l, local_l = [], []
    for n_, ii in enumerate(q_idx):
        aid = f"A-{n_ + 1:03d}"
        d_ = dates[ii]
        mod = record[d_]["model"]
        ph, base = phi_q[ii]
        trig = [IND_NAMES[j] for j in np.where(IND[ii])[0]]
        match = sorted(((ty, len(TYP_SIGNS[ty] & set(trig)) / len(TYP_SIGNS[ty])) for ty in NAMED if TYP_SIGNS[ty]),
                       key=lambda z: -z[1])
        reasons = [reason(mod.cols[j], raw_value(mod, ii, j), {"amount_usd": amt_usd[ii]}) for j in np.argsort(-ph) if ph[j] > 0][:3]
        feats = {f"f_{c_}": (str(F[c_].iloc[ii]) if c_ in CAT else raw_value(mod, ii, j_)) for j_, c_ in enumerate(mod.cols)}
        queue_l.append({"alert_id": aid, "time": df.at[ii, "ts"].strftime("%Y-%m-%d %H:%M"), "version": record[d_]["version"],
                        "date": d_, **feats,
                        "sender": f"{df.at[ii, 'from_bank']}-{df.at[ii, 'from_acct'][:4]}…",
                        "receiver": f"{df.at[ii, 'to_bank']}-{df.at[ii, 'to_acct'][:4]}…",
                        "amount_usd": amt_usd[ii], "payment_currency": df.at[ii, "cur_paid"], "format": df.at[ii, "fmt"],
                        "score": live_p[ii], "outcome": "Laundering" if y[ii] == 1 else "Not laundering",
                        "typology": (df.at[ii, "typology"] if isinstance(df.at[ii, "typology"], str) else "—"),
                        "reason_1": reasons[0] if len(reasons) > 0 else "", "reason_2": reasons[1] if len(reasons) > 1 else "",
                        "reason_3": reasons[2] if len(reasons) > 2 else "",
                        "indicators": trig, "grounds": [ground_text(nm, ii) for nm in trig],
                        "consistent_with": [ty for ty, sc in match[:2] if sc > 0],
                        "top_pct": 1 - np.searchsorted(day_sorted[d_], live_p[ii], side="left") / len(day_sorted[d_])})
        order_l = np.argsort(-np.abs(ph))[:8]
        for rnk, j in enumerate(order_l):
            c_ = mod.cols[j]
            v_ = raw_value(mod, ii, j)
            vtxt = str(v_) if c_ in CAT else ("missing" if math.isnan(v_) else f"{v_:,.3g}")
            local_l.append({"alert_id": aid, "rank": rnk + 1, "feature": c_, "label": LABEL[c_], "value": vtxt,
                            "shap": float(ph[j]), "base_value": float(base), "score_logit": float(base + ph.sum())})
        local_l.append({"alert_id": aid, "rank": 9, "feature": "other", "label": "All other features", "value": "",
                        "shap": float(ph.sum() - ph[order_l].sum()), "base_value": float(base), "score_logit": float(base + ph.sum())})
    write_dataset("live_alert_queue", queue_l, "Every alert of the live record at the default budget, each explained by the model "
                  "live on its day: feature values, top 3 SHAP reasons, red flags (grounds for suspicion), matching typologies.")
    write_dataset("live_shap_local", local_l, "Per alert in the live queue: the 8 largest SHAP contributions of the model live "
                  "that day, plus 'all other features'.")

    write_dataset("versions", steps, "Every version in order: the launch, then each test day a scheduled retrain (always promoted, "
                  "with what it changed) and one model change, judged on that day against the live model. Importance: mean "
                  "|contribution| per feature on a fixed sample of the day, for the candidate and the model it replaces.")
    write_dataset("version_days", day_rows, f"Each test day scored by the model live that morning, and by v1.0 never changed: "
                  f"PR-AUC, laundering caught in the day's top {budget}, largest feature PSI (the day vs the model's training days).")
    L = [f"# Version timeline: {RUN_ID}", "",
         f"- Starts from the launch version v1.0 ({LIVE['run_id']}, model {LIVE['model_sha']}), fully validated: see its report.",
         f"- Each test day, once its labels are in: a scheduled retrain (the live recipe on the {WINDOW_DAYS} days before it). "
         "Data is assumed clean, so it always goes live; what it changed is recorded. Then one model change, trained on the "
         "same days and judged on that day against the live model. The live model then scores the next day.",
         "- Model changes, rule 1: PR-AUC on the day must meet the change's own allowance against the live model.",
         f"- Model changes, rule 2: the largest feature PSI (the day vs the model's own training days) must be no worse than the live model's, or under {PSI_LIMIT}.",
         f"- Generated {GENERATED}. Code {CODE_SHA[:16]}, data {DATA_SHA[:16]}.", "", "## Steps", ""]
    OUTCOME = {"Adopted": "Promoted", "Rejected": "Not promoted"}
    for r in steps[1:]:
        L.append(f"- {r['date']} · {r['kind']} · {r['version']}: {r['change']}. Why: {r['reason']} Trained on {r['trained_on']}. "
                 f"**{OUTCOME[r['decision']]}**. {r['decision_note']} Model {r['model_sha']}.")
        if r["shifts"]:
            L.append(f"  - Importance vs {r['compared_with']}: " + "; ".join(r["shifts"]) + ".")
        if r["search"]:
            L += [f"  - {'CHOSEN ' if g['chosen'] else ''}learning_rate {g['learning_rate']:g}, max_leaf_nodes {g['max_leaf_nodes']}, "
                  f"min_samples_leaf {g['min_samples_leaf']}, {g['trees']} trees: {g['valid_pr_auc']:.3f}" for g in r["search"]]
    L += ["", f"## Test days (top {budget} of each day reviewed)", ""]
    L += [f"- {r['date']}: live {r['live_version']} PR-AUC {r['live_pr_auc']:.3f}, caught {r['live_caught']} of {r['laundering']}, "
          f"max PSI {r['live_psi']:.2f}; v1.0 never changed PR-AUC {r['frozen_pr_auc']:.3f}, caught {r['frozen_caught']}, "
          f"max PSI {r['frozen_psi']:.2f}." for r in day_rows]
    L += ["", f"- Live at the end: {live_ver}.", "", f"## Live record (top {budget} a day)", "",
          f"- Each test day scored by the model live that morning ({', '.join(kpi_l['live_versions'])}), with that model's cut-off "
          "set on the days it was last assessed on.",
          f"- {kpi_l['model_alerts_per_day']:.0f} alerts a day, {kpi_l['model_recall']:.0%} of laundering detected, "
          f"{kpi_l['model_precision']:.0%} of alerts laundering, PR-AUC {kpi_l['model_pr_auc']:.3f} "
          f"(v1.0 unchanged {kpi_l['launch_pr_auc']:.3f}).", "", "## Limits", "",
          "- Each model-change decision rests on one day (about 500 laundering transfers): this shows the process, not that it is stable.",
          "- Labels are assumed to arrive, clean, before the next step. In a bank, investigation outcomes take weeks.",
          "- Here a model change is judged by two checks on one day. In a bank it would get the full validation that v1.0 had "
          "before going live."]
    report = "\n".join(L) + "\n"
    (OUT / "report.md").write_text(report)
    (RESULTS / "reports").mkdir(exist_ok=True)
    (RESULTS / "reports" / f"{RUN_ID}.md").write_text(report)
    for name in ("versions", "version_days", "live_operating_points", "live_kpis", "live_daily", "live_feature_drift",
                 "live_calibration", "live_typology_coverage", "live_segments", "live_shap_global", "live_shap_points",
                 "live_alert_queue", "live_shap_local", "live_feature_bins", "live_score_bins"):
        shutil.copy(OUT / f"{name}.json", RESULTS / "dashboard" / f"{name}.json")
    log("done", RUN_ID, "live", live_ver)
    raise SystemExit(0)

MODEL_CLASS = GBoost
log("training", MODEL_CLASS.name, int(tr.sum()), "rows, positives", int(y[tr].sum()))
MDL = GBoost(FEATURES, y, params=CFG["params"])
best_iter = MDL.trees
model_path = OUT / "model.pkl"
model_path.write_bytes(MDL.dump())
model_sha = sha256_file(model_path)
p = MDL.proba()
log("model trained, trees", best_iter)

ap = {"model": {}, "rules": {}}
for name, sc in [("model", p), ("rules", rule_score)]:
    for sname, m in [("valid", va), ("test", te)]:
        ap[name][sname] = (average_precision_score(y[m], sc[m]), roc_auc_score(y[m], sc[m]))
log("AP/AUC", ap)

# ----------------------------------------------------------------------------- operating points
days_va = df.loc[va, "date"].nunique()
days_te = df.loc[te, "date"].nunique()


def thr_for_budget(score_va, budget):
    k = int(budget * days_va)
    s = np.sort(score_va)[::-1]
    k = min(max(k, 1), len(s))
    return s[k - 1]


def at_threshold(score, m, thr):
    flag = score[m] >= thr
    yy = y[m]
    tp = int((flag & (yy == 1)).sum()); fp = int((flag & (yy == 0)).sum()); fn = int((~flag & (yy == 1)).sum())
    return dict(alerts=int(flag.sum()), tp=tp, fp=fp, fn=fn, tn=int(len(yy) - tp - fp - fn),
                precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None)


curve_rows, f1_va = [], {}
for b in BUDGETS:
    for name, sc in [("model", p), ("rules", rule_score)]:
        thr = thr_for_budget(sc[va], b)
        v = at_threshold(sc, va, thr)
        r = at_threshold(sc, te, thr)
        if name == "model" and v["precision"] is not None and v["recall"]:
            f1_va[b] = 2 * v["precision"] * v["recall"] / (v["precision"] + v["recall"])
        curve_rows.append({"method": name, "budget_per_day": b, "threshold": thr,
                           "test_alerts_per_day": r["alerts"] / days_te, "test_alerts": r["alerts"],
                           "precision": r["precision"], "recall": r["recall"], "caught": r["tp"],
                           "missed": r["fn"], "false_alarms": r["fp"],
                           "valid_precision": v["precision"], "valid_recall": v["recall"]})
DEFAULT_BUDGET = max(f1_va, key=f1_va.get)
thr_m = thr_for_budget(p[va], DEFAULT_BUDGET)
thr_r = thr_for_budget(rule_score[va], DEFAULT_BUDGET)
op_m = at_threshold(p, te, thr_m)
op_r = at_threshold(rule_score, te, thr_r)
flag_m = p >= thr_m
flag_r = rule_score >= thr_r
log("default budget", DEFAULT_BUDGET, "model", op_m, "rules", op_r)
write_dataset("operating_points", curve_rows,
              "For each daily alert budget: the threshold set on the validation period, and the result on the test period, for the ML model and the rules engine.")

# ----------------------------------------------------------------------------- KPIs
kpi = {
    "test_period": f"{df.loc[te, 'date'].min()} to {df.loc[te, 'date'].max()}",
    "test_days": days_te, "test_transactions": int(te.sum()), "test_laundering": int(y[te].sum()),
    "laundering_rate_pct": 100 * y[te].mean(),
    "default_budget_per_day": DEFAULT_BUDGET,
    "model_alerts": op_m["alerts"], "model_alerts_per_day": op_m["alerts"] / days_te,
    "model_precision": op_m["precision"], "model_recall": op_m["recall"], "model_caught": op_m["tp"],
    "model_missed": op_m["fn"], "model_false_alarms": op_m["fp"], "model_true_negatives": op_m["tn"],
    "model_pr_auc": ap["model"]["test"][0], "model_roc_auc": ap["model"]["test"][1],
    "rules_alerts": op_r["alerts"], "rules_alerts_per_day": op_r["alerts"] / days_te, "rules_precision": op_r["precision"], "rules_recall": op_r["recall"],
    "rules_caught": op_r["tp"], "rules_pr_auc": ap["rules"]["test"][0], "rules_roc_auc": ap["rules"]["test"][1],
    "valid_pr_auc": ap["model"]["valid"][0], "baseline_pr_auc": y[te].mean(),
}
write_dataset("kpis", [kpi], "Headline numbers for the test period at the default alert budget (chosen on validation to maximise F1).")

# ----------------------------------------------------------------------------- curves
pr_rows = []
for name, sc in [("model", p), ("rules", rule_score)]:
    prec, rec, _ = precision_recall_curve(y[te], sc[te])
    grid = np.linspace(0, 1, 101)
    for g in grid:
        ok = rec >= g
        pr_rows.append({"method": name, "recall": float(g), "precision": float(prec[ok].max()) if ok.any() else None})
write_dataset("pr_curve", pr_rows, "Precision-recall curve on the test period (best precision at each recall level), model vs rules.")

cal_rows = []
pt, yt = p[te], y[te]
edges = np.array([0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 + 1e-9])
idx = np.clip(np.searchsorted(edges, pt, side="right") - 1, 0, len(edges) - 2)
for b in range(len(edges) - 1):
    m = idx == b
    if m.sum():
        cal_rows.append({"bin": f"{edges[b]:g} to {min(edges[b + 1], 1):g}", "mean_predicted": pt[m].mean(),
                         "observed_rate": yt[m].mean(), "n": int(m.sum()), "laundering": int(yt[m].sum())})
write_dataset("calibration", cal_rows, "Calibration on the test days: transfers grouped by predicted probability; mean prediction vs the share that really was laundering.")

# ----------------------------------------------------------------------------- tuning curves (launch model)
# ROC on validation and test (kept dense at low false-positive rates, where an alert budget operates), and alert
# volume, detection and precision against the probability threshold; the chosen threshold gives the default budget
# on validation.
roc_rows = []
for sname, m in (("valid", va), ("test", te)):
    fpr_, tpr_, thr_ = roc_curve(y[m], p[m])
    keep = np.unique(np.concatenate([np.searchsorted(fpr_, np.logspace(-6, 0, 300)), [0, len(fpr_) - 1]]).clip(0, len(fpr_) - 1))
    roc_rows += [{"split": sname, "fpr": float(fpr_[i]), "tpr": float(tpr_[i]), "threshold": float(min(thr_[i], 1.0))} for i in keep]
write_dataset("roc_curve", roc_rows, "ROC curve of the launch model on the validation and test days.")
sweep = []
for t_ in np.unique(np.concatenate([np.logspace(-5, 0, 80), [thr_m]])):
    row = {"threshold": float(t_), "chosen": bool(t_ == thr_m)}
    for sname, m, nd in (("valid", va, days_va), ("test", te, days_te)):
        fl, yy = p[m] >= t_, y[m]
        tp, al = int((fl & (yy == 1)).sum()), int(fl.sum())
        row.update({f"{sname}_alerts_per_day": al / nd, f"{sname}_recall": tp / max(int(yy.sum()), 1),
                    f"{sname}_precision": tp / al if al else None, f"{sname}_fpr": (al - tp) / max(int((yy == 0).sum()), 1)})
    sweep.append(row)
write_dataset("threshold_sweep", sweep, "Launch model: alerts per day, detection, precision and false-positive rate at each "
              "probability threshold, on the validation and test days; 'chosen' is the threshold set for the default budget.")

# ----------------------------------------------------------------------------- daily performance + score drift
def band(v):
    return "green" if v < 0.1 else "amber" if v < 0.25 else "red"


daily = []
for dte, g in df[va | te].groupby("date"):
    ii = g.index.to_numpy()
    yy, fm, fr = y[ii], flag_m[ii], flag_r[ii]
    tp = int((fm & (yy == 1)).sum())
    daily.append({"date": dte, "period": "Test (live)" if dte in test_days else "Validation (reference)", "transactions": len(ii), "laundering": int(yy.sum()), "model_alerts": int(fm.sum()),
                  "model_caught": tp, "model_precision": tp / fm.sum() if fm.sum() else None,
                  "model_recall": tp / yy.sum() if yy.sum() else None, "rules_alerts": int(fr.sum()),
                  "rules_recall": int((fr & (yy == 1)).sum()) / yy.sum() if yy.sum() else None,
                  "score_psi": psi(p[va], p[ii])})
for r in daily:
    r["score_psi_band"] = band(r["score_psi"])
write_dataset("daily", daily, "Per validation and test day: volume, laundering, alerts, precision, recall, and drift (PSI) of the model score vs the validation period.")

ind_rows = []
for j, (name, logic, fields, hit, typs, feat) in enumerate(INDICATORS):
    row = {"indicator": name, "logic": logic, "fields": ", ".join(fields), "typologies": ", ".join(typs) or "General",
           "feature": feat if feat in FEATURES else None}
    for sname, m in (("train", tr), ("test", te)):
        h = hit & m
        ind_rate = y[h].mean() if h.sum() else None
        row[f"{sname}_flag_rate"] = h.sum() / m.sum()
        row[f"{sname}_rate"] = ind_rate
        row[f"{sname}_lift"] = ind_rate / y[m].mean() if ind_rate is not None else None
        row[f"{sname}_recall"] = (h & (y == 1)).sum() / max((m & (y == 1)).sum(), 1)
    ind_rows.append(row)
write_dataset("indicators", ind_rows, "Red-flag indicators: the yes/no test on ledger fields, the typologies each points to, and how much more often laundering occurs when it fires (lift), on the training days and the test days.")

lab_all = df["typology"].fillna("").to_numpy()
ti_rows = []
for ty in NAMED + ["UNATTRIBUTED", "Normal"]:
    m = tr & (y == 0) if ty == "Normal" else tr & (y == 1) & (lab_all == ty)
    if not m.sum():
        continue
    for j, ind in enumerate(INDICATORS):
        ti_rows.append({"typology": ty, "indicator": ind[0], "share": IND[m, j].mean(), "n": int(m.sum()),
                        "mapped": ty in ind[4]})
write_dataset("typology_indicators", ti_rows, "Training days: for laundering in each typology (and normal traffic for reference), the share of transactions where each indicator fires. 'mapped' marks the indicators the typology is expected to trigger.")

n_ind = IND.sum(axis=1)
combo = []
for c in range(7):
    m = te & ((n_ind == c) if c < 6 else (n_ind >= 6))
    combo.append({"indicators": str(c) if c < 6 else "6+", "transactions": int(m.sum()), "laundering": int(y[m].sum()),
                  "rate": y[m].mean() if m.sum() else None, "model_alerted": (flag_m & m).sum() / m.sum() if m.sum() else None,
                  "mean_score": p[m].mean() if m.sum() else None})
write_dataset("indicator_combos", combo, "Test days: transactions grouped by how many indicators fire at once; laundering rate, share the model alerts at the default budget, and mean model score.")

hourly = []
for h_ in range(24):
    m = tr & (hour_all == h_)
    hourly.append({"hour": h_, "transactions": int(m.sum()), "laundering": int(y[m].sum()), "rate": y[m].mean() if m.sum() else None})
write_dataset("hourly", hourly, "Training days: laundering rate by hour of day, the evidence behind the night-time indicator.")


day_scores = {d: np.sort(p[(df["date"] == d).to_numpy()]) for d in test_days}

# ----------------------------------------------------------------------------- SHAP (exact for both model types)
log("shap")
rng = np.random.default_rng(SEED)
te_idx = np.where(te)[0]
sample = rng.choice(te_idx, size=min(20000, len(te_idx)), replace=False)
phi_s, base_s = MDL.contrib(sample)
contrib = np.column_stack([phi_s, np.full(len(sample), base_s)])
phi = contrib[:, :-1]
mean_abs = np.abs(phi).mean(axis=0)
order = np.argsort(-mean_abs)
glob = [{"feature": FEATURES[j], "label": LABEL[FEATURES[j]], "group": GROUP[FEATURES[j]],
         "mean_abs_shap": float(mean_abs[j]), "rank": r + 1} for r, j in enumerate(order)]
write_dataset("shap_global", glob, "Global feature importance: mean |SHAP value| (log-odds) over 20,000 random test transactions.")

pts = []
top8 = [FEATURES[j] for j in order[:8]]
sub = rng.choice(len(sample), size=min(400, len(sample)), replace=False)
for f in top8:
    j = FEATURES.index(f)
    col = F[f].iloc[sample[sub]]
    if f in CAT:
        vals = col.cat.codes.to_numpy().astype(float)
    else:
        vals = col.to_numpy().astype(float)
    ranks = pd.Series(vals).rank(pct=True).to_numpy()
    for k in range(len(sub)):
        pts.append({"feature": f, "label": LABEL[f], "value_pct": None if np.isnan(vals[k]) else ranks[k],
                    "shap": float(phi[sub[k], j])})
write_dataset("shap_points", pts, "Beeswarm data: per top-8 feature, 400 test transactions' SHAP value and the feature value's percentile (colour).")

# ----------------------------------------------------------------------------- alert queue + local explanations
alerts = np.where(te & flag_m)[0]
queue_idx = rng.choice(alerts, size=min(60, len(alerts)), replace=False)
queue_idx = queue_idx[np.argsort(-p[queue_idx])]
phi_q, base_q = MDL.contrib(queue_idx)
contrib_q = np.column_stack([phi_q, np.full(len(queue_idx), base_q)])
queue, local = [], []
for n_, (ii, row_c) in enumerate(zip(queue_idx, contrib_q)):
    aid = f"A-{n_ + 1:03d}"
    trig = [IND_NAMES[j] for j in np.where(IND[ii])[0]]
    match = sorted(((ty, len(TYP_SIGNS[ty] & set(trig)) / len(TYP_SIGNS[ty])) for ty in NAMED if TYP_SIGNS[ty]),
                   key=lambda z: -z[1])
    info = {"amount_usd": amt_usd[ii]}
    ph = row_c[:-1]
    top = np.argsort(-ph)
    reasons = []
    for j in top:
        if ph[j] <= 0 or len(reasons) == 3:
            break
        v = F[FEATURES[j]].iloc[ii]
        v = None if (isinstance(v, float) and math.isnan(v)) else v
        reasons.append(reason(FEATURES[j], v if v is not None else float("nan"), info))
    queue.append({"alert_id": aid, "time": df.at[ii, "ts"].strftime("%Y-%m-%d %H:%M"),
                  "sender": f"{df.at[ii, 'from_bank']}-{df.at[ii, 'from_acct'][:4]}…",
                  "receiver": f"{df.at[ii, 'to_bank']}-{df.at[ii, 'to_acct'][:4]}…",
                  "amount_usd": amt_usd[ii], "payment_currency": df.at[ii, "cur_paid"], "format": df.at[ii, "fmt"],
                  "score": p[ii], "outcome": "Laundering" if y[ii] == 1 else "Not laundering",
                  "typology": (df.at[ii, "typology"] if isinstance(df.at[ii, "typology"], str) else "—"),
                  "reason_1": reasons[0] if len(reasons) > 0 else "", "reason_2": reasons[1] if len(reasons) > 1 else "",
                  "reason_3": reasons[2] if len(reasons) > 2 else "",
                  "indicators": trig, "grounds": [ground_text(nm, ii) for nm in trig],
                  "consistent_with": [ty for ty, sc in match[:2] if sc > 0],
                  "top_pct": 1 - np.searchsorted(day_scores[df.at[ii, "date"]], p[ii], side="left") / len(day_scores[df.at[ii, "date"]])})
    base = float(row_c[-1])
    order_l = np.argsort(-np.abs(ph))[:8]
    rest = float(ph.sum() - ph[order_l].sum())
    for rnk, j in enumerate(order_l):
        v = F[FEATURES[j]].iloc[ii]
        vtxt = str(v) if FEATURES[j] in CAT else ("missing" if (isinstance(v, float) and math.isnan(v)) else f"{float(v):,.3g}")
        local.append({"alert_id": aid, "rank": rnk + 1, "feature": FEATURES[j], "label": LABEL[FEATURES[j]],
                      "value": vtxt, "shap": float(ph[j]), "base_value": base, "score_logit": float(row_c.sum())})
    local.append({"alert_id": aid, "rank": 9, "feature": "other", "label": "All other features", "value": "",
                  "shap": rest, "base_value": base, "score_logit": float(row_c.sum())})
write_dataset("alert_queue", queue, "A random 60 of the test-period alerts at the default budget, sorted by score, with the top 3 SHAP reasons, the red-flag indicators that fired (grounds for suspicion) and the typologies they match best. 'Outcome' is the synthetic ground truth.")
write_dataset("shap_local", local, "Per alert in the queue: the 8 largest SHAP contributions (log-odds) plus 'all other features', for the waterfall.")

# ----------------------------------------------------------------------------- typology coverage
typ_rows = []
lab = df["typology"].fillna("")
for ty in sorted(set(lab[te & (y == 1)])):
    m = te & (y == 1) & (lab.to_numpy() == ty)
    nn = int(m.sum())
    typ_rows.append({"typology": ty.replace("UNATTRIBUTED", "Not in a named pattern"), "laundering_txns": nn,
                     "model_caught": int((m & flag_m).sum()), "model_recall": (m & flag_m).sum() / nn,
                     "rules_caught": int((m & flag_r).sum()), "rules_recall": (m & flag_r).sum() / nn})
typ_rows.sort(key=lambda r: -r["laundering_txns"])
write_dataset("typology_coverage", typ_rows, "Test-period laundering transactions by typology (from the dataset's patterns file), and how many each method flags at the default budget.")

# ----------------------------------------------------------------------------- segments
seg_rows = []
seg_defs = {
    "Payment format": df["fmt"],
    "Bank": np.where(df["from_bank"] == df["to_bank"], "Same bank", "Cross bank"),
    "Currency": np.where(df["cur_paid"] != df["cur_recv"], "Cross-currency", "Single currency"),
}
for dim, col in seg_defs.items():
    col = pd.Series(np.asarray(col), index=df.index)
    for segv, g in col[te].groupby(col[te]):
        ii = g.index.to_numpy()
        yy, fm = y[ii], flag_m[ii]
        tp = int((fm & (yy == 1)).sum())
        seg_rows.append({"dimension": dim, "segment": segv, "transactions": len(ii), "laundering": int(yy.sum()),
                         "alerts": int(fm.sum()), "caught": tp,
                         "precision": tp / fm.sum() if fm.sum() else None, "recall": tp / yy.sum() if yy.sum() else None})
write_dataset("segments", seg_rows, "Test-period performance by segment at the default budget.")

# ----------------------------------------------------------------------------- feature drift
drift = []
num_top = [f for f in [FEATURES[j] for j in order] if f not in CAT and f not in CALENDAR][:6]
for f in num_top:
    ref = F.loc[va, f].to_numpy(dtype=float)
    ref = ref[~np.isnan(ref)]
    for dte, g in df[te].groupby("date"):
        cur_v = F.loc[g.index, f].to_numpy(dtype=float)
        cur_v = cur_v[~np.isnan(cur_v)]
        v = psi(ref, cur_v) if len(cur_v) else None
        drift.append({"date": dte, "feature": f, "label": LABEL[f], "psi": v, "band": band(v) if v is not None else None})
write_dataset("feature_drift", drift, "PSI of the six most important numeric features, each test day vs the validation period. Under 0.1 stable, 0.1-0.25 watch, over 0.25 investigate.")

# ----------------------------------------------------------------------------- feature analysis (training days)
# Univariate analysis as in model development documentation: each feature binned on the training days (deciles, or its
# values or categories when there are few), weight of evidence per bin (ln of the share of laundering over the share
# of legitimate transfers, so above 0 = riskier) and information value; then Spearman correlation between features.
yt_tr = y[tr]
n_lau, n_leg = max(int(yt_tr.sum()), 1), max(int((yt_tr == 0).sum()), 1)
woe_rows, iv_rows = [], []
for f in FEATURES:
    col = F.loc[tr, f]
    groups = []
    if f in CAT:
        keys = col.astype(str).to_numpy()
        top = list(pd.Series(keys).value_counts().index[:8])
        keys = np.where(np.isin(keys, top), keys, "Other")
        groups = [(k, None, None, keys == k) for k in top + (["Other"] if (keys == "Other").any() else [])]
    else:
        v = col.to_numpy(dtype=float)
        miss = np.isnan(v)
        u = np.unique(v[~miss])
        if 0 < len(u) <= 10:
            groups = [(f"{x:g}", float(x), float(x), (~miss) & (v == x)) for x in u]
        elif len(u):
            q = np.unique(np.quantile(v[~miss], np.linspace(0, 1, 11)))
            e = q.copy()
            e[0], e[-1] = -np.inf, np.inf
            ix = np.clip(np.searchsorted(e, v, side="right") - 1, 0, len(e) - 2)
            groups = [(str(k + 1), float(q[k]), float(q[k + 1]), (~miss) & (ix == k)) for k in range(len(e) - 1)]
        if miss.any():
            groups.append(("Missing", None, None, miss))
    iv = 0.0
    for name, lo, hi, m in groups:
        nb = int(m.sum())
        if not nb:
            continue
        lb = int(yt_tr[m].sum())
        s_l, s_g = (lb + 0.5) / (n_lau + 0.5), (nb - lb + 0.5) / (n_leg + 0.5)
        woe = float(np.log(s_l / s_g))
        iv += (s_l - s_g) * woe
        woe_rows.append({"feature": f, "label": LABEL[f], "bin": name, "lo": lo, "hi": hi, "n": nb, "laundering": lb,
                         "rate": lb / nb, "share_laundering": lb / n_lau, "share_legitimate": (nb - lb) / n_leg,
                         "woe": woe, "iv_part": (s_l - s_g) * woe})
    iv_rows.append({"feature": f, "label": LABEL[f], "group": GROUP[f], "iv": iv, "missing_rate": float(col.isna().mean()),
                    "bins": sum(1 for g in groups if g[3].any())})
write_dataset("feature_woe", woe_rows, "Training days: each feature binned (deciles, or values or categories when few), with "
              "transfers, laundering, laundering rate, weight of evidence (ln of share of laundering over share of legitimate; "
              "above 0 = riskier) and the bin's part of the information value.")
write_dataset("feature_iv", iv_rows, "Training days: information value of each feature (standalone predictive power; under "
              "0.02 not predictive, 0.02-0.1 weak, 0.1-0.3 medium, over 0.3 strong) and its missing rate.")
num_f = [f for f in FEATURES if f not in CAT]
rng_fa = np.random.default_rng(SEED + 3)
smp_fa = rng_fa.choice(np.where(tr)[0], size=min(200000, int(tr.sum())), replace=False)
corr_m = pd.DataFrame({f: F[f].iloc[smp_fa].to_numpy(dtype=float) for f in num_f}).corr(method="spearman")
corr_rows = [{"f1": a, "l1": LABEL[a], "f2": b, "l2": LABEL[b], "rho": None if pd.isna(corr_m.loc[a, b]) else float(corr_m.loc[a, b])}
             for a in num_f for b in num_f]
write_dataset("feature_corr", corr_rows, "Spearman correlation between numeric features on 200,000 random training transfers.")

# ----------------------------------------------------------------------------- feature distributions by batch
# One day is one batch here (in production, a week or a month). Per batch: quantiles of each numeric feature and the
# share of each category; and drift of each batch against the previous batch (PSI on the previous batch's deciles).
dates_all = df["date"].to_numpy()
day_mask = {d: dates_all == d for d in days}
fd_rows, fb_rows, bp_rows = [], [], []
for f in FEATURES:
    col = F[f]
    for k, d in enumerate(days):
        m = day_mask[d]
        if f in CAT:
            vc = col[m].astype(str).value_counts(normalize=True)
            fd_rows += [{"feature": f, "label": LABEL[f], "date": d, "category": c_, "share": float(v_)} for c_, v_ in vc.head(8).items()]
        else:
            v = col[m].to_numpy(dtype=float)
            ok = ~np.isnan(v)
            q = np.quantile(v[ok], [0.05, 0.25, 0.5, 0.75, 0.95]) if ok.any() else [None] * 5
            fd_rows.append({"feature": f, "label": LABEL[f], "date": d, "p05": q[0], "p25": q[1], "p50": q[2], "p75": q[3],
                            "p95": q[4], "mean": float(v[ok].mean()) if ok.any() else None, "missing": float(1 - ok.mean())})
        if not k:
            continue
        mp = day_mask[days[k - 1]]
        if f in CAT:
            a_ = col[mp].astype(str).value_counts(normalize=True)
            b_ = col[m].astype(str).value_counts(normalize=True)
            keys = sorted(set(a_.index) | set(b_.index))
            pa = np.clip(np.array([a_.get(x, 0.0) for x in keys]), 1e-6, None)
            pb = np.clip(np.array([b_.get(x, 0.0) for x in keys]), 1e-6, None)
            v_psi, bl = float(np.sum((pb - pa) * np.log(pb / pa))), []
        else:
            ref, cur = col[mp].to_numpy(dtype=float), col[m].to_numpy(dtype=float)
            ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
            v_psi = psi(ref, cur) if len(ref) and len(cur) else None
            bl = psi_bins(ref, cur) if len(ref) and len(cur) else []
        bp_rows.append({"feature": f, "label": LABEL[f], "date": d, "previous": days[k - 1], "psi": v_psi})
        fb_rows += [{"feature": f, "label": LABEL[f], "date": d, "previous": days[k - 1], **b_} for b_ in bl]
write_dataset("feature_batches", fd_rows, "Per batch (one day): quantiles, mean and missing share of each numeric feature, and "
              "the share of each category.")
write_dataset("feature_batch_psi", bp_rows, "Drift of each feature in each batch against the previous batch (PSI).")
write_dataset("feature_batch_bins", fb_rows, "Each batch against the previous batch: the previous batch's deciles, each side's "
              "share and each bin's contribution to the PSI.")

# ----------------------------------------------------------------------------- rules detail
rule_rows = []
n_hit = rule_hits.sum(axis=1)
for k, (rname, desc, typ, hit, tprec, thits) in enumerate(RULES):
    m = te & hit
    tp_ = int((m & (y == 1)).sum())
    only = int((m & (y == 1) & (n_hit == 1)).sum())
    prec_te = tp_ / m.sum() if m.sum() else None
    status = ("Keep" if (prec_te or 0) >= 0.02 else "Tune" if (prec_te or 0) >= 0.005 else "Retire candidate")
    rule_rows.append({"rule": rname, "scenario": desc, "typologies": typ, "train_hits": thits,
                      "train_precision": tprec, "test_hits": int(m.sum()), "test_hits_per_day": m.sum() / days_te,
                      "test_caught": tp_, "test_precision": prec_te, "caught_only_by_this_rule": only,
                      "status": status})
write_dataset("rules", rule_rows, "The champion rules engine: each scenario's tuned threshold, training precision, and test-period hits, catches and precision with every rule switched on (no budget). Status: keep at 2%+ test precision, tune at 0.5-2%, else retire candidate (illustrative cut-offs).")

write_dataset("rule_tuning", tune_rows, "Rule parameter analysis: for each rule and each candidate setting, hits a day and precision on the training days (where the setting is chosen) and the validation days. 'chosen' marks the tuned setting: best training precision with at least 0.01% of training transactions as hits.")

# ----------------------------------------------------------------------------- data quality
for sname, m in [("train", tr), ("valid", va), ("test", te)]:
    dq.append({"check": f"Laundering rate, {sname}", "value": f"{100 * y[m].mean():.3f}%", "status": "info"})
unseen = np.isnan(F.loc[te, "r_pagerank"].to_numpy()).mean()
dq.append({"check": "Test receivers not seen in training (no network history)", "value": f"{100 * unseen:.1f}%",
           "status": "info"})
dq.append({"check": "Currencies converted to USD", "value": len(rate), "status": "pass"})
write_dataset("data_quality", dq, "Data-quality checks run before modelling.")

# ----------------------------------------------------------------------------- validation tests
# Extra fits for the evidence: two ablations and a shuffled-label control, same model type and tree count.
rng_v = np.random.default_rng(SEED + 1)


def fit_eval(cols, ytr=None):
    kw = {} if MODEL_CLASS is LogReg else {"params": MDL.params, "n_iter": max(int(best_iter), 10)}
    mm = MODEL_CLASS(cols, y if ytr is None else ytr, **kw)
    out = average_precision_score(y[va], mm.proba(va)), average_precision_score(y[te], mm.proba(te))
    del mm
    return out


variants = [{"variant": "Model", "group": "Model", "valid": ap["model"]["valid"][0], "test": ap["model"]["test"][0]}]
log("validation fit: no graph features")
v_, t_ = fit_eval([f for f in FEATURES if GROUP[f] != "Graph"])
variants.append({"variant": "Without graph features", "group": "Ablation", "valid": v_, "test": t_})
log("validation fit: no payment type")
v_, t_ = fit_eval([f for f in FEATURES if f != "fmt"])
variants.append({"variant": "Without payment type", "group": "Ablation", "valid": v_, "test": t_})
log("validation fit: shuffled labels")
ysh = y.copy()
ysh[tr] = rng_v.permutation(y[tr])
v_, t_ = fit_eval(FEATURES, ytr=ysh)
variants.append({"variant": "Shuffled labels", "group": "Control", "valid": v_, "test": t_})
variants.append({"variant": "Rules engine", "group": "Incumbent", "valid": ap["rules"]["valid"][0], "test": ap["rules"]["test"][0]})
variants.append({"variant": "Random", "group": "Control", "valid": y[va].mean(), "test": y[te].mean()})
write_dataset("validation_variants", variants, "PR-AUC on validation and test for the model, two ablations (no graph features, no payment type), a shuffled-label control, the rules engine and random ranking.")

vt = {v["variant"]: v for v in variants}
full_te, full_va = ap["model"]["test"][0], ap["model"]["valid"][0]
rng_b = np.random.default_rng(SEED + 2)
yt_, pt_ = y[te], p[te]
boots = [average_precision_score(yt_[ix], pt_[ix]) for ix in (rng_b.integers(0, len(yt_), len(yt_)) for _ in range(100))]
b_lo, b_hi = np.percentile(boots, [2.5, 97.5])
cal_ok = [r for r in cal_rows if r["n"] >= 100]
cal_gap = max(abs(r["mean_predicted"] - r["observed_rate"]) for r in cal_ok)
test_daily = [r for r in daily if r["date"] in test_days]
min_day = min(test_daily, key=lambda r: r["model_recall"] or 0)
worst_typ = min(typ_rows, key=lambda r: r["model_recall"])
tests = []


def add_test(name, criterion, result, ok, note=""):
    tests.append({"test": name, "criterion": criterion, "result": result, "status": "pass" if ok else "fail", "note": note})


add_test("Out-of-time performance", "Test PR-AUC at least 90% of validation", f"{full_te:.3f} vs {full_va:.3f}", full_te >= 0.9 * full_va)
add_test("Beats current rules", "Higher PR-AUC and detection at the same budget",
         f"PR-AUC {full_te:.3f} vs {ap['rules']['test'][0]:.3f}; detection {op_m['recall']:.0%} vs {op_r['recall']:.0%}",
         full_te > ap["rules"]["test"][0] and op_m["recall"] > op_r["recall"])
add_test("Sampling uncertainty", "Bootstrap 95% interval of test PR-AUC narrower than 0.10", f"{b_lo:.3f} to {b_hi:.3f}",
         b_hi - b_lo < 0.10)
add_test("No leakage", "Shuffled training labels give near-random PR-AUC (under 3x random)",
         f"{vt['Shuffled labels']['test']:.4f} vs random {y[te].mean():.4f}", vt["Shuffled labels"]["test"] < 3 * y[te].mean())
add_test("Graph features add value", "PR-AUC falls by 0.01+ without them",
         f"{full_te:.3f} to {vt['Without graph features']['test']:.3f}", full_te - vt["Without graph features"]["test"] >= 0.01)
add_test("Not reliant on one feature", "Without payment type, PR-AUC keeps at least half its value",
         f"{full_te:.3f} to {vt['Without payment type']['test']:.3f}", vt["Without payment type"]["test"] >= 0.5 * full_te)
add_test("Calibration", "Predicted vs observed within 10 pts in every score band with 100+ transactions",
         f"worst gap {100 * cal_gap:.1f} pts", cal_gap <= 0.10)
add_test("Daily stability", "Every test day's detection at least 75% of the test-period rate",
         f"lowest {min_day['model_recall']:.0%} ({min_day['date']}) vs {op_m['recall']:.0%}",
         (min_day["model_recall"] or 0) >= 0.75 * op_m["recall"])
add_test("Typology coverage", "Every typology detected at 30%+ at the default budget",
         f"lowest {worst_typ['typology']} {worst_typ['model_recall']:.0%}", worst_typ["model_recall"] >= 0.30)
add_test("Within capacity", "Test alerts a day within 20% of the budget",
         f"{op_m['alerts'] / days_te:.0f} vs {DEFAULT_BUDGET}", op_m["alerts"] / days_te <= 1.2 * DEFAULT_BUDGET)
write_dataset("validation_tests", tests, "Validation test register for this run: each test, its pass criterion (illustrative), the result and pass/fail.")
n_pass = sum(t_["status"] == "pass" for t_ in tests)
log("validation tests passed", n_pass, "of", len(tests))

# ----------------------------------------------------------------------------- run log + decision
psi_max, psi_feat = 0.0, ""
for f in [f for f in FEATURES if f not in CAT and f not in CALENDAR]:
    ref = F.loc[va, f].to_numpy(dtype=float)
    ref = ref[~np.isnan(ref)]
    for dte, g in df[te].groupby("date"):
        cur_v = F.loc[g.index, f].to_numpy(dtype=float)
        cur_v = cur_v[~np.isnan(cur_v)]
        v = psi(ref, cur_v) if len(cur_v) else 0.0
        if v > psi_max:
            psi_max, psi_feat = v, LABEL[f]
DATA_SHA = sha256_file(trans_path)
log_path = RESULTS / "run_log.jsonl"
prev_runs = [json.loads(l) for l in open(log_path) if l.strip()] if log_path.exists() else []
prev = [r for r in prev_runs if r["decision"] == "Adopted" and r["data_sha"] == DATA_SHA[:16]]
entry = {"run_id": RUN_ID, "version": VERSION, "generated": GENERATED, "change": CFG["change"], "reason": CFG["reason"],
         "code_sha": CODE_SHA[:16], "data_sha": DATA_SHA[:16], "model_sha": model_sha[:16], "features": len(FEATURES),
         "model": MDL.name, "params": MDL.params, "feature_list": FEATURES, "search": MDL.search, "trees": best_iter, "valid_pr_auc": full_va, "test_pr_auc": full_te, "detection": op_m["recall"],
         "precision": op_m["precision"], "alerts_per_day": op_m["alerts"] / days_te, "max_feature_psi": psi_max,
         "max_feature_psi_name": psi_feat, "tests_passed": n_pass, "tests_total": len(tests),
         "tests": [{k: t_[k] for k in ("test", "status", "result")} for t_ in tests]}
# Decisions use validation results and unlabelled drift only; test results are evidence, not a selection tool.
if not prev:
    decision, why = "Adopted", "First run on this data: baseline."
else:
    pv = prev[-1]
    need = CFG.get("min_gain", -0.01)
    c1 = full_va >= pv["valid_pr_auc"] + need
    c2 = psi_max <= max(pv["max_feature_psi"], 0.25)
    decision = "Adopted" if (c1 and c2) else "Rejected"
    rule_txt = f"needs +{need:g}" if need > 0 else f"allowed fall {-need:g}"
    why = (f"Validation PR-AUC {full_va:.3f} vs {pv['valid_pr_auc']:.3f} in {pv['version']} ({rule_txt}): {'ok' if c1 else 'not enough'}. "
           f"Max feature PSI {psi_max:.2f} vs {pv['max_feature_psi']:.2f}: {'ok' if c2 else 'worse'}.")
entry.update(decision=decision, decision_note=why)
with open(log_path, "a") as f:
    f.write(json.dumps(clean(entry)) + "\n")
all_runs = prev_runs + [clean(entry)]
log("decision", decision, why)

# ----------------------------------------------------------------------------- model card
import platform
import sklearn
ENV = f"Python {platform.python_version()}, scikit-learn {sklearn.__version__}, shap {shap.__version__}, pandas {pd.__version__}"
ach_share = float(((df["fmt"] == "ACH").to_numpy() & te & (y == 1)).sum() / max((te & (y == 1)).sum(), 1))
card = [
    ("Model", "Laundering-transaction ranker"),
    ("Version", f"{VERSION} (demo)"),
    ("Run", RUN_ID),
    ("Status", "Demo on synthetic data, not approved. A real model would run in shadow mode before going live."),
    ("Owner", "Model developer (portfolio demo)"),
    ("Purpose", "Rank transfers so investigators review the likeliest laundering first, within a daily alert budget."),
    ("Data", "IBM synthetic AML transactions, HI-Small (Altman et al., NeurIPS 2023 Datasets track), from Kaggle."),
    ("Unit scored", "One transfer between two accounts."),
    ("Label", "Is Laundering (synthetic ground truth). Real bank labels are suspicions (SMRs), late and biased toward reviewed alerts."),
    ("Split", f"By day: {burn_days[0]} history only (burn-in), {days[BURN_IN]} to {days[-N_TEST - N_VALID - 1]} train, {valid_days[0]} to {valid_days[-1]} validation (thresholds, early stopping), {test_days[0]} to {test_days[-1]} test. Days after {last_full} dropped: no normal traffic, only the ends of laundering patterns."),
    ("Train / valid / test rows", f"{int(tr.sum()):,} / {int(va.sum()):,} / {int(te.sum()):,}"),
    ("Features", f"{len(FEATURES)}: transaction, velocity (1h / 24h / {'to date' if W is None else '72h'}), and graph (counterparties, pass-through, first-time pair, PageRank on the graph before validation). All use only earlier data."),
    ("Indicators", f"{len(INDICATORS)} red flags mapped from typologies to ledger fields; used for analysis and grounds for suspicion, not as model inputs."),
    ("Model type", MDL.name),
    ("Parameters", ", ".join(f"{k} {v:g}" for k, v in MDL.params.items())),
    ("Algorithm", "scikit-learn LogisticRegression on standardised, signed-log features" if MDL.trees is None else
     f"scikit-learn HistGradientBoostingClassifier, {MDL.trees} trees (count chosen on validation PR-AUC)."),
    ("Champion", f"A {len(RULES)}-scenario rules engine ({', '.join(r[0].lower() for r in RULES)}), thresholds tuned on the training days, alerts ranked by the best tripped rule's training precision."),
    ("Default threshold", f"{DEFAULT_BUDGET} alerts/day, chosen on validation (best F1)."),
    ("Test PR-AUC", f"model {full_te:.3f} vs rules {ap['rules']['test'][0]:.3f} (random = {y[te].mean():.4f})"),
    ("Validation tests", f"{n_pass} of {len(tests)} passed: " + "; ".join(f"{t_['test']} {t_['status'].upper()}" for t_ in tests)),
    ("Explainability", ("Exact contributions: weight x standardised value" if MDL.trees is None else "SHAP values from shap.TreeExplainer")
     + " (log-odds), shown per alert next to the red flags that fired."),
    ("Monitoring", "Daily score PSI and feature PSI vs validation; daily precision and recall; alert volume against budget."),
    ("Known shortcut", f"{100 * ach_share:.0f}% of test-period laundering is paid by ACH, so payment format is the top feature. That is a quirk of the simulator; on real data a feature this strong would be challenged before approval."),
    ("Limitations", "Synthetic data; transfer-level not customer-level; graph features use the training window only; labels are perfect here but not in real life. Day of week left out: only 4 training days."),
    ("Data SHA-256", DATA_SHA[:16] + "…"),
    ("Model SHA-256", model_sha[:16] + "…"),
    ("Code SHA-256", CODE_SHA[:16] + "…"),
    ("Environment", ENV),
    ("Trained (UTC)", GENERATED),
    ("Decision", f"{decision}. {why}"),
    ("Change log", " | ".join(f"{r['version']} ({r['run_id']}): {r['change']}, {r['decision'].lower()}" for r in all_runs)),
]
write_dataset("model_card", [{"field": a, "value": b} for a, b in card], "Model card: what the model is, how it was built and validated, and its limits.")


# ----------------------------------------------------------------------------- validation report (markdown, no tables)
def pc(v):
    return "n/a" if v is None else f"{100 * v:.1f}%"


L = [f"# Validation report: {RUN_ID}", "",
     f"- Version: {VERSION}. Change: {CFG['change']}.",
     f"- Why: {CFG['reason']}",
     f"- Decision: **{decision}**. {why}",
     f"- Generated {GENERATED}. Code {CODE_SHA[:16]}, data {DATA_SHA[:16]}, model {model_sha[:16]}.",
     f"- Model: {MDL.name}" + (f", {MDL.trees} trees" if MDL.trees else "") + ". Parameters: "
     + ", ".join(f"{k} {v:g}" for k, v in MDL.params.items()) + ".",
     f"- Environment: {ENV}.",
     "", "## Data", "",
     f"- Burn-in {burn_days[0]}; train {days[BURN_IN]} to {days[-N_TEST - N_VALID - 1]} ({int(tr.sum()):,} rows); "
     f"validation {valid_days[0]} to {valid_days[-1]} ({int(va.sum()):,}); test {test_days[0]} to {test_days[-1]} ({int(te.sum()):,}).",
     f"- Laundering rate: train {100 * y[tr].mean():.3f}%, validation {100 * y[va].mean():.3f}%, test {100 * y[te].mean():.3f}%."]
L += [f"- {d['check']}: {d['value']} ({d['status']})" for d in dq]
L += ["", "## Indicators (typology to ledger fields)", ""]
L += [f"- {r['indicator']}: {r['logic']}. Fields: {r['fields']}. Typologies: {r['typologies']}. "
      f"Lift {r['train_lift']:.1f}x on train, {r['test_lift']:.1f}x on test; fires on {pc(r['train_flag_rate'])} of training transactions."
      if r["train_lift"] is not None and r["test_lift"] is not None else f"- {r['indicator']}: {r['logic']}. No hits." for r in ind_rows]
L += ["", "## Thresholds", "",
      f"- Model: {DEFAULT_BUDGET} alerts a day, the budget with the best validation F1 ({f1_va[DEFAULT_BUDGET]:.3f}). "
      f"Score threshold {thr_m:.4f}, fixed on validation and applied to test unchanged."]
L += [f"- Rule {r[0]}: {r[1]}; training precision {pc(r[4])} on {r[5]:,} hits." for r in RULES]
if MDL.search:
    L += ["", "## Parameter search (validation PR-AUC)", ""]
    L += [f"- {'CHOSEN ' if r['chosen'] else ''}learning_rate {r['learning_rate']:g}, max_leaf_nodes {r['max_leaf_nodes']}, "
          f"min_samples_leaf {r['min_samples_leaf']}, {r['trees']} trees: {r['valid_pr_auc']:.3f}" for r in MDL.search]
L += ["", "## Test results", ""]
L += [f"- {t_['status'].upper()}: {t_['test']}. {t_['result']}. Criterion: {t_['criterion']}." for t_ in tests]
L += ["", "## PR-AUC by variant (validation / test)", ""]
L += [f"- {v['variant']}: {v['valid']:.3f} / {v['test']:.3f}" for v in variants]
L += ["", f"## Performance at {DEFAULT_BUDGET} a day (test)", "",
      f"- Model: {op_m['alerts'] / days_te:.0f} alerts a day, detection {pc(op_m['recall'])}, precision {pc(op_m['precision'])}.",
      f"- Rules: {op_r['alerts'] / days_te:.0f} alerts a day, detection {pc(op_r['recall'])}, precision {pc(op_r['precision'])}.",
      "", "## Explainability (mean |SHAP|, top 10)", ""]
L += [f"- {g['label']} ({g['group']}): {g['mean_abs_shap']:.3f}" for g in glob[:10]]
L += ["", "## Monitoring baseline", ""]
L += [f"- {r['date']}: score PSI {r['score_psi']:.3f}, alerts {r['model_alerts']}, detection {pc(r['model_recall'])}" for r in test_daily]
L += [f"- Largest feature PSI: {psi_max:.2f} ({psi_feat}). Calendar features are left out of drift checks.",
      "", "## Limitations", "",
      f"- {100 * ach_share:.0f}% of test laundering is ACH, so payment format is a shortcut the simulator allows.",
      "- Synthetic labels; transfer-level, not customer-level; one dataset."]
report = "\n".join(L) + "\n"
(OUT / "report.md").write_text(report)
(RESULTS / "reports").mkdir(exist_ok=True)
(RESULTS / "reports" / f"{RUN_ID}.md").write_text(report)

# ----------------------------------------------------------------------------- publish
OUT_DASH = RESULTS / "dashboard"
OUT_DASH.mkdir(exist_ok=True)
if decision == "Adopted":
    for old in OUT_DASH.glob("*.json"):
        old.unlink()
    for f in OUT.glob("*.json"):
        shutil.copy(f, OUT_DASH / f.name)
with open(OUT_DASH / "run_log.json", "w") as f:
    json.dump(clean({"rows": all_runs, "meta": [{"label": "What this is", "value": "Every pipeline run: change, reason, results, decision."}]}), f, separators=(",", ":"))
log("done", RUN_ID, decision)
