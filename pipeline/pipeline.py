"""Laundering-transaction ranker on IBM's synthetic AML data (HI-Small).

Builds time-aware velocity and graph features, trains LightGBM on the early days, picks
thresholds on the next 2 days, evaluates on the last 3 full days, compares against a rules
engine tuned on the training days, and writes the dashboard datasets as JSON ({rows, meta}).
"""
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "dashboard"
OUT.mkdir(parents=True, exist_ok=True)
CODE = Path(__file__).read_text()
NCPU = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
SEED = 0
BIG = np.int64(10**8)          # separates accounts in a sorted (account, time) key
DAY, HOUR = 86400, 3600
GENERATED = datetime.now(timezone.utc).isoformat(timespec="seconds")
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
        {"label": "pipeline.py", "value": CODE, "type": "code", "lang": "python"},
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


log("features")
F = pd.DataFrame(index=df.index)
log_amt = np.log10(amt_usd + 1.0)
F["log_amount_usd"] = log_amt
F["fmt"] = df["fmt"]
F["cur_paid"] = df["cur_paid"]
F["cur_recv"] = df["cur_recv"]
F["cross_currency"] = (df["cur_paid"] != df["cur_recv"]).astype(int).to_numpy()
F["same_bank"] = (df["from_bank"] == df["to_bank"]).astype(int).to_numpy()
F["self_transfer"] = (S == R).astype(int)
F["hour"] = df["ts"].dt.hour.to_numpy()
F["dow"] = df["ts"].dt.day_of_week.to_numpy()

# sender: outgoing (own role) and incoming history
F["s_out_1h"] = count_events(S, t, S, t, HOUR)
F["s_out_24h"] = count_events(S, t, S, t, DAY)
F["s_out_sofar"] = count_events(S, t, S, t)
F["s_in_24h"] = count_events(R, t, S, t, DAY)
F["s_in_sofar"] = count_events(R, t, S, t)
F["s_sum_out_24h_log"] = np.log10(sum_events(S, t, amt_usd, S, t, DAY) + 1.0)
F["s_secs_since_prev_out"] = secs_since_last(S, t, S, t)
s_mean = sum_events(S, t, log_amt, S, t) / np.maximum(F["s_out_sofar"].to_numpy(), 1)
F["s_amt_vs_usual"] = np.where(F["s_out_sofar"].to_numpy() > 0, log_amt - s_mean, np.nan)
# receiver: incoming (own role) and outgoing history
F["r_in_1h"] = count_events(R, t, R, t, HOUR)
F["r_in_24h"] = count_events(R, t, R, t, DAY)
F["r_in_sofar"] = count_events(R, t, R, t)
F["r_out_24h"] = count_events(S, t, R, t, DAY)
F["r_out_sofar"] = count_events(S, t, R, t)
F["r_sum_in_24h_log"] = np.log10(sum_events(R, t, amt_usd, R, t, DAY) + 1.0)
F["r_secs_since_prev_in"] = secs_since_last(R, t, R, t)
# graph: distinct counterparties so far, first-time pair, pass-through
pair = S * NACC + R
first = ~pd.Series(pair).duplicated().to_numpy()
F["first_pair"] = first.astype(int)
F["s_distinct_payees"] = count_events(S[first], t[first], S, t)
F["r_distinct_payers"] = count_events(R[first], t[first], R, t)
F["s_new_payees_24h"] = count_events(S[first], t[first], S, t, DAY)
F["r_new_payers_24h"] = count_events(R[first], t[first], R, t, DAY)
F["s_secs_since_prev_in"] = secs_since_last(R, t, S, t)
F["s_pass_ratio"] = F["s_out_sofar"] / (F["s_in_sofar"] + 1.0)
F["r_pass_ratio"] = F["r_out_sofar"] / (F["r_in_sofar"] + 1.0)

# graph: PageRank on the training-period transfer graph (past only for valid/test)
tr = split == "train"
hist = tr | (split == "burnin")
A = sp.csr_matrix((np.ones(hist.sum()), (S[hist], R[hist])), shape=(NACC, NACC))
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
seen[S[hist]] = True
seen[R[hist]] = True
pr_log = np.where(seen, np.log10(pr * NACC), np.nan)   # 0 = average account
F["s_pagerank"] = pr_log[S]
F["r_pagerank"] = pr_log[R]

CAT = ["fmt", "cur_paid", "cur_recv"]
for c in CAT:
    F[c] = pd.Categorical(F[c], categories=sorted(F.loc[tr, c].unique()))
FEATURES = list(F.columns)
log("n features", len(FEATURES))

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
}
GROUP = {f: ("Graph" if f in {"first_pair", "s_distinct_payees", "r_distinct_payers", "s_pass_ratio", "r_pass_ratio",
                              "s_new_payees_24h", "r_new_payers_24h", "s_secs_since_prev_in",
                              "s_pagerank", "r_pagerank"}
             else "Velocity" if f.startswith(("s_", "r_")) else "Transaction") for f in FEATURES}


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
RULES, rule_train = [], []
for name, tmpl, typ, fn, grid in RULE_FAMILIES:
    best = None
    for k in grid:
        h = fn(k)
        nh = int(h[tr].sum())
        prec = y[tr & h].sum() / nh if nh else 0.0
        if nh >= MIN_HITS and (best is None or prec > best[1]):
            best = (k, prec, nh, h)
    if best is None:  # nothing reaches the minimum: take the loosest setting
        k = grid[0]
        h = fn(k)
        nh = int(h[tr].sum())
        best = (k, y[tr & h].sum() / nh if nh else 0.0, nh, h)
    k, prec, nh, h = best
    kk = f"{k:g}"
    RULES.append((name, tmpl.format(k=kk), typ, h, prec, nh))
    log("rule", name, "k =", kk, "train hits", nh, "train precision", round(prec, 4))
rule_hits = np.vstack([r[3] for r in RULES]).T
rule_prec = np.array([r[4] for r in RULES])
rule_score = (rule_hits * rule_prec).max(axis=1) + 1e-3 * rule_hits.sum(axis=1) \
    + 1e-5 * (log_amt - log_amt.min()) / (log_amt.max() - log_amt.min() + 1e-9)

# ----------------------------------------------------------------------------- model (challenger)
log("training LightGBM", int(tr.sum()), "rows, positives", int(y[tr].sum()))
params = dict(n_estimators=3000, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=NCPU, random_state=SEED,
              deterministic=True, force_row_wise=True, verbose=-1, metric="average_precision")
clf = lgb.LGBMClassifier(**params)
clf.fit(F[tr], y[tr], eval_set=[(F[va], y[va])],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(100)])
booster = clf.booster_
best_iter = clf.best_iteration_
model_path = ROOT / "results" / "model_v1.txt"
booster.save_model(str(model_path), num_iteration=best_iter)
model_sha = sha256_file(model_path)
p = clf.predict_proba(F, num_iteration=best_iter)[:, 1]
log("best iteration", best_iter)

ap = {"model": {}, "rules": {}}
for name, sc in [("model", p), ("rules", rule_score)]:
    for sname, m in [("valid", va), ("test", te)]:
        ap[name][sname] = (average_precision_score(y[m], sc[m]), roc_auc_score(y[m], sc[m]))
log("AP/AUC", ap)

# ----------------------------------------------------------------------------- operating points
days_va = df.loc[va, "date"].nunique()
days_te = df.loc[te, "date"].nunique()
BUDGETS = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000, 3000]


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

# ----------------------------------------------------------------------------- daily performance + score drift
def psi(ref, cur, bins=10):
    e = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(e) < 3:
        return 0.0
    e[0], e[-1] = -np.inf, np.inf
    a = np.histogram(ref, e)[0] / len(ref)
    b = np.histogram(cur, e)[0] / max(len(cur), 1)
    a, b = np.clip(a, 1e-6, None), np.clip(b, 1e-6, None)
    return float(np.sum((b - a) * np.log(b / a)))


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

# ----------------------------------------------------------------------------- SHAP (LightGBM TreeSHAP via pred_contrib)
log("shap")
rng = np.random.default_rng(SEED)
te_idx = np.where(te)[0]
sample = rng.choice(te_idx, size=min(20000, len(te_idx)), replace=False)
contrib = booster.predict(F.iloc[sample], num_iteration=best_iter, pred_contrib=True)
phi = contrib[:, :-1]
mean_abs = np.abs(phi).mean(axis=0)
order = np.argsort(-mean_abs)
glob = [{"feature": FEATURES[j], "label": LABEL[FEATURES[j]], "group": GROUP[FEATURES[j]],
         "mean_abs_shap": float(mean_abs[j]), "rank": r + 1} for r, j in enumerate(order)]
write_dataset("shap_global", glob, "Global feature importance: mean |SHAP value| (log-odds) over 20,000 random test transactions, from LightGBM's TreeSHAP.")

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
contrib_q = booster.predict(F.iloc[queue_idx], num_iteration=best_iter, pred_contrib=True)
queue, local = [], []
for n_, (ii, row_c) in enumerate(zip(queue_idx, contrib_q)):
    aid = f"A-{n_ + 1:03d}"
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
                  "reason_3": reasons[2] if len(reasons) > 2 else ""})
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
write_dataset("alert_queue", queue, "A random 60 of the test-period alerts at the default budget, sorted by score, with the top 3 SHAP reasons in plain English. 'Outcome' is the synthetic ground truth.")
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
num_top = [f for f in [FEATURES[j] for j in order] if f not in CAT][:6]
for f in num_top:
    ref = F.loc[va, f].to_numpy(dtype=float)
    ref = ref[~np.isnan(ref)]
    for dte, g in df[te].groupby("date"):
        cur_v = F.loc[g.index, f].to_numpy(dtype=float)
        cur_v = cur_v[~np.isnan(cur_v)]
        v = psi(ref, cur_v) if len(cur_v) else None
        drift.append({"date": dte, "feature": f, "label": LABEL[f], "psi": v, "band": band(v) if v is not None else None})
write_dataset("feature_drift", drift, "PSI of the six most important numeric features, each test day vs the validation period. Under 0.1 stable, 0.1-0.25 watch, over 0.25 investigate.")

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

# ----------------------------------------------------------------------------- data quality + model card
for sname, m in [("train", tr), ("valid", va), ("test", te)]:
    dq.append({"check": f"Laundering rate, {sname}", "value": f"{100 * y[m].mean():.3f}%", "status": "info"})
unseen = np.isnan(F.loc[te, "r_pagerank"].to_numpy()).mean()
dq.append({"check": "Test receivers not seen in training (no network history)", "value": f"{100 * unseen:.1f}%",
           "status": "info"})
dq.append({"check": "Currencies converted to USD", "value": len(rate), "status": "pass"})
write_dataset("data_quality", dq, "Data-quality checks run before modelling.")

import platform
import sklearn
ach_share = float(((df["fmt"] == "ACH").to_numpy() & te & (y == 1)).sum() / max((te & (y == 1)).sum(), 1))
card = [
    ("Model", "Laundering-transaction ranker"),
    ("Version", "v1.0 (demo)"),
    ("Status", "Demo on synthetic data, not approved. A real model would run in shadow mode before going live."),
    ("Owner", "Model developer (portfolio demo)"),
    ("Purpose", "Rank transfers so investigators review the likeliest laundering first, within a daily alert budget."),
    ("Data", "IBM synthetic AML transactions, HI-Small (Altman et al., NeurIPS 2023 Datasets track), from Kaggle."),
    ("Unit scored", "One transfer between two accounts."),
    ("Label", "Is Laundering (synthetic ground truth). Real bank labels are suspicions (SMRs), late and biased toward reviewed alerts."),
    ("Split", f"By day: {burn_days[0]} history only (burn-in), {days[BURN_IN]} to {days[-N_TEST - N_VALID - 1]} train, {valid_days[0]} to {valid_days[-1]} validation (thresholds, early stopping), {test_days[0]} to {test_days[-1]} test. Days after {last_full} dropped: no normal traffic, only the ends of laundering patterns."),
    ("Train / valid / test rows", f"{int(tr.sum()):,} / {int(va.sum()):,} / {int(te.sum()):,}"),
    ("Features", f"{len(FEATURES)}: transaction, velocity (1h / 24h / so far), and graph (distinct and new counterparties, pass-through, first-time pair, PageRank on the graph before validation). All use only earlier data."),
    ("Algorithm", f"LightGBM gradient-boosted trees, {best_iter} trees (early stopping on validation PR-AUC)."),
    ("Champion", f"A {len(RULES)}-scenario rules engine ({', '.join(r[0].lower() for r in RULES)}), thresholds tuned on the training days, alerts ranked by the best tripped rule's training precision."),
    ("Default threshold", f"{DEFAULT_BUDGET} alerts/day, chosen on validation (best F1)."),
    ("Test PR-AUC", f"model {ap['model']['test'][0]:.3f} vs rules {ap['rules']['test'][0]:.3f} (random = {y[te].mean():.4f})"),
    ("Explainability", "SHAP values from LightGBM's TreeSHAP (pred_contrib), shown as reason codes per alert."),
    ("Monitoring", "Daily score PSI and feature PSI vs validation; daily precision and recall."),
    ("Known shortcut", f"{100 * ach_share:.0f}% of test-period laundering is paid by ACH, so payment format is the top feature. That is a quirk of the simulator; on real data a feature this strong would be challenged before approval."),
    ("Limitations", "Synthetic data; transfer-level not customer-level; graph features use the training window only; labels are perfect here but not in real life; one seed."),
    ("Data SHA-256", sha256_file(trans_path)[:16] + "…"),
    ("Model SHA-256", model_sha[:16] + "…"),
    ("Code SHA-256", hashlib.sha256(CODE.encode()).hexdigest()[:16] + "…"),
    ("Environment", f"Python {platform.python_version()}, LightGBM {lgb.__version__}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}"),
    ("Trained (UTC)", GENERATED),
    ("Change log", "v1.0: first version."),
]
write_dataset("model_card", [{"field": a, "value": b} for a, b in card], "Model card: what the model is, how it was built and validated, and its limits.")
log("done")
