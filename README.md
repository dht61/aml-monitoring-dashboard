# aml-monitoring-dashboard

A transaction-monitoring dashboard for anti-money laundering. A scikit-learn gradient-boosting model on
velocity and graph features is compared against a rules engine, with SHAP explanations,
monitoring, and a documented decision for every version. The app is Streamlit + Plotly; the data
is IBM's synthetic AML transactions (HI-Small, 5.08M transfers).

## Pages

- **Overview**: alerts / day, detection rate, false positive rate, PR-AUC; four insight cards (model, top driver,
  highest-scoring alert, live version), each linking to its documentation; detection by budget; alert outcomes;
  status (validation tests and monitoring checks against warn / breach limits).
- **Documentation**
  - How it works: ledger → features → model → score → threshold → explain → monitor → document; the model card.
  - Explainability: SHAP summary (exact TreeSHAP, log-odds).
  - Alerts: the alert queue; for the selected alert, the red flags that fired (grounds for suspicion) and its SHAP
    score breakdown.
  - Versions: every version with its change, reason, results, tests and adopt / reject decision; what changed vs the
    previous adopted version; the validation report each run writes.

The sidebar sets the daily alert budget.

## How a run is documented

`pipeline/pipeline.py --version vX` makes one change on top of the previous version, retrains, runs the test suite,
appends a line to the run log and writes `reports/<run>.md`. The run is adopted only if validation PR-AUC doesn't fall
by more than 0.01 and feature drift doesn't get worse; test results are evidence, never used to choose.

One model (scikit-learn gradient boosting), changed one thing at a time:

- v1.0: baseline, starting settings.
- v1.1 (features): "to date" counts replaced by 72-hour windows, after a feature PSI breach.
- v1.2 (parameters): tree size and learning rate tuned on a small grid on the validation days.
- v1.3 (model): logistic regression instead, kept only if within 0.01 validation PR-AUC (simpler is preferred).

## Results

Split by day: 09-01 is history only, 09-02 to 09-05 train, 09-06 to 09-07 validation (early stopping and
thresholds), 09-08 to 09-10 test (1,345,565 transfers, 1,495 laundering). Every feature uses only earlier data.

At 300 alerts a day, the budget picked on validation (earlier LightGBM run; the Versions tab has the current
numbers):

- Model: 328 alerts a day on test, 43.7% of laundering caught, 66.5% of alerts are laundering. PR-AUC 0.497
  (0.491 on validation).
- Rules (six scenarios tuned on the training days): 688 alerts a day, 2.5% caught, 1.8% of alerts are laundering.
  PR-AUC 0.020. Rule scores only take a few values, so they can't be cut at exactly 300.
- Random ranking would give a PR-AUC of 0.001.

Things a reviewer would push back on:

- Every alert the model raised on test is an ACH payment. 87% of test-period laundering is ACH, which is a quirk
  of the simulator, so payment format comes out as the top feature.
- The "so far" counts (`s_in_sofar`, `s_out_sofar`) grow with time by construction and show as drift (PSI 0.6).
  They should be windowed.
- Synthetic labels, transfer-level rather than customer-level, one seed.

## Running

```bash
pip install -r requirements.txt
streamlit run app.py          # opens on http://localhost:8501
python tests/test_app.py      # headless run of every page, a few budgets and an alert switch
```

## Rebuilding the data

Get `HI-Small_Trans.csv` and `HI-Small_Patterns.txt` from Kaggle
(`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`) into `data/raw/`, then:

```bash
pip install -r pipeline/requirements.txt
for v in v1.0 v1.1 v1.2 v1.3; do python pipeline/pipeline.py --version $v; done
cp results/dashboard/*.json data/ && cp results/reports/*.md reports/
```

## Layout

- `app.py`: the dashboard
- `data/`: the pipeline's outputs (one JSON per dataset, `{rows, meta}`)
- `pipeline/pipeline.py`: features, indicators, rules engine, model (sklearn), thresholds, SHAP, drift, validation tests,
  run log, model card, report
- `reports/`: one validation report per run
- `tests/test_app.py`: Streamlit AppTest smoke test
