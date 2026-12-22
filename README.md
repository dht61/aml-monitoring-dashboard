# aml-monitoring-dashboard

A transaction-monitoring dashboard for anti-money laundering. A LightGBM model with velocity and graph features is
compared against a rules engine, with SHAP explanations and model monitoring. The app is Streamlit + Plotly; the data
is IBM's synthetic AML transactions (HI-Small, 5.08M transfers).

## Pages

The tabs follow the model lifecycle: typology, indicator, data, feature, model, threshold, test, explain, monitor,
document.

- **Overview**: alerts / day, detection rate, false positive rate, PR-AUC; detection by budget; alert outcomes;
  top drivers; status (failed tests and monitoring flags).
- **Workflow**: the lifecycle steps, the data split by day, and the decision trail across runs.
- **Indicators**: typology → red-flag indicator → ledger field (Sankey); each indicator's lift; which flags each
  typology actually trips; the night-time check; how the laundering rate climbs as flags combine; each flag's weight
  in the model.
- **Thresholds**: why 300 alerts a day (validation F1); precision by budget; the parameter sweep behind every rule;
  rule performance.
- **Validation**: a pass / fail test register (out-of-time, benchmark, seeds, shuffled labels, ablations,
  calibration, stability, typology coverage, capacity); PR-AUC by variant; validation vs test; PR curve; daily
  performance; calibration; detection by typology and payment type.
- **Explainability**: SHAP feature importance and summary.
- **Alert review**: the alert queue; grounds for suspicion for the selected alert (flags that fired, typologies it
  matches); its SHAP breakdown.
- **Monitoring**: health checks with warn / breach limits, alert volume, score and feature stability (PSI).
- **Run log**: every pipeline run with its change, reason, results and adopt / reject decision; the validation
  report each run writes.

The sidebar sets the daily alert budget; every page follows it.

## How a run is documented

`pipeline/pipeline.py --version vX` makes one change on top of the previous version, retrains, runs the test suite,
appends a line to the run log and writes `reports/<run>.md`. The run is adopted only if validation PR-AUC doesn't fall
by more than 0.01 and feature drift doesn't get worse; test results are evidence, never used to choose.

- v1.0: baseline.
- v1.1: "to date" counts replaced by 72-hour windows (v1.0 breached the feature PSI limit).
- v1.2: day of week removed (only 4 training days; Thursday never appears in training).

## Results

Split by day: 09-01 is history only, 09-02 to 09-05 train, 09-06 to 09-07 validation (early stopping and
thresholds), 09-08 to 09-10 test (1,345,565 transfers, 1,495 laundering). Every feature uses only earlier data.

At 300 alerts a day, the budget picked on validation:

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
for v in v1.0 v1.1 v1.2; do python pipeline/pipeline.py --version $v; done
cp results/dashboard/*.json data/ && cp results/reports/*.md reports/
```

## Layout

- `app.py`: the dashboard
- `data/`: the pipeline's outputs (one JSON per dataset, `{rows, meta}`)
- `pipeline/pipeline.py`: features, indicators, rules engine, LightGBM, thresholds, SHAP, drift, validation tests,
  run log, model card, report
- `reports/`: one validation report per run
- `tests/test_app.py`: Streamlit AppTest smoke test
