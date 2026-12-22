# aml-monitoring-dashboard

A transaction-monitoring dashboard for anti-money laundering. A LightGBM model with velocity and graph features is
compared against a rules engine, with SHAP explanations and model monitoring. The app is Streamlit + Plotly; the data
is IBM's synthetic AML transactions (HI-Small, 5.08M transfers).

## Pages

- **Overview**: alerts a day, share of laundering caught, false-positive rate and PR-AUC, each against the rules;
  recall by alert budget; alert outcomes; top features; open monitoring flags.
- **Performance**: precision by budget, precision-recall curve, daily recall and precision, calibration.
- **Coverage**: recall by laundering typology and by payment format; hits and precision for each rule.
- **Explainability**: SHAP importance, a beeswarm, and a waterfall for any single alert.
- **Monitoring**: eight checks with warn / breach limits, alerts a day against the budget, score PSI and feature drift.

The sidebar slider sets the daily alert budget and every page follows it.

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
python pipeline/pipeline.py       # about 4 min on 16 cores, peak ~6 GB RAM
cp results/dashboard/*.json data/
```

## Layout

- `app.py`: the dashboard
- `data/`: the pipeline's outputs (one JSON per dataset, `{rows, meta}`)
- `pipeline/pipeline.py`: features, rules engine, LightGBM, thresholds, SHAP, drift, model card
- `tests/test_app.py`: Streamlit AppTest smoke test
