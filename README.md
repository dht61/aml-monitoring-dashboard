# aml-monitoring-dashboard

A transaction-monitoring dashboard for anti-money laundering. A scikit-learn gradient-boosting model on
velocity and graph features is compared against a rules engine, with SHAP explanations,
monitoring, and a documented decision for every version. The app is Streamlit + Plotly; the data
is IBM's synthetic AML transactions (HI-Small, 5.08M transfers).

## Pages

What each element means, why it is there and what was left out: [DESIGN.md](DESIGN.md).

Every page has the same layout: a row of four headline numbers, then a grid of cards of equal height.

- **Overview**: alerts / day, detection rate, false positive rate, PR-AUC; the main charts (detection by budget,
  alert outcomes, top drivers, versions, status). Each card's Details button opens the page behind it.
- **Insights**: discrimination, calibration and stability. Detection by budget, the threshold decision (validation
  precision / recall / F1), the validation test register and the monitoring checks.
- **Alerts**: caught, missed, false positives, precision; the alert queue; for the selected alert, the red flags that
  fired (grounds for suspicion) and its SHAP score breakdown.
- **Documentation**: the versions as one story.
  - Launch, then new data and model changes in the order they happened: a strip of version cards, the two decision
    rules for each version, the live model against v1.0 never changed, the version log, and each version's detail
    and report.
  - Then explainability (SHAP importance and summary), how the model works, and the model card.

The sidebar sets the daily alert budget.

## How versions are documented

`pipeline/pipeline.py` builds the launch version, v1.0, and fully validates it:

- 10 tests, SHAP, the alert queue and monitoring checks.
- A run-log line and `reports/<run>.md`.

`pipeline/pipeline.py --timeline` then plays the three test days forward as one story. Each step changes one thing:

- The model live that morning scores the day.
- New data: once the day's labels are in, the live recipe is retrained on the 4 days before it (v1.0.1, ...).
- Model change: the next change on the list is tried on top of the live recipe, trained on the same 4 days:
  - v1.1 (features): "so far" counts replaced by 72-hour windows. It may fall 0.01.
  - v1.2 (parameters): a small grid. Each setting is scored on the last training day, and it must gain 0.005.
  - v1.3 (model): logistic regression. Simpler, so it may fall 0.01.
- Each candidate is judged on that day, which it never trained on, against the model live at that point. A
  refresh must not score lower; a change must meet its allowance. In both cases the largest feature PSI must not
  get worse.
- Every step is logged with its training days, the model it was judged against, both rules' numbers and the
  decision. A timeline report is written.

## Results

Split by day: 09-01 is history only, 09-02 to 09-05 train, 09-06 to 09-07 validation (early stopping and
thresholds), 09-08 to 09-10 test (1,345,565 transfers, 1,495 laundering). Every feature uses only earlier data.

v1.0 at launch: validation PR-AUC 0.517, test 0.493; 8 of 10 tests pass (calibration gap 19 pts; laundering
outside the named patterns is only 2% detected).

The version timeline: results to follow.

v1.0 at 300 alerts a day, the budget picked on validation:

- Model: 297 alerts a day on test, 41% of laundering caught, 69% of alerts are laundering. PR-AUC 0.493.
- Rules (six scenarios tuned on the training days): 688 alerts a day, 2.5% caught, 1.8% of alerts are laundering.
  PR-AUC 0.020. Rule scores only take a few values, so they can't be cut at exactly 300.
- Random ranking would give a PR-AUC of 0.001.

Things a reviewer would push back on:

- 87% of test-period laundering is ACH, a quirk of the simulator, so payment format comes out as the top feature.
- The "so far" counts grow with time by construction and show as drift (max feature PSI 1.56). v1.1 tries
  72-hour windows instead.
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
python pipeline/pipeline.py
python pipeline/pipeline.py --timeline
cp results/dashboard/*.json data/ && cp results/reports/*.md reports/
```

## Layout

- `app.py`: the dashboard
- `data/`: the pipeline's outputs (one JSON per dataset, `{rows, meta}`)
- `pipeline/pipeline.py`: features, indicators, rules engine, model (sklearn), thresholds, SHAP, drift, validation tests,
  run log, model card, report
- `reports/`: one validation report per run
- `tests/test_app.py`: Streamlit AppTest smoke test
