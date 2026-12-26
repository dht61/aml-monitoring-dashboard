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
- **Documentation**: two kinds of version, shown separately.
  - Model changes: the two decision rules by version (validation PR-AUC, feature drift), the version log, and each
    version's change, reason, decision, tests and validation report.
  - Data refreshes: the live recipe retrained on newer days, with each test day's PR-AUC and drift against the
    never-refreshed model, and the refresh log.
  - Then explainability (SHAP importance and summary), how the model works, and the model card.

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

`pipeline/pipeline.py --refresh` is the other kind of version: same recipe, newer data. It plays the three test days
forward one at a time:

- The model live that morning scores the day.
- Once the day's labels are in, the live recipe (same features, settings and tree count) is retrained on the 4 days
  before it, giving v1.0.1, v1.0.2 and so on.
- The retrained model replaces the live one only if its PR-AUC on that day is at least as high and its largest
  feature PSI (that day against its own training days) is no worse.
- Each refresh is logged with its training days, trigger (a drift breach or the schedule) and decision, and a
  report is written.

## Results

Split by day: 09-01 is history only, 09-02 to 09-05 train, 09-06 to 09-07 validation (early stopping and
thresholds), 09-08 to 09-10 test (1,345,565 transfers, 1,495 laundering). Every feature uses only earlier data.

Version decisions (validation PR-AUC decides; test is evidence):

- v1.0 baseline: adopted. Validation 0.517, test 0.493; 8 of 10 tests pass (calibration gap 19 pts; laundering
  outside the named patterns is only 2% detected).
- v1.1 72-hour windows: rejected. Drift fell (max feature PSI 1.56 to 1.23) but validation PR-AUC fell to 0.481,
  more than the 0.01 allowed.
- v1.2 parameter search (on v1.0): rejected. The current setting stayed best (0.517); the other settings scored 0.40
  to 0.42, so there was no gain of 0.005 to adopt. The run's decision note prints the required gain rounded to
  0.01; the rule was 0.005 (a formatting bug, fixed after the run).
- v1.3 logistic regression (on v1.0): rejected. Validation 0.203 vs 0.517; better calibrated (9 of 10 tests pass)
  but far weaker.

Data refreshes (same v1.0 recipe, newer days; each judged on the newest labelled day):

- v1.0.1, trained 09-04 to 09-07, judged on 09-08: adopted. PR-AUC 0.583 vs 0.522 for v1.0; max feature PSI 0.84
  vs 2.97. Triggered by v1.0's drift breach.
- v1.0.2, trained 09-05 to 09-08, judged on 09-09: rejected. PR-AUC 0.494 vs 0.507 for v1.0.1, so v1.0.1 stayed
  live. One day is a small sample, and the rule doesn't bend for "more recent".
- Against v1.0 never refreshed: 09-09 PR-AUC 0.507 vs 0.451 (221 vs 197 laundering caught in the day's top 300);
  09-10 0.551 vs 0.506 (209 vs 190).
- Drift falls after the refresh but stays above the 0.25 breach limit, because the "so far" counts keep growing.
  Refreshing slows that down; it doesn't fix it.
- These PSI values are against each model's training days, so they differ from the 1.56 above, which is measured
  against the validation days.

v1.0 at 300 alerts a day, the budget picked on validation:

- Model: 297 alerts a day on test, 41% of laundering caught, 69% of alerts are laundering. PR-AUC 0.493.
- Rules (six scenarios tuned on the training days): 688 alerts a day, 2.5% caught, 1.8% of alerts are laundering.
  PR-AUC 0.020. Rule scores only take a few values, so they can't be cut at exactly 300.
- Random ranking would give a PR-AUC of 0.001.

Things a reviewer would push back on:

- 87% of test-period laundering is ACH, a quirk of the simulator, so payment format comes out as the top feature.
- The "so far" counts grow with time by construction and show as drift (max feature PSI 1.56). The windowed
  version (v1.1) drifts less but ranks worse, so it was not adopted.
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
python pipeline/pipeline.py --refresh
cp results/dashboard/*.json data/ && cp results/reports/*.md reports/
```

## Layout

- `app.py`: the dashboard
- `data/`: the pipeline's outputs (one JSON per dataset, `{rows, meta}`)
- `pipeline/pipeline.py`: features, indicators, rules engine, model (sklearn), thresholds, SHAP, drift, validation tests,
  run log, model card, report
- `reports/`: one validation report per run
- `tests/test_app.py`: Streamlit AppTest smoke test
