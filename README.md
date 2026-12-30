# aml-monitoring-dashboard

A transaction-monitoring dashboard for anti-money laundering. A scikit-learn gradient-boosting model on
velocity and graph features is compared against a rules engine, with SHAP explanations,
monitoring, and a documented decision for every version. The app is Streamlit + Plotly; the data
is IBM's synthetic AML transactions (HI-Small, 5.08M transfers).

## Pages

The result tabs show the live record: each test day scored by the model live that morning, evaluated in full the
way v1.0 was at launch. The launch evaluation of v1.0 is the evidence for the launch decisions.

What each element means, why it is there and what was left out: [DESIGN.md](DESIGN.md).

Every tab after the Introduction has the same layout: a row of four headline numbers, then a grid of cards of equal
height.

- **Introduction**: purpose, the data split, the approach, key results, the version history and a card for each tab.
- **Overview**: alerts / day, detection rate, false positive rate, PR-AUC; the main charts (detection by budget,
  alert outcomes, top drivers, versions, status). Each card's Details button opens the page behind it.
- **Data**: the dataset by day and split, the feature engineering (pipeline and a catalogue of every feature),
  feature and score distributions and drift, and the data-quality checks.
- **Insights**: findings and decisions. Each finding (drift, model design, features, threshold, calibration,
  coverage, baseline rules) with the decision taken and its status, then the evidence: feature importance across the
  live versions, feature drift with and without retraining, the threshold decision and detection by laundering pattern.
- **Alerts**: caught, missed, false positives, precision; the alert queue; for the selected alert, the red flags that
  fired (grounds for suspicion) and its SHAP score breakdown.
- **Documentation**: the versions as one story.
  - Launch, then new data and model changes in the order they happened: a strip of version cards, the two decision
    rules for each version, the live model against v1.0 left unchanged, the version log, and each version's detail
    and report.
  - Then validation and monitoring (the test register and the daily checks), explainability (SHAP importance and
    summary), how the model works, and the model card.
  - Then the baseline rules: a minimal rule set illustrating how a current system might operate. Each rule's
    description, condition, features, ledger fields, thresholds tested, and precision and volume on test.

The sidebar sets the daily alert budget, then gives a one-line about and the specification (data, split, model,
versions, baseline).

## How versions are documented

`pipeline/pipeline.py` builds the launch version, v1.0, and fully validates it:

- 10 tests, SHAP, the alert queue and monitoring checks.
- A run-log line and `reports/<run>.md`.

`pipeline/pipeline.py --timeline` then plays the three test days forward as one story. Each step changes one thing:

- The model live that morning scores the day.
- Scheduled retrain: once the day's labels are in, the live recipe is retrained on the 4 days before it (v1.0.1, ...).
  Data is assumed clean, so it always goes live. What it changed is recorded: performance and drift on the day, and
  feature importance, against the model it replaces.
- Model change: the next change on the list is tried on top of the live recipe, trained on the same 4 days, and
  judged on that day against the live model. Promoted only if it meets its allowance and its largest feature PSI is
  no worse:
  - v1.1 (features): "so far" counts replaced by 72-hour windows. It may fall 0.01.
  - v1.2 (parameters): a small grid. Each setting is scored on the last training day, and it must gain 0.005.
  - v1.3 (model): logistic regression. Simpler, so it may fall 0.01.
- Every step is logged with its training days, the model it was compared with, both rules' numbers, the importance
  shifts and the outcome. A timeline report is written.

## Results

Split by day: 09-01 is history only, 09-02 to 09-05 train, 09-06 to 09-07 validation (early stopping and
thresholds), 09-08 to 09-10 test (1,345,565 transfers, 1,495 laundering). Every feature uses only earlier data.

v1.0 at launch: validation PR-AUC 0.517, test 0.493; 8 of 10 tests pass (calibration gap 19 pts; laundering
outside the named patterns is only 2% detected).

The version timeline (`reports/timeline-*.md`). Retrains always go live; model changes are judged on the day
against the live model:

- 09-08: v1.0 scores the day (0.522). Its "so far" counts have drifted (PSI 2.97).
  - Retrain, v1.0.1 (trained 09-04 to 09-07): promoted. On the day 0.583 vs 0.522, drift 0.84 vs 2.97.
  - v1.1, 72-hour windows: 0.568 vs 0.583, more than 0.01 lower. Not promoted.
- 09-09: v1.0.1 scores the day (0.507).
  - Retrain, v1.0.2 (trained 09-05 to 09-08): promoted. On the day 0.494 vs 0.507, drift 0.67 vs 1.03.
  - v1.2, parameter grid: the starting settings won the search again, so no gain (0.494 vs 0.494). Not promoted.
- 09-10: v1.0.2 scores the day (0.564).
  - Retrain, v1.0.3 (trained 09-06 to 09-09): promoted. On the day 0.569 vs 0.564, drift 0.94 vs 1.54.
  - v1.3, logistic regression: 0.342. Not promoted.
- Live at the end: v1.0.3, the launch recipe on newer days. None of the three model changes was promoted.
- Benefit of model updates: on 09-09 and 09-10 the live model scored 0.507 and 0.564, against 0.451 and 0.506 for
  v1.0 left unchanged. In the top 300 a day that is 221 vs 197 and 209 vs 190 laundering transfers caught.
- Models rebuild bit for bit on the same number of CPU threads: the same seed and data give the same model
  fingerprints. A different thread count changes the fingerprints; results agree to the third decimal (the logistic
  regression challenger moved from 0.339 to 0.342 between a 16-thread and a 14-thread run).

The live record (what the result tabs show): each test day scored by the model live that morning (v1.0, v1.0.1,
v1.0.2), with each model's cut-off set on the days it was last assessed on. At 300 alerts a day:

- 288 alerts a day (318, 272, 274), 43% of laundering detected (649 of 1,495), 75% of alerts are laundering.
- PR-AUC 0.528, against 0.493 for v1.0 left unchanged.
- Baseline rules as at launch: 688 alerts a day, 2.5% detected.
- Current model v1.0.3, top drivers: payment format, sender PageRank, sender's distinct payees, amount.

v1.0 at 300 alerts a day, the budget picked on validation:

- Model: 297 alerts a day on test, 41% of laundering caught, 69% of alerts are laundering. PR-AUC 0.493.
- Rules (six scenarios tuned on the training days): 688 alerts a day, 2.5% caught, 1.8% of alerts are laundering.
  PR-AUC 0.020. Their cut is set on validation too (300 a day there); more transfers trip them on the test days.
- Random ranking would give a PR-AUC of 0.001.

Things a reviewer would push back on:

- 87% of test-period laundering is ACH, a quirk of the simulator, so payment format comes out as the top feature.
- The "so far" counts grow with time by construction and show as drift (max feature PSI 1.56). v1.1 tries
  72-hour windows instead; regular retraining turned out to be enough.
- Each timeline decision rests on one day of about 500 laundering transfers.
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
