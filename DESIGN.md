# Dashboard design: what each element means and why it is there

The dashboard could show far more than it does. This note records what each element means and why it made the cut,
and lists what was left out and why.

## How elements were chosen

An element stays only if it answers one of five questions that a model reviewer, a monitoring team or a regulator
would ask of a transaction-monitoring model:

1. Does it work? Performance on unseen days, against the current rules.
2. Can the numbers be trusted? Out-of-time testing, a test register, calibration, stability.
3. Why did it alert? Explanations for the model overall and for each alert, in words an investigator can use.
4. Is it under control? One change per version, a decision rule fixed in advance, monitoring limits.
5. Can it be audited? A model card, a report per run, and fingerprints of the data, model and code.

These follow the three parts of model validation in SR 11-7, the US supervisory guidance on model risk that banks
widely use as a reference:

- Conceptual soundness: how it works, the model card, and features built from laundering typologies.
- Ongoing monitoring: the monitoring checks and the benchmark against the rules.
- Outcomes analysis: test-period results and alert outcomes.

The red flags behind each alert follow the "grounds for suspicion" that a suspicious matter report has to state.

Layout rules, from dashboard design guidance (Tableau, Microsoft Power BI, Stephen Few) and Streamlit's dashboard
guide:

- A row of four headline numbers sits at the top of every tab except the Introduction.
- The main chart is the largest and sits top-left. A few supporting cards go beside it and below.
- About 6 to 8 visuals per tab, one subject per tab.
- Cards in a row are the same height.
- If one number answers the question, show the number, not a chart.
- If a question is answered on another page, link to it rather than repeat it.
- The rules are grey and the model is blue. Green, amber and red are used only for status.

Monitoring is grouped the way model-risk tools group it: discrimination (how well it ranks), calibration (whether
the scores mean what they say) and stability (whether inputs and outputs shift). Versions are shown the way
champion/challenger tools show them: the live model, the challengers, and the rule for promoting one.

A model changes in two ways, and the versions are shown as one story that mixes both, in the order they happened:

- **Scheduled retrain:** the recipe stays the same and the training days move forward. Data reaching the model is
  assumed clean, so a retrain always goes live. What is recorded is what it changed against the model it replaces:
  the training days, performance and drift on the day, and feature importance.
- **Model change:** the training days stay the same and one thing in the recipe changes (features, settings or
  model type). It is a challenger: promoted only if it meets its criteria against the live model, otherwise the
  live model is retained.
- Each step changes exactly one of the two. So when a version wins or loses, it is clear which change did it.
- The story starts at launch (v1.0, fully validated). Then each test day plays out:
  - The model live that morning scores the day.
  - Once the day's labels are in, the live recipe is retrained on the 4 days before it and goes live.
  - Then the next change on the list is tried on the same 4 days and judged on that day, which it never trained
    on, against the live model.
  - The live model then scores the next day.

## Live record and launch evaluation

The result tabs show the **live record**: each test day scored by the model that was live that morning (v1.0 on
8 Sep, v1.0.1 on 9 Sep, v1.0.2 on 10 Sep), evaluated in full, the way v1.0 was evaluated at launch: every budget,
the baseline rules at the same budget, calibration, drift, coverage by typology and payment format, and an alert
queue explained by the model live on each alert's day. Key risk drivers and the explainability charts show the
current model (the last one promoted).

- Each live model's cut-off is set on the days it was last assessed on (validation for v1.0, then each retrain's
  assessment day) to give the budget there, and applied unchanged to the next day. The baseline rules keep their
  cut-off from validation.
- The launch evaluation of v1.0 stays the evidence for the launch decisions: the threshold decision (validation F1)
  and the validation test register.
- Why: the dashboard should show the current state of the system, and the live record is what investigators would
  actually have received. The current model has no later day to run on, because the data ends on 10 Sep.

## Shared elements

- **Alert budget (sidebar, top):** how many alerts a day investigators can work.
  - Each live model's score cut-off is set on the days it was last assessed on to give this many alerts a day there,
    and applied unchanged to the next batch. Every performance number follows the slider.
  - A short note under the slider gives the alerts a day the live models and the historical baseline actually raise.
  - Why: alert capacity is the real constraint in a monitoring team. It sits at the top so it is always in view.
- **About and Specification (sidebar):** what the dashboard is, why gradient boosting was chosen (simplicity of use),
  and the facts every number rests on: data, split, model, versions, baselines, explainability method.
- **Scope line:** under the tab bar on Model Details, Data, Model Tuning and Alerts: the live record's period, the models
  live on each day, the current model and the budget.
- **Six tabs:** Introduction, Model Details, Data, Model Tuning, Alerts and Documentation.
  - Why: one subject per tab, in the order a reviewer follows: what the data is and how it is used, how the model
    performs, what the inputs look like over time, how the threshold and parameters were set, what investigators work,
    and how it is governed.

## Introduction

Specific rather than generic: what the data is, what stands out in it, how it is turned into features, and how ten
days of sample data simulate a production cycle. Results and the version log live on the other tabs.

- **Dataset:** source (IBM AMLworld, HI-Small), size, laundering count and rate, what the label means and how it
  differs from a bank's labels, and a table of the raw fields and their meaning.
- **Observations:** computed from the data quality checks and the test days: severe class imbalance and how it is
  handled (PR-AUC and a fixed budget, no resampling), no missing fields, duplicates kept, laundering concentrated in
  ACH, laundering outside the named patterns, trailing days removed, uneven daily volume, currencies converted.
- **Feature engineering approach:** normalisation and log transform, categorical encoding (native categorical splits,
  no one-hot or target encoding), time-window aggregation, recency and ratios, relationship and network features, no
  scaling or binning for the model, grouping (none; correlated pairs listed), leakage control.
- **From sample data to production:** the time-ordered split, one day as one batch (a week or a month in production),
  the sliding four-batch training window and why it was chosen over an expanding window, retraining and walk-forward
  assessment on every batch, and the label-delay caveat.
- **Tab cards:** one card per tab with what it holds and an Open button.

## Model Details

Results of the live record against two baselines, the drivers, the versions and the validation status.

- **Detection rate, Alert precision, PR-AUC, Against industry baseline:** the first three against the historical
  baseline; the fourth is detection against the industry baseline.
- **Baselines:** a short explanation of both, with the industry detection rate as an input.
  - Simulated industry baseline: the detection rate a typical rules-based system achieves at the same alert volume.
    Published figures vary by institution, so the user sets it; default 30%.
  - Simulated historical baseline: the best model trained before the current period, v1.0 at launch, scored on the same
    days at the same budget without retraining.
  - The rules benchmark is documented on the Documentation tab.
- **Detection rate by budget:** the live record and the historical baseline at every budget, with the industry baseline
  as a dotted line.
- **Alert outcomes:** detected, missed, false positives and cleared over the test days, each with the historical
  baseline's count.
- **Key risk drivers:** the current model's six most important features.
- **Version history:** every version in order, scored on the day it was assessed; blue means promoted.
- **Status:** a verdict and a checklist.
  - Passed: every validation test passed and no monitoring breach. Passed with conditions: only non-critical tests
    failed, or a monitoring limit is breached, each with an action. Failed: a critical test failed (out-of-time
    performance, the rules benchmark, sampling uncertainty, leakage, daily stability, capacity).
  - Below the verdict, every validation test with a tick or cross (failed tests show their condition) and every
    monitoring check outside its limits.
  - Why: a reviewer sees at once whether the model may be used, and on what conditions.

## Data

What the inputs look like batch by batch, how they drift, how each is engineered, and the checks on the raw data.

- **Transfers, Laundering rate, Features, Data quality checks:** the size of the data, its laundering rate, the number of
  engineered features, and the checks passed; the tooltip lists the checks and points to the table at the bottom.
- **Distributions by batch:** one batch is one day, the unit the model is retrained on.
  - Distribution by batch: for a chosen feature, the 5th to 95th and 25th to 75th percentile bands and the median for
    every batch, labelled with each batch's role; category shares for categorical features; optional log scale.
  - Batch against the previous batch: the batch's share in each decile of the previous batch (10% each when nothing
    changes), with each bin's contribution to the PSI.
  - Why: a distribution only means something on the timeframe the model is trained on, and drift is read against the
    batch before.
- **Drift between batches:** PSI of every feature in every batch against the previous batch, banded stable, watch and
  breach; drift by construction (history-dependent features against pure time windows); and the five largest batch
  drifts. Drift of the live model against its own training days is on the Documentation tab.
- **Feature engineering:** how each feature is built.
  - Techniques: each technique, the features it produces, the method and the reason (normalisation, log transform,
    categorical encoding, flags, time-window aggregation, recency, ratios, relationship and network features, missing
    values, scaling and binning, grouping and selection, leakage control).
  - Feature correlation and redundant pairs: which features could be combined.
  - Feature catalogue: every feature with its group, technique, definition, window, source fields and rank.
- **Dataset:** four compact cards: transfers and laundering rate by batch, the payment format mix and laundering by
  pattern on the test days.
- **Data quality:** every check run on the ledger before modelling, its result, status and the action taken.

## Model Tuning

How the probability threshold and the parameters were set.

- **Probability threshold, Alerts per day at threshold, ROC-AUC, Trees:** the chosen threshold, the volume it gives on
  the validation and test days, the launch model's ROC-AUC, and the tree count.
- **ROC curve:** validation and test, with the false-positive rate on a log scale (where an alert budget operates) and
  the chosen threshold marked.
- **Alert volume by probability threshold:** alerts a day on the validation and test days at every threshold, with the
  budget and the chosen threshold.
- **Threshold decision and selected threshold:** precision, recall and F1 at each budget on the validation days, and
  what the chosen threshold gives (volume, detection, precision, false-positive rate) and why it was chosen.
  - Why: the threshold is read off the ROC curve and the volume chart together; F1 on the validation days picks it.
- **Score distribution by batch:** each batch's scores against the days the live model's threshold was set on, with
  the threshold; explains why the daily volume moves.
- **Tuning parameters:** every parameter that affects the model or the alert volume, its value, its effect and how it
  was set (budget, threshold, learning rate, leaves, minimum leaf size, L2, trees, training window, retraining
  frequency, class-imbalance handling), and the v1.2 parameter search.

## Alerts

What an investigator works, and why each alert fired.

- **Detected, missed, false positives, alert precision:** the outcomes at the current budget, against the historical
  baseline.
- **Note:** alerts are raised per transfer; in production, alerts on one account would be grouped into a case.
- **Filters:** payment format, red flag, actual outcome, model, and any feature with a value range.
- **Alert queue:** every alert of the live record that matches the filters, with separate Predicted and Actual columns.
  Selecting a row drives the two panels below.
- **Grounds for suspicion:** the red flags that fired for the selected alert, written as sentences, the matching
  typologies, and the predicted and actual outcome.
- **Score breakdown:** the SHAP waterfall of the selected alert, from the base value to its score.
- **Feature distribution among alerts:** the chosen feature across the filtered alerts, by actual outcome, so a reviewer
  sees which values lead to true and which to false alerts.

## Documentation

Control first, then explanation, then the model and the rules benchmark.

- **Version history:** the version timeline, the two promotion criteria, the benefit of model updates, the version log
  and the version detail (as before).
- **Validation and monitoring:**
  - Validation tests: test, category (the SR 11-7 validation element), purpose, method, criterion, result and outcome.
  - Monitoring checks: check, category, definition, frequency, breakdown, value, limits and status, on the live record.
  - Control findings and responses: every failed test and check outside its limits, with severity, urgency and
    response from the decision policy.
  - Model drift: PSI of every feature against the training days of the model live that day, and of the current model on
    the last day; the largest drift retrained against unchanged; detection by laundering pattern.
- **Explainability:** feature importance and the SHAP summary; information value by feature and weight of evidence by
  bin (the standalone relationship with laundering on the training days) with an interpretation of where they differ
  from SHAP; feature importance by version.
- **Model:** how a transfer becomes an alert, and the model card.
- **Rules benchmark:** the six rules with their description, condition, features, fields, thresholds tested, and
  precision, volume and detections on test.

## Left out, and why

- **Separate precision-recall curve:** detection by budget is the same information, in units a team can staff to.
- **Calibration chart:** one number (the gap) and a test answer the question. The model is used to rank, not to
  quote probabilities.
- **Daily charts of alert volume, score drift and feature drift:** each is reduced to a monitoring check with
  limits. The daily data stays in the pipeline outputs.
- **Rule tuning charts:** the settings tried are listed in the rules table. A chart per rule would document the
  benchmark in more detail than the model.
- **Operational metrics** (time to close an alert, case backlog, suspicious-report conversion, customer risk
  tiers): they need case and customer data this dataset doesn't have.
- **Name screening (fuzzy matching against sanctions lists):** a separate control. The data has account numbers but
  no names.
- **LIME and partial dependence plots:** SHAP is exact for tree models and adds up to the score. LIME is an
  approximation, and partial dependence is global only.
- **Model gain importance:** biased towards features with many split points. SHAP importance is consistent.
- **A full test register and SHAP for every version after launch:** each step gets the two rules only, on one day.
  In a bank, a model change would get the full validation that v1.0 had before going live. Here that is left out
  to keep the story short, and the timeline report says so.
- **A growing training window:** a sliding 4-day window keeps the training size fixed, so a refresh tests whether
  more recent data helps, not whether more data does.
- **Separate views for refreshes and model changes:** they were shown apart at first. One timeline tells the story
  better: each step follows from the one before.

## Changes after review (January 2027)

Comment by comment in [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md); every change by date in [CHANGELOG.md](CHANGELOG.md).

- Introduction made specific: dataset description and observations, the feature engineering approach, and how the
  sample data simulates production; results and the version log removed from it.
- Overview renamed Model Details, with two baselines (simulated industry, set by the user; simulated historical, v1.0
  left unchanged) explained in a short note, and a status verdict instead of a list of exceptions.
- Data: distributions drawn per training batch and compared with the previous batch; feature engineering describes each
  technique; data quality lists the action taken on each check; information value and weight of evidence moved to
  explainability.
- Insights and recommendations removed; replaced by Model Tuning (ROC curve, alert volume by threshold, threshold
  selection, score distribution, parameters).
- Alerts: every alert instead of a sample, filters by payment format, red flag, outcome, model and feature, separate
  predicted and actual outcomes, row selection driving the grounds and breakdown, and the feature distribution among
  alerts.

## Wording

Labels, captions and tooltips use report language: single-word or standard headings ("Detected", "Criterion 1",
"Comparison model", "Benefit of model updates"), "baseline" for the rules, "per day" rather than "/day", and status
words (Within limits, Warning, Breach) rather than codes. Plain explanations belong in this file, not on the page.
