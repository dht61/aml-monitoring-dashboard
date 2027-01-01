# Review response (January 2027)

Each review comment, what was changed, and where to see it. The review was given partly in Vietnamese; comments are
translated here. Status is Done, Clarified (answered without a change) or Open.

## Introduction

- **Comment:** too generic; a reader gains no information.
  - **Change:** rewritten around the data and the approach. Results and the version log removed from it.
  - **Where:** Introduction tab.
  - **Status:** Done.
- **Comment:** replace the stage table (dates, transfers, laundering, purpose) with a description of the dataset: what
  the fields are and mean, what the label is, how many rows, the label rate.
  - **Change:** a Dataset panel with the source, size, laundering count and rate (about 1 in 1,100), what the label
    means and how it differs from a bank's labels, a table of every raw field and its meaning, and the 33 engineered
    features the model reads, in their three groups (transaction 8, velocity 15, network 10), with a pointer to the
    feature catalogue. The daily volumes were removed, as a later comment found them unhelpful.
  - **Where:** Introduction, Dataset.
  - **Status:** Done.
- **Comment:** observations on the dataset: its characteristics and what stands out (imbalance, null fields).
  - **Change:** an Observations panel, computed from the data-quality checks and the test days: severe class imbalance
    and how it is handled, no missing fields (missing values appear only in engineered features), duplicates kept,
    laundering concentrated in ACH, laundering outside the named patterns, trailing days removed, uneven daily volume,
    currencies converted.
  - **Where:** Introduction, Observations.
  - **Status:** Done.
- **Comment:** the approach to the dataset, in general terms: highlight the feature engineering (how categoricals are
  encoded, which methods, whether variables are grouped).
  - **Change:** a Feature engineering approach panel: normalisation and log transform, categorical encoding (native
    categorical splits in gradient boosting, categories fixed on the training days, no one-hot or target encoding for
    the model), time-window aggregation, recency and ratios, relationship and network features, no scaling or binning
    for the model, grouping (none; correlated pairs listed as candidates), leakage control. Each technique is detailed
    on the Data tab.
  - **Where:** Introduction, Feature engineering approach; Data, Feature engineering.
  - **Status:** Done. The reference link in the review could not be opened; the techniques follow standard practice.
- **Comment:** describe how the sample data becomes a real application: split by time, validate training batches with
  simulated historical data, and how batches are built (weekly, monthly; new data only, or old and new together).
  - **Change:** a From sample data to production panel: a time-ordered split; each day is one batch of simulated
    historical data (a week or a month in production); each retrain uses a sliding window of the latest four batches,
    and why it was chosen over an expanding window of old and new data; retraining and walk-forward assessment on every
    batch; the label-delay caveat.
  - **Where:** Introduction, From sample data to production.
  - **Status:** Done.
- **Comment:** results belong in the overview; the version log is already in Documentation.
  - **Change:** the Key results and Version history panels removed from the Introduction. Results are on Model
    Details; the version log stays on Documentation.
  - **Status:** Done.
- **Comment (discussion):** the volume numbers add nothing, since any prediction goes through those steps; high-level
  numbers must be helpful.
  - **Change:** the volume table removed. Model Details leads with detection, precision and PR-AUC against the
    baselines.
  - **Status:** Done.

## Overview, now Model Details

- **Comment:** rename it Model Details.
  - **Status:** Done.
- **Comment:** add a note explaining what the baseline is and where it comes from.
  - **Change:** a Baselines panel explaining both baselines; the rules benchmark is pointed to on Documentation.
  - **Status:** Done.
- **Comment:** two baselines: a simulated industry baseline the user can set (default about 30%), and a simulated
  historical baseline, the performance of the best model trained in the assumed past.
  - **Change:** the industry baseline is a detection rate at the same alert volume, entered by the user (default 30%);
    it appears as a headline number, a dotted line on the detection chart, and the reference for "Against industry
    baseline". The historical baseline is v1.0, the launch model, scored on the same days at the same budget without
    retraining; every headline number, the detection chart, the alert outcomes and the Alerts tab compare against it.
  - **Status:** Done. The industry baseline is defined as a detection rate; it can be changed to precision if that is
    the intended measure.
- **Comment:** the status chart cannot be understood; to show the model is fine, the status should read passed.
  - **Change:** the status is now a verdict with a checklist: Passed, Passed with conditions, or Failed, with the rule
    for each, then every validation test with a tick or a cross (failed tests show their condition) and every
    monitoring check outside its limits.
  - **Status:** Done. The verdict is Passed with conditions, because two non-critical tests genuinely fail (calibration,
    coverage of laundering outside the named patterns). Adding a calibration step would turn the first to a pass; that
    is a model change, not made here.

## Data

- **Comment:** the four headline numbers: it is unclear what the data check is, which checks exist, and what is done
  about the ones that do not pass.
  - **Change:** the headline reads "Data quality checks", its tooltip lists the checks, and the data-quality table at
    the bottom gives each check, its result, status and the action taken (for example: duplicates kept as too few to
    matter; trailing days removed from all modelling and evaluation).
  - **Status:** Done.
- **Comment:** show the distribution first, drawn on the timeframe the model is trained on (weekly batches mean weekly
  distributions); drift follows the distribution and compares the current batch with the previous one.
  - **Change:** Distributions by batch comes first: each feature's percentile bands and median per batch (one day), with
    each batch's role, and the selected batch against the previous batch decile by decile. Drift between batches
    follows: PSI of every feature in every batch against the previous batch. Drift of the live model against its own
    training days moved to Documentation.
  - **Where:** Data, Distributions by batch and Drift between batches.
  - **Status:** Done.
- **Comment:** the feature engineering part should describe how features are engineered.
  - **Change:** a Techniques table: each technique, the features it produces, the method and the reason. The
    correlation heatmap (which features could be combined) and the feature catalogue follow.
  - **Status:** Done.
- **Comment:** move the weight-of-evidence and information-value charts to feature explainability, with SHAP.
  - **Change:** both moved to Documentation, Explainability, next to feature importance and the SHAP summary, with an
    interpretation of where they differ from SHAP.
  - **Status:** Done.

## Insights, now Model Tuning

- **Comment:** it is unclear where the insights and recommendations come from; above/below-the-line is referenced with
  no results shown. Remove them.
  - **Change:** the insights, recommendations, capacity chart and red-flag chart removed. The control findings moved to
    Documentation, Validation and monitoring.
  - **Status:** Done.
- **Comment:** replace with Model Tuning: a ROC curve and a volume-against-probability chart, choose the threshold from
  them, and include the other parameters that affect tuning and volume.
  - **Change:** ROC curve (validation and test, false-positive rate on a log scale, chosen threshold marked), alert
    volume by probability threshold (validation and test, with the budget and the chosen threshold), the threshold
    decision (precision, recall and F1 by budget) and what the selected threshold gives and why; the score
    distribution by batch; a parameters table (budget, threshold, learning rate, leaves, minimum leaf size, L2, trees,
    training window, retraining frequency, class imbalance) with each parameter's effect on the model and on volume
    and how it was set; the parameter search.
  - **Status:** Done.

## Alerts

- **Comment:** are alerts raised per transaction?
  - **Change:** yes; a note on the tab says so and that, in production, alerts on one account would be grouped into one
    case.
  - **Status:** Clarified.
- **Comment:** split the outcome column into predicted outcome and actual outcome.
  - **Change:** separate Predicted and Actual columns; the grounds panel shows both.
  - **Status:** Done. Every row in the queue is an alert, so Predicted always reads Suspicious; showing missed
    laundering as well would need the pipeline to export non-alerted transfers.
- **Comment:** clicking a row in the alert queue should drive the grounds-for-suspicion panel.
  - **Change:** the selectbox removed; the selected row drives the grounds panel and the score breakdown.
  - **Status:** Done.
- **Comment:** add a filter by feature and the distribution of the alerted feature.
  - **Change:** filters for payment format, red flag, actual outcome, model, and any feature with a value range, over
    every alert of the live record (not a sample); a chart of the chosen feature among the filtered alerts, by actual
    outcome.
  - **Status:** Done.

## Data and pipeline changes behind the review

- The pipeline now writes: the ROC curve and a threshold sweep for the launch model; each feature's distribution per
  batch, batch-over-batch PSI and the decile comparison; and every alert of the live record with its feature values,
  grounds and SHAP breakdown. One rerun produces them.
