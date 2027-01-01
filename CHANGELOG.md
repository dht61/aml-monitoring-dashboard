# Changelog

What changed, by date. Commit history has the detail; DESIGN.md explains what each element means and why it is there;
REVIEW_RESPONSE.md maps the January 2027 review to its changes.

## 2027-01-02: review changes

- Introduction made specific: dataset description with a field table, observations computed from the data, the feature
  engineering approach, and how ten days of sample data simulate production (time-ordered split, daily batches, sliding
  four-batch window, walk-forward assessment). Results, version log and daily volumes removed from it.
- Overview renamed Model Details: two baselines (simulated industry, set by the user, default 30%; simulated historical,
  v1.0 left unchanged) explained in a note; headline numbers, detection chart and alert outcomes compare against them;
  the status is a verdict (passed, passed with conditions, failed) with a checklist.
- Data: distributions drawn per training batch; drift of each batch against the previous batch; feature engineering as
  a techniques table, correlation and catalogue; data quality with the action taken on each check. Model drift against
  training days moved to Documentation.
- Insights removed and replaced by Model Tuning: ROC curve, alert volume by probability threshold, threshold decision
  and selected threshold, score distribution by batch, tuning parameters and the parameter search.
- Alerts: every live alert instead of a sample of 60; filters by payment format, red flag, actual outcome, model and
  feature range; separate predicted and actual outcomes; row selection drives the grounds and the score breakdown; the
  chosen feature's distribution among the filtered alerts.
- Documentation: control findings, model drift and detection by laundering pattern under Validation and monitoring;
  information value, weight of evidence and importance by version under Explainability; rules section renamed Rules
  benchmark.
- Pipeline: ROC curve and threshold sweep; per-batch feature distributions, batch-over-batch PSI and decile
  comparisons; every live alert with feature values, grounds and SHAP.
- Records: this changelog and REVIEW_RESPONSE.md.
- Pipeline rerun (14 cores) for the review data: every model, version decision and live-record figure matches the
  previous run (288 alerts a day, 43.4% detection, 75% precision, PR-AUC 0.528). New data files: roc_curve,
  threshold_sweep, feature_batches, feature_batch_psi, feature_batch_bins; live_alert_queue now holds all 864 live
  alerts. Reports replaced by the new run's.
- App test: the Data step passed a display label back to the feature selector, and this Streamlit version's test
  harness formats the value again, so labels (and selecting by position) fail. The test now sets the raw feature name,
  one numeric and one categorical feature; the version loop on Documentation uses raw version names for the same
  reason. The app itself was unchanged. The full app test now passes on the pushed code and data: every tab opens,
  budget and industry-baseline changes, Data feature selection (numeric and categorical), Model Tuning and the Alerts
  filters, with no pending panels.
- Introduction, Dataset: the 33 engineered features the model reads, in three groups (transaction 8, velocity 15,
  network 10), with what each group measures; counts read from the data.

## 2026-12-30

- Timeline results: retrains always promoted with what they changed recorded (training days, performance and drift on
  the day, feature importance); only model changes judged; outcomes worded promoted or not promoted.
- Live record: each test day scored by the model live that morning, evaluated in full like the launch (every budget,
  calibration, drift, coverage, SHAP for the current model, alerts explained by the model live that day); result tabs
  switched to it.
- Rules documented: description, condition, features and fields read, thresholds tested, performance; renamed as a
  benchmark later.
- Sidebar: budget on top with how it becomes a cut-off, about, specification.
- Introduction tab added; professional wording across the tabs; layout alignment (row heights, Details buttons,
  column widths).
- Validation tests and monitoring checks as explained tables (category, purpose, method, definition, frequency,
  breakdown, limits); two new checks (payment-format coverage, top-driver stability).
- Findings generated from checks through a fixed decision policy (severity, urgency, response from templates filled
  with each finding's figures).
- Data tab: dataset, feature engineering (information value, weight of evidence, correlation, catalogue), distributions
  and drift, data quality; current model's drift on the last day.
- Data reloads when the files change; pushes go through the current VS Code sign-in socket.

## 2026-12-26 to 2026-12-27

- Data refreshes added (same recipe retrained on newer days), then shown with model changes as one timeline: launch,
  then each test day a retrain and one model change, each judged against the live model.

## 2026-12-23

- Pages settled on Overview, Insights, Alerts and Documentation; Overview shows the main charts with Details links; the
  same layout on every page; DESIGN.md records what each element means and why it is there.
- Versions v1.1 to v1.3 built on v1.0, each changing one thing; reports per version.

## 2026-12-22

- First build: pipeline with velocity and network features, a rules engine, SHAP and drift checks; Streamlit dashboard
  with a smoke test; scikit-learn models (gradient boosting, with logistic regression as a challenger); one model with
  one change per version.
