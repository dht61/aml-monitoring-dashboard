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

- A row of four headline numbers sits at the top of every page.
- The main chart is the largest and sits top-left. A few supporting cards go beside it and below.
- About 6 to 8 visuals per page, one subject per page.
- Cards in a row are the same height.
- If one number answers the question, show the number, not a chart.
- If a question is answered on another page, link to it rather than repeat it.
- The rules are grey and the model is blue. Green, amber and red are used only for status.

Monitoring is grouped the way model-risk tools group it: discrimination (how well it ranks), calibration (whether
the scores mean what they say) and stability (whether inputs and outputs shift). Versions are shown the way
champion/challenger tools show them: the live model, the challengers, and the rule for promoting one.

A model changes in two ways, and the Documentation page shows them separately:

- **Model changes:** the data stays fixed and the recipe changes (features, settings, model type). Because the data
  doesn't move, any change in score comes from the change made.
- **Data refreshes:** the recipe stays fixed and the data moves. New days arrive, the live recipe is retrained on
  recent days, and it replaces the live model only if it does at least as well on the newest day.
- Model-risk policies usually treat a retrain with an unchanged design as a minor change with a lighter check. A
  new design needs full validation. The dashboard follows that split.

## Shared elements

- **Alert budget (sidebar):** how many alerts a day investigators can work.
  - The model's score threshold is the cut that gives this many alerts on the validation days. It is applied to
    the test days unchanged.
  - Every performance number follows the slider.
  - Why: alert capacity is the real constraint in a monitoring team. Accuracy only means something at a stated
    workload.
- **Header line:** the test period, transfers, laundering count, live model version and current budget.
  - Why: every number on the page depends on these, so they are stated once.
- **Four pages:** Overview, Insights, Alerts and Documentation.
  - Why: one subject per page. The Overview links into the other three.

## Overview

The page someone opens first. It shows whether the model is better than the rules and whether anything is wrong.
Every card has a Details link to the page that explains it.

- **Alerts / day:** the average alerts a day on the test days, against the rules.
  - Why: it shows the model stays within the workload it was set for.
- **Detection rate:** the share of laundering transfers that were alerted (recall), against the rules.
  - Why: missed laundering is the risk the bank carries.
- **False positive rate:** the share of alerts that were not laundering, against the rules.
  - Why: AML teams track this most closely. Rules systems are known for 90%+ false positives.
- **PR-AUC:** ranking quality over every possible budget, in one number. Random ranking gives the laundering rate,
  about 0.001.
  - Why: it is the single score that versions are judged on.
  - Why not ROC-AUC: at 0.1% laundering, ROC-AUC looks excellent even for weak models. PR-AUC does not.
- **Detection rate by budget (main chart):** the share of laundering caught at each budget, model vs rules.
  - Why: it is the practical form of the precision-recall curve. It answers "how much more do we catch if we
    staff more?" for both systems at once.
  - Details: Insights.
- **Alert outcomes:** caught, missed, false positives and correctly not alerted, with the rules' counts.
  - Why: the confusion matrix in plain words. It is the trade-off behind the four headline numbers.
  - Details: Alerts.
- **Top drivers:** the six features with the largest average SHAP effect.
  - Why: a first look at what the model relies on.
  - Details: Documentation, under Explainability.
- **Versions:** validation PR-AUC for each model change. Blue means adopted. The subtitle names the live model,
  which can be a refresh.
  - Why: shows at a glance that the model is changed deliberately and that changes can be rejected.
  - Details: Documentation, under Versions.
- **Status:** failed validation tests and any monitoring check at warning or breach.
  - Why: exceptions only. A reviewer sees what needs attention without reading every check.
  - Details: Insights.

## Insights

How well the model ranks, whether its scores can be trusted, and the evidence behind the threshold.

- **Test PR-AUC vs validation:** the out-of-time result against the days used for choices.
  - Why: a large fall would mean the model was tuned to the validation days.
- **Calibration gap:** the largest gap between predicted and actual laundering rate, in any score band with 100+
  transfers.
  - Why: if scores are shown to investigators as probabilities, they must be roughly right.
- **Max feature PSI:** the largest shift of any input feature on a test day, against validation.
  - Why: drift is the early warning that the model's inputs no longer look like what it learned from.
- **Peak alerts / day:** the busiest test day against the budget.
  - Why: an average can hide a day the team cannot handle.
- **Detection rate by budget:** the same chart as the Overview, larger, as the anchor for this page.
- **Threshold decision:** precision, recall and F1 on the validation days at each budget. The default budget is
  the one with the best F1.
  - Why: the threshold is a decision, and this is the evidence behind it. It was chosen on validation, never on
    test.
- **Validation tests:** the test register. Each test has a criterion set before the run, and passes or fails.
  - Out-of-time performance: test PR-AUC at least 90% of validation. Checks it generalises.
  - Beats current rules: higher PR-AUC and detection at the same budget. The benchmark.
  - Sampling uncertainty: the bootstrap 95% range of test PR-AUC is narrower than 0.10. Checks the result isn't
    luck.
  - No leakage: trained on shuffled labels, the model must score near random. Checks it isn't reading the answer.
  - Graph features add value: PR-AUC falls by 0.01+ without them. Justifies the extra features.
  - Not reliant on one feature: without payment type it keeps half its PR-AUC. Guards against one shortcut.
  - Calibration: predicted vs observed within 10 points in every band with 100+ transfers.
  - Daily stability: every test day detects at least 75% of the period rate.
  - Typology coverage: every laundering pattern is detected at 30%+.
  - Within capacity: test alerts a day within 20% of the budget.
  - The cut-offs are illustrative. In a bank they would be agreed with model risk.
- **Monitoring checks:** what would run every day in production, each with a warning and a breach limit.
  - PR-AUC and detection rate: a fall from validation.
  - Peak alert volume: the busiest day over the budget.
  - Score PSI: a shift in the score distribution.
  - Feature PSI: a shift in any input.
  - Calibration gap.
  - Data quality: warnings from the checks run before modelling.
  - Unproductive rules: rules that caught nothing. A finding about the rules, not the model.

## Alerts

What an investigator sees: which alerts to work, and why each one fired.

- **Caught, missed, false positives, alert precision:** the outcomes at the current budget, against the rules.
  - Why: the same trade-off as the Overview, seen from the investigator's side.
- **Alert queue:** a sample of test alerts with time, amount, score, number of red flags, top reason and true
  outcome. Selecting a row opens it.
  - Why: the working list. It also lets a reviewer spot-check alerts.
- **Grounds for suspicion:** the red flags that fired for this alert, written as sentences, for example "Sender
  received money 2.7 h before paying out". Below them, the laundering patterns the alert matches.
  - Each red flag maps a known typology to fields in the ledger. For example, rapid pass-through maps to the time
    between money arriving and leaving the same account.
  - Why: a suspicious matter report has to state why the activity is suspicious. Model scores and SHAP values are
    not reasons a regulator accepts. Red flags in plain words are.
- **Score breakdown:** a SHAP waterfall. It starts from the base score and adds each feature's push, up or down,
  to reach this alert's score, in log-odds.
  - Why: it ties the score to the model exactly. The pushes add up to the score, and the pipeline checks this on
    every run.

## Documentation

Control first (model changes, then data refreshes), then explanation, then the model itself.

- **Live version, model changes, data refreshes, tests passed:** what is live now, how many changes of each kind
  were tried and adopted, and the recipe's test result.
  - Why: the first question in a model review.

Model changes:

- **Rule 1, validation PR-AUC by version:** a version is adopted only if validation PR-AUC doesn't fall below the
  live version by more than that version's allowance. Some versions need a gain instead. Test PR-AUC is shown as
  evidence only.
  - Why: the decision rule is fixed in advance and uses validation only. Choosing on test would make the test
    result meaningless.
- **Rule 2, feature drift by version:** the largest feature PSI per version. A version must not make drift worse.
  - Why: a more accurate model that drifts more would break sooner in production.
- **Version log:** every version with its change, model, validation and test PR-AUC, drift, tests passed and
  decision.
  - Why: the audit trail in one place.
- **Version detail:** for the selected version:
  - The change, the reason, and the decision written out.
  - What changed against the last adopted version: model, parameters, features added or removed.
  - Its 10 tests.
  - The parameter search, where there was one.
  - The full validation report, to read or download.
  - Why: any decision can be traced back to its evidence.

Data refreshes (the last three days played forward, one day at a time):

- How it runs:
  - Each test day is scored by the model live that morning.
  - Once its labels are in, the live recipe is retrained on the 4 days before it. The features, settings and tree
    count stay the same.
  - The retrained model is judged against the live model on that day, which neither was trained on, and the
    winner scores the next day.
  - Labels are assumed to arrive before the next refresh. In a bank, investigation outcomes take weeks.
- **PR-AUC by test day:** the model live each day against v1.0 never refreshed. The hover shows laundering caught
  in the day's top 300.
  - Why: the outcome of the refresh policy. Without the never-refreshed line there is nothing to compare against.
- **Feature drift by test day:** the largest feature PSI, each day against the model's own training days, for both.
  - Why: drift is the usual trigger for a refresh. A model trained on recent days should look more like today's
    data. This shows whether it does.
- **Refresh log and report:** each refresh's training days, the day it was judged on, its trigger (a drift breach
  or the schedule), its results against the live model, and the decision. A report is attached for download.
  - Why: the same audit trail as model changes, for the change that happens most often in production.
- **Feature importance:** the average SHAP effect of each feature over 20,000 test transfers, coloured by group
  (transaction, velocity, graph).
  - Why: global explanation. It shows which kinds of evidence the model uses.
- **SHAP summary (beeswarm):** one dot per transfer for each top feature. Position is the push on the score and
  shade is the feature's value.
  - Why: it shows direction. For example, high values push the score up, and few other charts show that.
- **How it works:** the eight steps from ledger to documentation.
  - Why: conceptual soundness in one strip.
- **Model card:** purpose, data, split, label, features, settings, test results, known shortcuts, limitations,
  environment, and the fingerprints of the data, model and code.
  - Why: the standard one-page record, and what makes every number reproducible.

## Left out, and why

- **ROC curve:** misleading at a 0.1% laundering rate. PR-AUC and detection by budget cover the same ground.
- **Separate precision-recall curve:** detection by budget is the same information, in units a team can staff to.
- **Calibration chart:** one number (the gap) and a test answer the question. The model is used to rank, not to
  quote probabilities.
- **Daily charts of alert volume, score drift and feature drift:** each is reduced to a monitoring check with
  limits. The daily data stays in the pipeline outputs.
- **Typology coverage chart:** covered by a validation test, and the red flags show patterns per alert.
- **Rules engine detail:** the rules are the benchmark, not the subject. The unproductive-rules check flags the one
  finding worth acting on.
- **Breakdown by payment type:** the shortcut (almost all laundering is ACH, a simulator quirk) is recorded in the
  model card and tested by "Not reliant on one feature".
- **Operational metrics** (time to close an alert, case backlog, suspicious-report conversion, customer risk
  tiers): they need case and customer data this dataset doesn't have.
- **Name screening (fuzzy matching against sanctions lists):** a separate control. The data has account numbers but
  no names.
- **LIME and partial dependence plots:** SHAP is exact for tree models and adds up to the score. LIME is an
  approximation, and partial dependence is global only.
- **Model gain importance:** biased towards features with many split points. SHAP importance is consistent.
- **A full test register and SHAP for every refresh:** the design is unchanged, so a refresh gets the lighter check
  (performance on the newest day and drift). The full checks stay with model changes.
- **A growing training window for refreshes:** a sliding 4-day window keeps the training size fixed, so a refresh
  tests whether more recent data helps, not whether more data does.
