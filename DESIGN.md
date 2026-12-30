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
  - The model's score threshold is the cut that gives this many alerts on the validation days. It is applied to
    the test days unchanged.
  - Every performance number follows the slider.
  - A short note under the slider says what the budget is, that the cut-off is set on the validation days and
    applied unchanged to the test days, the alerts a day the model and the rules actually raise there at the selected
    budget, and why the default is 300 (the best balance of precision and recall on validation).
  - Why: alert capacity is the real constraint in a monitoring team. Accuracy only means something at a stated
    workload. It sits at the top so it is always in view.
- **About (sidebar):** what the dashboard is, in one line, and why gradient boosting was chosen (simplicity of use).
- **Specification (sidebar):** the data, each part of the split (dates, transfers, laundering), the model (type,
  features, trees), the versions (launch and live), the baseline and the explainability method.
  - Why: the facts every number on the dashboard rests on, in one place, visible from every tab.
- **Scope line:** under the tab bar on Overview, Insights and Alerts: the live record's period, the models live on
  each day, the current model and the budget.
  - Why: every number on those tabs depends on these.
- **Six tabs:** Introduction, Overview, Data, Insights, Alerts and Documentation.
  - Why: one subject per tab, in the order a reviewer follows: what comes in, what is learned from it, what
    investigators work, how it is governed. The Introduction tells the story in brief.

## Introduction

The landing tab: a short README for the dashboard. It says what was built and why, and points to where each part
of the case is. No headline numbers: it introduces the other tabs rather than repeating them.

- **Purpose:** what the model does and what it is compared with.
- **Data:** the four parts of the split, each with its dates, transfers, laundering count and use.
  - Why: every result depends on which days were used for what. Test days are never used for a choice.
- **Approach:** the model and why it was chosen, the baseline, the alert threshold, explainability and versioning.
- **Key results:** detection and precision against the rules at the default budget, validation tests passed and
  open findings, and the outcome of the version timeline.
- **Version history:** each day's scheduled retrain and model change with its outcome, generated from the version
  log, ending with the live version.
  - Promoted or not promoted, never adopted or rejected. Retrains always go live (data is assumed clean); a model
    change replaces the live model only if it meets its criteria, otherwise the live model is retained.
- **Tab cards:** one card per tab with what it holds and an Open button.
  - Why: a reader new to the dashboard knows where to look before opening anything.

## Overview

The page someone opens first. It shows whether the model is better than the rules and whether anything is wrong.
Every card has a Details link to the page that explains it.

- **Alerts per day:** the average alerts a day on the test days, against the baseline rules.
  - Why: it shows the model stays within the workload it was set for.
- **Detection rate:** the share of laundering transfers that were alerted (recall), against the rules.
  - Why: missed laundering is the risk the bank carries.
- **False positive rate:** the share of alerts that were not laundering, against the rules.
  - Why: AML teams track this most closely. Rules systems are known for 90%+ false positives.
- **PR-AUC:** ranking quality over every possible budget, in one number. Random ranking gives the laundering rate,
  about 0.001.
  - Why: it is the single score that versions are judged on.
  - Why not ROC-AUC: at 0.1% laundering, ROC-AUC looks excellent even for weak models. PR-AUC does not.
- **Detection rate by budget (main chart):** the share of laundering detected at each budget, model and baseline rules.
  - Why: it is the practical form of the precision-recall curve. It answers "how much more do we catch if we
    staff more?" for both systems at once.
  - Details: Insights.
- **Alert outcomes:** detected, missed, false positives and cleared, over the three test days combined.
  - Four identical cards in a 2×2 grid (laundering or legitimate, alerted or not), styled like the status cards:
    the count, its share of the row, and the baseline rules' count. Blue edge = correct outcome, grey = error.
    Counts over 100,000 are abbreviated (1.34M) so every card lines up.
  - Why: the confusion matrix in plain words. It is the trade-off behind the four headline numbers.
  - Details: Alerts.
- **Key risk drivers:** the current model's six most important features over 20,000 transfers. Importance is the average size
  of each feature's SHAP contribution: SHAP explains each transfer, and averaging over many gives importance.
  - Why: a first look at what the model relies on.
  - Details: Documentation, under Explainability.
- **Version history:** every version in order, each scored on the day it was assessed. Blue means promoted. The
  subtitle names the live model.
  - Why: shows at a glance that the model is changed deliberately, one step at a time, and that a candidate is
    only promoted when it meets the criteria.
  - Details: Documentation, under Versions.
- **Status:** failed validation tests and any monitoring check at warning or breach, as a list. Each finding gives
  its name and outcome, one line on what it means, and its result. A failed test is not repeated as a monitoring
  warning (calibration appears once).
  - Why: exceptions only, each explained where it is shown. A reviewer sees what needs attention, and why it
    matters, without opening another tab.
  - Details: Documentation, under Validation and monitoring.
- **Row heights:** the charts in each Overview row are sized to match the card beside them, and every Details
  button sits at the bottom of its card, so cards and buttons line up across a row.
  - Details: Insights.

## Data

What comes in and how it becomes model inputs. Drift first, because it is what changes from day to day; the static
description of the dataset last.

- **Transfers, Laundering rate, Features, Data checks:** the size of the data, its laundering rate, the number of
  engineered features, and the data-quality result.
- **Distributions and drift:**
  - Feature drift by day: PSI of every numeric feature against the training days of the model live that day, banded
    stable, watch and breach, plus a column for the current model on the last day (it has no live day yet; the last
    day is not in its training days). The monitoring check uses the live columns only. Read across a row to see whether a feature's drift persists or retraining fixes it; read
    down a column to see how many features drift on a day.
  - Largest drift, retrained against unchanged: the evidence for daily retraining.
  - Drift by construction: the largest PSI among history-dependent features (running counts and anything built on
    first payments between accounts) against pure 1-hour and 24-hour counts. The first grow as history accumulates;
    the second do not, so most of the drift is structural rather than a change in behaviour.
  - Feature distribution: for a chosen feature and day, the share of transfers in each reference decile (10% each on
    the reference) against the reference; PSI is the sum of the bin contributions.
  - Score distribution: each day's scores against the days the live model's cut-off was set on, with the cut-off.
  - Why: a PSI number says that something moved; the distributions show what moved and how.
- **Feature engineering:** the univariate analysis used in model development documentation, on the training days.
  - Information value by feature: each feature's standalone predictive power, with the standard bands (under 0.02
    not predictive, 0.02 to 0.1 weak, 0.1 to 0.3 medium, above 0.3 strong) and its rank in the current model.
  - Weight of evidence by bin: for a chosen feature, ln(share of laundering ÷ share of legitimate) in each bin
    (deciles, or values or categories when few); above 0 is riskier than average.
  - Interpretation: which features are strong on their own, and which rank high in the model but are weak alone, so
    their value comes from combinations.
  - Feature correlation: Spearman correlation between numeric features, and the redundant pairs (0.8 or more) as
    candidates to combine or drop at the next model change.
  - Feature catalogue: every feature with its group, transformation, definition, window, source fields, information
    value and rank. It doubles as the lineage record: source fields to transformation to feature.
  - Why: this is how engineered features are assessed and documented for model validation; a reviewer sees what each
    input means, how strong it is, and where it overlaps with others.
- **Dataset:** four compact cards: transfers and laundering rate by day, and on the test days the payment format mix
  and laundering by pattern.
- **Data quality:** every check run on the ledger before modelling, with its result.

## Insights

What the analysis shows and what it recommends, then the control findings and their responses. Every figure is
computed from the data; every decision follows a rule written once, like the limits.

- **Recommended capacity, Recommendations, Control findings, Top risk driver:** the budget the capacity rule recommends, the
  number of insights, control findings with the number of high severity, and the current model's top feature.
- **Insights and recommendations:** one row per area: insight, recommendation, basis (the established method it
  follows) and evidence.
  - Capacity, by above/below-the-line tuning, the standard method for AML monitoring thresholds: the productivity of
    each extra block of alerts against a floor (at most 5 reviews per case found).
  - Prioritisation, by risk-based alert prioritisation: bands of 100 in score order; bands at least 90% laundering
    are worked first.
  - Investigation, by typology red-flag indicators: flags at least 3x the base rate and in at least 5% of laundering,
    with the current model's top drivers.
  - Model development, by champion–challenger: signals 10x the base rate that the model alerts less than half the
    time become challenger candidates.
  - Retraining, by ongoing monitoring (SR 11-7): live model against v1.0 left unchanged.
  - Why: every figure is computed, every recommendation follows a rule set in advance, and each names its method.
- **Value of extra capacity:** for each budget step, the share of the extra alerts that is laundering, with the
  5-reviews-per-case limit. Evidence for the capacity and prioritisation decisions.
- **Red flags by lift:** how much more often laundering occurs when each red flag fires (log scale), with the guidance
  flags in blue. Evidence for the investigation and model development decisions.
- **Control findings and responses:** generated, not written. Every row is a failed validation test or a monitoring check
  outside its limits: severity, check, source, result, urgency, response and status. The limits and the decision
  policy are written once, like rules; the policy is the traffic-light escalation used in model monitoring and
  validation:
  - Rating to severity and urgency: a failed test or a breach is High and Immediate (act now and escalate to the model
    owner and validation, with a remediation plan before any further material change); a warning is Medium and Next
    review (act by the next periodic review and monitor at every run).
  - Check to response: one template per check type, filled with the finding's own figures, for example "Maintain daily
    retraining; review the definition and source of Receiver inflows to date, the most shifted input (PSI 2.97 on
    Thu 8 Sep)" or "Retire or retune Fan-out, Large cross-currency in the baseline rule set".
  - Status from evidence: a finding stays open until the data shows the response working (for drift, the retrained
    live model drifting less than v1.0 left unchanged), then it reads "Action in place".
  - Why: decisions follow a stated policy, so the same evidence always leads to the same response, each response
    names what actually happened, and a reviewer can check the policy instead of each decision.
- **Feature importance by version:** a heatmap of the live versions in order (v1.0, then each promoted retrain), with
  every feature as a row, in the current model's order. Shade = mean absolute SHAP on the day the version was
  assessed, label = rank, and ↑ or ↓ when a feature moved 10 or more places since the previous version.
  - Why: tracks which features the model relies on as it is retrained, shows which are stable, and surfaces large
    moves anywhere in the list, not only at the top. Below the top ten the values are small, so ranks there shuffle
    easily; the 10-place mark and the shading keep that from reading as a large change.
  - The Drift and Detection-by-pattern charts sit stacked beside it, and the threshold decision below.
- **Feature drift:** the largest feature PSI on each test day, for the live model (retrained daily) and for v1.0 left
  unchanged, with the 0.25 breach line.
  - Why: the evidence behind the retraining decision.
- **Detection by laundering pattern:** detection rate per pattern at the default budget, model and baseline rules,
  with the 30% criterion.
  - Why: the evidence behind the coverage finding.

## Alerts

What an investigator sees: which alerts to work, and why each one fired.

- **Detected, missed, false positives, alert precision:** the outcomes at the current budget, against the baseline rules.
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

Control first (the version story, then validation and monitoring), then explanation, then the model itself and the
rules it is compared with.

- **Live version, candidates since launch, PR-AUC on the final test day, launch tests passed:** what is live now, how many
  candidates were assessed and how many promoted, whether the live model beats v1.0 left alone, and v1.0's launch result.
  - Why: the first questions in a model review.
- **Version timeline:** one card per version, in order. Each card shows the day, whether it was new data or a model
  change, what changed, PR-AUC against the model it had to beat, and the outcome.
  - Why: the whole history at a glance, read left to right.
- **Criterion 1, PR-AUC on the day:** each candidate (blue if promoted, grey if not) against a dash for the live
  model. Circles are retrains, diamonds are model changes. Shading groups each day.
  - The rule applies to model changes only. Retrains always go live; for them the dash is the model they replace,
    shown for reference.
    - Each model change has its own allowance. The 72-hour windows and logistic regression may fall by up to 0.01,
      because they buy stability or simplicity. The parameter search must gain 0.005.
  - Why: the rule is fixed in advance, and each candidate is judged on a day it never saw.
- **Criterion 2, feature drift:** the largest feature PSI, the day against the model's own training days. A model change
  must not drift more than the live model (or must stay under the 0.25 breach line). For retrains it is recorded.
  - Why: a more accurate model that drifts more would break sooner.
- **Benefit of model updates:** each test day, the model live that morning against v1.0 left unchanged. The hover shows
  laundering caught in the day's top 300.
  - Why: the outcome of the whole process. Without the unchanged model there is nothing to compare against.
- **Version log:** every version with its day, kind, change, training days, the model it was judged against, both
  rules' numbers and the decision.
  - Why: the audit trail in one place.
- **Version detail:** for the selected version:
  - The change, the reason, the training days, and the decision written out.
  - What changed against the model it was compared with: data, model, parameters, trees, features, performance and
    drift on the day, and the largest moves in feature importance.
  - Feature importance of the two models side by side (mean absolute contribution on the day).
  - For the launch, its 10 tests.
  - For the parameter search, each setting's score.
  - The report, to read or download: the launch validation report, or the timeline report.
  - Why: any decision can be traced back to its evidence.
- **Validation and monitoring:** moved here from Insights, because they are control evidence.
  - **Threshold decision:** precision, recall and F1 on the validation days at each budget (v1.0 at launch). F1 is
    highest at 300, the default. Launch evidence, so it sits with the launch validation.
  - **Validation tests:** the test register, as a full-width table: test, category (the SR 11-7 validation element:
    conceptual soundness, benchmarking, outcomes analysis, implementation and use), purpose, method (exactly how it is
    computed), criterion (set before the run), result and outcome. Run once on v1.0 before launch.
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
  - **Monitoring checks:** what would run in production, run on the live record, as a full-width table: check,
    category (discrimination, capacity, stability, calibration, data, coverage, baseline), definition (what and how),
    frequency, breakdown (the figure for each day, band, segment or version, so the trend shows and not only the worst
    value), value, warning and breach limits, and status.
    - PR-AUC and detection rate: a fall from validation.
    - Peak alert volume: the busiest day over the budget.
    - Score PSI: a shift in the score distribution.
    - Feature PSI: a shift in any input.
    - Calibration gap.
    - Data quality: warnings from the checks run before modelling.
    - Unproductive rules: rules that caught nothing. A finding about the rules, not the model.
    - Payment-format coverage: the lowest detection rate among payment formats with 20+ laundering transfers.
    - Top-driver stability: features changed in the current model's top five since the previous version.
- **Feature importance:** the current model's average SHAP effect of each feature over 20,000 transfers, coloured by group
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
- **Baseline rules:** a minimal rule set to illustrate how a current monitoring system might operate. It is the
  baseline behind every "vs baseline" number. One table, "Rule definitions and performance", with a row per rule:
  - Description (the behaviour it targets), condition, features (each with its rank in the model) and the ledger
    fields they are built from.
  - Thresholds: the candidates tested on the training days. The chosen one is the most precise that flags at least
    1 in 10,000 transfers.
  - Precision on training; on test, volume (alerts a day), detected, precision and a status (keep, tune, or a
    candidate to retire).
  - Why: the model is judged against these rules, so they are documented as carefully as the model. The features
    column shows the model is given every fact the rules use, and more.

## Left out, and why

- **ROC curve:** misleading at a 0.1% laundering rate. PR-AUC and detection by budget cover the same ground.
- **Separate precision-recall curve:** detection by budget is the same information, in units a team can staff to.
- **Calibration chart:** one number (the gap) and a test answer the question. The model is used to rank, not to
  quote probabilities.
- **Daily charts of alert volume, score drift and feature drift:** each is reduced to a monitoring check with
  limits. The daily data stays in the pipeline outputs.
- **Typology coverage chart:** covered by a validation test, and the red flags show patterns per alert.
- **Rule tuning charts:** the settings tried are listed in the rules table. A chart per rule would document the
  benchmark in more detail than the model.
- **Breakdown by payment type:** the shortcut (almost all laundering is ACH, a simulator quirk) is recorded in the
  model card and tested by "Not reliant on one feature".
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

## Wording

Labels, captions and tooltips use report language: single-word or standard headings ("Detected", "Criterion 1",
"Comparison model", "Benefit of model updates"), "baseline" for the rules, "per day" rather than "/day", and status
words (Within limits, Warning, Breach) rather than codes. Plain explanations belong in this file, not on the page.
