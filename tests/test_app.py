"""Headless smoke test: runs the app, opens every tab, changes the budget and the filters, checks nothing throws."""
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
DATA = Path(__file__).resolve().parents[1] / "data"
TABS = ("Model Details", "Data", "Model Tuning", "Alerts", "Documentation")
CARDS = {"performance": "Model Tuning", "alerts": "Alerts", "explain": "Documentation", "versions": "Documentation",
         "status": "Documentation"}


def ok(at):
    assert not at.exception, at.exception


def test_app_runs_and_reacts():
    at = AppTest.from_file(APP, default_timeout=180).run()
    ok(at)
    assert at.session_state["view"] == "Introduction"
    for target in TABS:   # each tab card on the Introduction opens its tab
        at.session_state["view"] = "Introduction"
        at.run()
        at.button(key=f"go_intro_{target.lower().replace(' ', '_')}").click().run()
        ok(at)
        assert at.session_state["view"] == target, target
        print("opened:", target)
    at.session_state["view"] = "Model Details"
    at.run()
    ok(at)
    labels = [m.label for m in at.metric]
    assert labels == ["Detection rate", "Alert precision", "PR-AUC", "Against industry baseline"], labels
    first = {m.label: m.value for m in at.metric}
    print("default:", first)
    at.number_input(key="industry_det").set_value(40).run()
    ok(at)
    at.select_slider(key="budget").set_value(100).run()
    ok(at)
    second = {m.label: m.value for m in at.metric}
    print("budget 100, industry 40%:", second)
    assert second["Detection rate"] != first["Detection rate"]
    for b in (5, 3000):
        at.select_slider(key="budget").set_value(b).run()
        ok(at)
    at.select_slider(key="budget").set_value(300).run()

    # each Model Details card's Details button opens its tab
    for title, target in CARDS.items():
        at.session_state["view"] = "Model Details"
        at.run()
        ok(at)
        at.button(key=f"go_{title}").click().run()
        ok(at)
        assert at.session_state["view"] == target, (title, at.session_state["view"])
        if target == "Documentation":
            assert "Candidates since launch" in [m.label for m in at.metric]
            keys = {w.key for w in at.selectbox}
            if "step" in keys:
                vers = json.loads((DATA / "versions.json").read_text())["rows"]
                for v in [r["version"] for r in vers]:        # every version's detail renders (raw names, see below)
                    at.selectbox(key="step").set_value(v).run()
                    ok(at)
        print("details:", title, "->", target, "pending panels:", len(at.info))

    # Alerts: filters narrow the queue without errors
    at.session_state["view"] = "Alerts"
    at.run()
    ok(at)
    fmts = at.multiselect(key="al_fmt").options
    if fmts:
        at.multiselect(key="al_fmt").set_value([fmts[0]]).run()
        ok(at)
    print("alerts filtered:", [c.value for c in at.caption][:1])

    # Data and Model Tuning selectors
    at.session_state["view"] = "Data"
    at.run()
    ok(at)
    if "dt_bfeat" in {w.key for w in at.selectbox}:
        # set by raw name: AppTest formats the value with the app's format_func, so a display label fails
        rows = json.loads((DATA / "feature_batch_psi.json").read_text())["rows"]
        numeric = sorted({r["feature"] for r in rows} - {"fmt", "cur_paid", "cur_recv"})[0]
        for f in (numeric, "fmt"):          # one numeric and one categorical feature
            at.selectbox(key="dt_bfeat").set_value(f).run()
            ok(at)
    at.session_state["view"] = "Model Tuning"
    at.run()
    ok(at)


if __name__ == "__main__":
    test_app_runs_and_reacts()
    print("PASS")
