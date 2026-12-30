"""Headless smoke test: runs the app, opens every tab, changes the budget, checks nothing throws."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
CARDS = {"performance": "Insights", "alerts": "Alerts", "explain": "Documentation", "versions": "Documentation", "status": "Documentation"}


def ok(at):
    assert not at.exception, at.exception


def test_app_runs_and_reacts():
    at = AppTest.from_file(APP, default_timeout=120).run()
    ok(at)
    assert at.session_state["view"] == "Introduction"
    for target in ("Overview", "Data", "Insights", "Alerts", "Documentation"):   # each tab card opens its tab
        at.session_state["view"] = "Introduction"
        at.run()
        at.button(key=f"go_intro_{target.lower()}").click().run()
        ok(at)
        assert at.session_state["view"] == target, target
    at.session_state["view"] = "Overview"
    at.run()
    ok(at)
    labels = [m.label for m in at.metric]
    assert labels == ["Alerts per day", "Detection rate", "False positive rate", "PR-AUC"], labels
    first = {m.label: m.value for m in at.metric}
    print("default:", first)

    at.select_slider(key="budget").set_value(100).run()
    ok(at)
    second = {m.label: m.value for m in at.metric}
    print("budget 100:", second)
    assert second["Alerts per day"] != first["Alerts per day"]
    for b in (5, 3000):
        at.select_slider(key="budget").set_value(b).run()
        ok(at)

    # each overview chart's Details button opens its page
    for title, target in CARDS.items():
        at.session_state["view"] = "Overview"
        at.run()
        ok(at)
        at.button(key=f"go_{title}").click().run()
        ok(at)
        assert at.session_state["view"] == target, (title, at.session_state["view"])
        keys = {w.key for w in at.selectbox}
        if target == "Alerts":
            at.selectbox(key="alert").set_value("A-002").run()
            ok(at)
        if target == "Documentation":
            assert "Candidates since launch" in [m.label for m in at.metric]
        if target == "Documentation" and "step" in keys:
            for v in at.selectbox(key="step").options:   # every version's detail renders
                at.selectbox(key="step").set_value(v).run()
                ok(at)
            print("versions:", at.selectbox(key="step").options)
        print("opened:", target, "pending panels:", len(at.info))

if __name__ == "__main__":
    test_app_runs_and_reacts()
    print("PASS")
