"""Headless smoke test: runs the app, changes the budget, opens every documentation section, checks nothing throws."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
SECTIONS = ["How it works", "Explainability", "Alerts", "Versions"]


def ok(at):
    assert not at.exception, at.exception


def test_app_runs_and_reacts():
    at = AppTest.from_file(APP, default_timeout=120).run()
    ok(at)
    labels = [m.label for m in at.metric]
    assert labels == ["Alerts / day", "Detection rate", "False positive rate", "PR-AUC"], labels
    first = {m.label: m.value for m in at.metric}
    print("default:", first)

    at.select_slider(key="budget").set_value(100).run()
    ok(at)
    second = {m.label: m.value for m in at.metric}
    print("budget 100:", second)
    assert second["Alerts / day"] != first["Alerts / day"]
    for b in (5, 3000):
        at.select_slider(key="budget").set_value(b).run()
        ok(at)

    # each insight card's Details button opens its documentation section
    for sec in SECTIONS:
        at.session_state["view"] = "Overview"
        at.run()
        ok(at)
        at.button(key=f"go_{sec}").click().run()
        ok(at)
        assert at.session_state["view"] == "Documentation" and at.session_state["doc"] == sec, sec
        keys = {w.key for w in at.selectbox}
        if sec == "Alerts":
            at.selectbox(key="alert").set_value("A-002").run()
            ok(at)
        if sec == "Versions" and "report_run" in keys:
            runs = at.selectbox(key="report_run").options
            at.selectbox(key="report_run").set_value(runs[-1]).run()
            ok(at)
            print("versions:", runs)
        print("opened:", sec, "pending panels:", len(at.info))


if __name__ == "__main__":
    test_app_runs_and_reacts()
    print("PASS")
