"""Headless smoke test: runs the app script, changes the budget and the alert, and checks nothing throws."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_and_reacts():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    labels = [m.label for m in at.metric]
    assert labels == ["Alerts / day", "Detection rate", "False positive rate", "PR-AUC"], labels
    first = {m.label: m.value for m in at.metric}
    print("default:", first)

    at.select_slider(key="budget").set_value(100).run()
    assert not at.exception, at.exception
    second = {m.label: m.value for m in at.metric}
    print("budget 100:", second)
    assert second["Alerts / day"] != first["Alerts / day"]

    for b in (5, 3000):
        at.select_slider(key="budget").set_value(b).run()
        assert not at.exception, (b, at.exception)

    options = at.selectbox(key="alert").options
    at.selectbox(key="alert").set_value("A-002").run()
    assert not at.exception, at.exception
    tabs = [t.label for t in at.tabs]
    assert tabs[:3] == ["Overview", "Model", "Alerts"] and tabs[3].startswith("Control") and tabs[4] == "Versions", tabs
    keys = {w.key for w in at.selectbox}
    if "report_run" in keys:
        runs = at.selectbox(key="report_run").options
        at.selectbox(key="report_run").set_value(runs[-1]).run()
        assert not at.exception, at.exception
        print("versions:", runs)
    pending = [i.value for i in at.info]
    print("alerts:", len(options), "tabs:", tabs, "pending panels:", len(pending))


if __name__ == "__main__":
    test_app_runs_and_reacts()
    print("PASS")
