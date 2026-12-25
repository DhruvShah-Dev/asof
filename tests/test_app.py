import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def app(tmp_path, monkeypatch):
    import asof
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setattr(asof, "DATA", tmp_path)
    from asof import classify
    monkeypatch.setattr(classify, "labeller", lambda: classify.rules)  # the trained model has its own test
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)


def test_example_opens_and_lists_changes(app):
    app.run()
    assert not app.exception
    labels = " ".join(e.label for e in app.expander)
    assert "3.2" in labels and "Affected clause" not in labels  # possible hidden effects are only hints, so they start hidden
    next(t for t in app.toggle if "same words" in t.label).set_value(True).run()
    assert "Affected clause" in " ".join(e.label for e in app.expander)


def test_empty_library_explains_what_to_do(app):
    app.run()
    app.segmented_control[0].set_value("My documents").run()
    assert not app.exception and any("Add two or more versions" in i.value for i in app.info)
