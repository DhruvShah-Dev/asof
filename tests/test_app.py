import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def new_app(tmp_path, monkeypatch):
    import asof
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setattr(asof, "DATA", tmp_path)
    from asof import classify
    monkeypatch.setattr(classify, "labeller", lambda: classify.rules)  # the trained model has its own test
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)


@pytest.fixture
def app(new_app, tmp_path):
    (tmp_path / "agreed.json").write_text('{"terms": "2026-12-26"}')
    return new_app


def test_nothing_opens_until_the_terms_are_accepted(new_app, tmp_path):
    app = new_app.run()
    assert not app.exception and not app.segmented_control
    assert app.button[0].disabled and not (tmp_path / "agreed.json").exists()
    app.checkbox[0].check().run()
    app.button[0].click().run()
    assert not app.exception and app.segmented_control and (tmp_path / "agreed.json").exists()


def test_new_terms_must_be_accepted_again(new_app, tmp_path):
    (tmp_path / "agreed.json").write_text('{"terms": "2020-01-01"}')
    assert not new_app.run().segmented_control


def test_the_terms_date_matches_the_text(new_app):
    from datetime import date
    from asof.dates import nice
    day = (ROOT / "app.py").read_text(encoding="utf-8").split('TERMS = "')[1][:10]
    assert f"Last updated: {nice(date.fromisoformat(day))}" in (ROOT / "legal" / "terms.md").read_text(encoding="utf-8")


def test_document_text_cannot_add_html_or_formatting():
    from asof import ui
    assert "<script" not in ui.answer("answered", "<script>x</script>") + ui.side("Before", "<script>", ui.diff("<script>", "b")[0])
    assert ui.plain("$5 [a](b)") == r"\$5 \[a\](b)"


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


def test_picking_an_example_fills_in_the_question(app):
    app.run()
    pills = next(b for b in app.button_group if "example" in b.label)
    pills.set_value("Something not covered").run()
    assert not app.exception and app.text_input(key="q").value == "Can I bring my dog?"


def test_the_page_loads_nothing_from_outside():
    """A Material tab icon, for example, would be fetched from Google."""
    text = "".join((ROOT / p).read_text(encoding="utf-8") for p in ("app.py", "label_app.py", "src/asof/ui.py", ".streamlit/config.toml"))
    assert "http" not in text.replace("http://www.w3.org", "") and 'page_icon=":' not in text
