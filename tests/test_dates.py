from datetime import date

import pytest

from asof.dates import find_dates, guess_date, resolve

VS = [{"id": 1, "label": "A", "effective_from": "2024-09-01"}, {"id": 2, "label": "B", "effective_from": "2025-02-01"}, {"id": 3, "label": "C", "effective_from": "2025-07-01"}]
TODAY = date(2025, 12, 1)


def ask(q, vs=VS, today=TODAY):
    return resolve(vs, next(iter(find_dates(q, today, 2024)), None), today)


@pytest.mark.parametrize("q,want", [
    ("I booked on 3 March 2025", "B"), ("on March 3rd, 2025", "B"), ("on 2025-01-31", "A"), ("on 2025-02-01", "B"), ("on 30 June 2025", "B"),
    ("on 1st of July 2025", "C"), ("in October 2024", "A"), ("what is the rule today", "C"), ("what is the refund rule", "C"), ("on 25/12/2024", "A")])
def test_right_version(q, want):
    r = ask(q)
    assert (r.status, r.version["label"]) == ("ok", want)


def test_before_first_version_is_refused():
    assert ask("on 31 August 2024").status == "before_first"


@pytest.mark.parametrize("q", ["I booked on 4 February", "in 2025", "in June and July 2025 or on 01/03/2025".split(" or ")[1].replace("01/03", "01/07")])
def test_unclear_dates_ask(q):
    assert ask(q).status == "ask"


def test_no_question_when_every_reading_gives_the_same_version():
    assert ask("on 03/04/2025").version["label"] == "B"      # 3 April or 4 March: both B
    assert ask("on 5 October", today=date(2025, 1, 20)).version["label"] == "A"


def test_missing_year_asks_when_it_matters():
    r = ask("I booked on March 3", today=date(2026, 12, 1))
    assert r.status == "ask" and "2025" in r.message and "2026" in r.message


def test_version_without_a_date_is_refused():
    r = ask("on 3 March 2025", VS + [{"id": 4, "label": "D", "effective_from": None}])
    assert r.status == "undated" and "D" in r.message


def test_impossible_date_and_future_version():
    assert ask("on 30 February 2025").status == "invalid"
    r = ask("what is the rule", today=date(2025, 3, 1))
    assert r.version["label"] == "B"


def test_may_is_a_verb_too():
    assert find_dates("you may 3 times") == []


def test_start_date_is_read_from_the_document():
    assert guess_date("# Terms\nEffective from: 1 February 2025")[:2] == ("2025-02-01", "document")
    assert guess_date("# Terms", "policy_2024-05-06.md")[:2] == ("2024-05-06", "filename")
    assert guess_date("Effective 03/04/2025")[0] is None      # two possible dates, so the user must say
