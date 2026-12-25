"""The whole workflow with a stand-in model, so these run anywhere."""
import re
from datetime import date

import pytest

from asof import llm
from asof.graph import Applied, Changed, Found, Understanding, make, run

TODAY = date(2026, 12, 25)


def fake(intent, **over):
    """Points at the line about the refund rule, and at the first change."""
    def ask(system, user, schema, model=None):
        if schema is Understanding:
            n = len(re.findall(r"^\d+\. ", user.split("Dates in the question:")[1], re.M))
            return Understanding(intent=intent, version_dates=list(range(1, n + 1)), topic="refund for a cancelled Standard fare")
        if schema is Applied:
            hit = re.search(over.get("find", r"\[(\d+)\] If you cancel a Standard fare less than"), user)
            return Applied(check="", lines=[int(hit[1])] if hit else [], answer=over.get("answer", "You get 50% back."), found="all" if hit else "none", missing="")
        if schema is Changed:
            return Changed(changes=[1], before="the old rule", after="the new rule", supported=True)
        return Found(change=1, answer="The price went up.")
    return ask


def go(store, q, intent, **over):
    return run(make(store, embed=lambda t: None, ask=fake(intent, **over)), q, TODAY)


def test_applied_and_changed_uses_the_right_version_and_lists_later_changes(example):
    r = go(example, "I booked on 3 March 2025. Which refund rule applied, and what changed since?", "applied_and_changed")
    assert r["status"] == "answered" and "1 February 2025" in r["answer"]
    q = r["quotes"][0]
    assert (q["number"], q["effective_from"]) == ("3.2", "2025-02-01") and "21 days" in q["text"]
    assert "may refund up to" in r["answer"] and any("1 July 2025" in x["text"] for x in r["scope"])


def test_quotes_are_exact_copies(example):
    r = go(example, "What was the refund rule on 5 October 2024?", "what_applied")
    text = example.one("select text from clauses where id=?", r["quotes"][0]["clause_id"])["text"]
    assert r["quotes"][0]["text"] in text and "14 days" in r["quotes"][0]["text"]


@pytest.mark.parametrize("q,status,words", [("I booked on March 3. Which refund rule applied?", "ask", "Which year"),
                                            ("What was the refund rule on 1 January 2024?", "refused", "before the earliest version")])
def test_unclear_or_uncovered_dates(example, q, status, words):
    r = go(example, q, "what_applied")
    assert r["status"] == status and words in r["answer"]


@pytest.mark.parametrize("q", ["My booking dates from 5 October 2024. What was the refund rule then?", "I cancelled on 5 October 2024. What refund do I get?",
                               "What was the refund rule (for bookings made before 1 July 2025) as of 5 October 2024?"])
def test_a_date_in_the_question_is_never_dropped(example, q):
    real = fake("what_applied")

    def forgetful(system, user, schema, model=None):
        r = real(system, user, schema, model)
        if schema is Understanding:
            r.version_dates = []
        return r
    r = run(make(example, embed=lambda t: None, ask=forgetful), q, TODAY)
    assert r["quotes"][0]["effective_from"] == "2024-09-01"


def test_a_date_that_belongs_to_the_rule_is_mentioned_if_not_used(example):
    def ask(system, user, schema, model=None):
        r = fake("what_applied")(system, user, schema, model)
        if schema is Understanding:
            r.version_dates = []
        return r
    r = run(make(example, embed=lambda t: None, ask=ask), "What is the refund rule for bookings made before 1 July 2025?", TODAY)
    assert r["quotes"][0]["effective_from"] == "2025-07-01" and any("as of 1 July 2025" in n for n in r["notes"])


def test_a_named_clause_is_shown_even_if_the_model_finds_nothing(example):
    r = go(example, "What did clause 3.2 say on 5 October 2024?", "what_applied", find="no such line")
    assert r["status"] == "answered" and r["quotes"][0]["number"] == "3.2" and r["quotes"][0]["effective_from"] == "2024-09-01"


def test_nothing_found_is_said_plainly(example):
    r = go(example, "Can I bring my dog?", "what_applied", find="no such line")
    assert r["status"] == "refused" and r["answer"].startswith("I can't tell")


def test_invented_number_never_reaches_the_reader(example):
    r = go(example, "What is the refund rule today?", "what_applied", answer="You get 85% back.")
    assert "85" not in r["answer"] and r["quotes"]


def test_version_without_a_date_blocks_the_answer(example):
    v = example.versions(example.documents()[0]["id"])[1]["id"]
    example.set_date(v, None)
    r = go(example, "What was the refund rule on 5 October 2024?", "what_applied")
    assert r["status"] == "refused" and "no start date" in r["answer"]


def test_when_and_what_changed(example):
    r = go(example, "In which version did checked bags go up to £30?", "when_changed")
    assert r["status"] == "answered" and r["changes"][0]["to"] in r["answer"]
    r = go(example, "What changed about refunds between 5 October 2024 and 3 March 2025?", "what_changed")
    assert r["changes"][0]["from"].endswith("2024-09-01") and r["changes"][0]["to"].endswith("2025-02-01")
    r = go(example, "What changed between 5 October 2024 and 6 October 2024?", "what_changed")
    assert "Nothing changed" in r["answer"]


def test_model_calls_only_go_to_this_computer():
    assert llm.HOST.startswith("http://127.0.0.1:") and llm.chat(llm.LOCAL).base_url == llm.HOST and llm.embedder().base_url == llm.HOST


def test_undated_question_says_what_the_rule_used_to_be(example):
    r = go(example, "What is the refund rule for a late cancellation?", "what_applied")
    assert "Before 1 July 2025" in r["answer"] and "we refund 50%" in r["answer"]


def test_direction_of_a_change_is_written_by_code(example):
    r = go(example, "What changed in clause 2.2 or 3.1 between 5 October 2024 and 3 March 2025?", "what_changed")
    assert "“14” became “21”" in r["answer"]
