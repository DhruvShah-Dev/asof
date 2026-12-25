from pathlib import Path

from asof.answer import describe_step, history, scope, unsupported_numbers
from asof.changes import compare, word_diff
from asof.parse import OMITTED, Clause, parse

EX = Path(__file__).resolve().parents[1] / "examples"


def C(n, h, t):
    return {"id": f"{n}{h}{t}", "number": n, "heading": h, "text": t, "path": ""}


def find(changes, kind):
    return [c for c in changes if c["kind"] == kind]


def test_example_is_split_into_numbered_clauses():
    cs = parse((EX / "northwind_booking_terms_2025-02-01.md").read_text(encoding="utf-8"))
    nums = [c.number for c in cs]
    assert {"3.1", "3.2", "2.3", "6.1"} <= set(nums)
    assert next(c for c in cs if c.number == "3.1").text.startswith("If you cancel a Standard fare at least 21 days")


def test_clause_text_is_copied_exactly():
    for p in EX.glob("*.md"):
        raw = p.read_text(encoding="utf-8")
        for c in parse(raw):
            for line in c.text.split("\n"):
                assert line in raw


def test_word_diff_rebuilds_both_texts():
    a, b = "Refund within 14 days, or £25.", "Refund within 7 working days, or £30."
    d = word_diff(a, b)
    assert "".join(x[1] for x in d) == a and "".join(x[2] for x in d) == b


def test_renumbered_clause_is_not_deleted_and_added():
    old = [C("4", "Baggage", "Each traveller may bring one cabin bag of up to 10 kg."), C("5", "Complaints", "Send complaints within 60 days.")]
    new = [C("4", "Our right to cancel", "If we cancel you get your money back or another trip."), C("5", "Baggage", old[0]["text"]), C("6", "Complaints", old[1]["text"])]
    r = compare(old, new)
    assert len(find(r, "renumbered")) == 2 and len(find(r, "added")) == 1 and not find(r, "removed")


def test_changed_definition_flags_clauses_that_use_it():
    old = [C("1", "Definitions", "“Working day” means Monday to Friday."), C("2", "Refunds", "We pay within 10 working days."), C("3", "Bags", "One bag.")]
    new = [C("1", "Definitions", "“Working day” means Monday to Thursday."), old[1], old[2]]
    ind = find(compare(old, new), "indirect")
    assert [c["new"]["number"] for c in ind] == ["2"] and "working day" in ind[0]["reason"]


def test_changed_clause_flags_clauses_that_point_to_it():
    old = [C("3", "Refunds", "Refund in 14 days."), C("8", "Groups", "Clause 3 applies to groups."), C("9", "Other", "Section 3 of the Sale of Goods Act applies.")]
    new = [C("3", "Refunds", "Refund in 30 days."), old[1], old[2]]
    assert [c["new"]["number"] for c in find(compare(old, new), "indirect")] == ["8"]


def test_quote_marks_and_spaces_are_not_changes():
    assert compare([C("1", "A", "The “fee”  is £5.")], [C("1", "A", 'The "fee" is £5.')]) == []


def test_omitted_clause_counts_as_removed():
    assert compare([C("1", "A", "Pay a fee.")], [C("1", "A", OMITTED)])[0]["kind"] == "removed"


def test_example_history(example):
    s = example
    c = s.one("select l.id from clauses l join versions v on v.id=l.version_id where number='3.2' and effective_from='2024-09-01'")
    steps = [describe_step(x) for x in history(s, c["id"])]
    assert len(steps) == 2 and "14" in steps[0] and "21" in steps[0] and "may refund up to" in steps[1]
    # 3.4 never changes its wording, but "working day" does
    c = s.one("select l.id from clauses l join versions v on v.id=l.version_id where number='3.4' and effective_from='2024-09-01'")
    assert [x["kind"] for x in history(s, c["id"])] == ["indirect"]


def test_scope_sentences_are_found(example):
    v = example.one("select id from versions where effective_from='2025-02-01'")
    got = scope(example, v["id"])
    assert any("on or after 1 February 2025" in x["text"] for x in got) and any("1 July 2025" in x["text"] for x in got)


def test_invented_numbers_are_caught():
    assert unsupported_numbers("Refund of £1,500 in 21 days", "a refund of 1500 pounds in 14 days") == ["21"]


def test_legislation_notes_are_kept_apart():
    t = """# Test Act 2003 - Schedule 4 Part 2

Source: https://www.legislation.gov.uk/ukpga/2003/1

---

### **Part 2**U.K.General

6(1)The value must not exceed [[F4](#commentary-key-1 "View")£60,000].U.K.

Textual Amendments

[F4](#reference-key-1 "Go")Sum in Sch. 4 para. 6(1) substituted (6.4.2023)
"""
    c = parse(t)[0]
    assert (c.number, c.text) == ("6", "(1)The value must not exceed £60,000.") and "substituted" in c.notes
    assert isinstance(c, Clause)


def test_deleting_a_document_removes_its_words(tmp_path):
    from asof.library import add_example
    from asof.store import Store
    s = Store(tmp_path / "a.db")
    add_example(s)
    s.delete_document(s.documents()[0]["id"])
    s.db.close()
    assert all(b"Standard fare" not in p.read_bytes() for p in tmp_path.iterdir())


def test_passages_keep_every_edit_and_do_not_repeat_text():
    from asof.changes import passages
    mid = " ".join(f"w{i}" for i in range(100))
    old, new = f"Pay £5 now. {mid} Refund in 14 days.", f"Pay £6 now. {mid} Refund in 21 days."
    (a, b), = passages(old, new)
    assert "£5" in a and "14 days" in a and "£6" in b and "21 days" in b and "w50" not in a and a.count("w3 ") == 1
    assert passages("Same text.", "Same text.") == []
