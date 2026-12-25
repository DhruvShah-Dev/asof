"""Turn the dates in a question into the version that was in force. No AI: a wrong date here makes every later step wrong."""
import calendar
import re
from dataclasses import dataclass, field
from datetime import date

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m} | {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m} | {"sept": 9}
_M = "(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\b\.?"
_D = r"(\d{1,2})(?:st|nd|rd|th)?"
_Y = r"(\d{4})"
PATTERNS = [
    ("iso", rf"\b{_Y}-(\d{{1,2}})-(\d{{1,2}})\b"),
    ("dmy", rf"\b{_D}\s+(?:of\s+)?{_M},?\s+{_Y}\b"),
    ("mdy", rf"\b{_M}\s+{_D},?\s+{_Y}\b"),
    ("slash", rf"\b(\d{{1,2}})[/.](\d{{1,2}})[/.]{_Y}\b"),
    ("my", rf"\b{_M},?\s+{_Y}\b"),
    ("dm", rf"\b{_D}\s+(?:of\s+)?{_M}"),
    ("md", rf"\b{_M}\s+{_D}\b"),
    ("y", r"\b(?:in|during|for|since|before|after|year)\s+((?:19|20)\d{2})\b"),
    ("now", r"\b(today|right now|currently|at the moment|at present)\b"),
]


@dataclass
class Mention:
    """One date in a question. Each option is a (first day, last day) range it could mean."""
    raw: str
    start: int
    options: list
    issue: str = ""  # "", "no_year", "day_month", "invalid"

    @property
    def exact(self):
        return len(self.options) == 1 and self.options[0][0] == self.options[0][1]


def _day(y, m, d):
    try:
        x = date(int(y), int(m), int(d))
        return (x, x)
    except ValueError:
        return None


def find_dates(text, today=None, first_year=None):
    today = today or date.today()
    out, used = [], []
    for kind, pat in PATTERNS:
        for m in re.finditer(pat, text, re.I):
            if any(m.start() < e and s < m.end() for s, e in used):
                continue
            g, issue = m.groups(), ""
            if kind in ("md", "dm") and g[0 if kind == "md" else 1].lower() == "may" and g[0 if kind == "md" else 1] != "May":
                continue  # "you may 3 times" is not a date
            if kind == "iso":
                opts = [_day(*g)]
            elif kind == "dmy":
                opts = [_day(g[2], MONTHS[g[1].lower()], g[0])]
            elif kind == "mdy":
                opts = [_day(g[2], MONTHS[g[0].lower()], g[1])]
            elif kind == "slash":
                opts = list(dict.fromkeys(o for o in (_day(g[2], g[1], g[0]), _day(g[2], g[0], g[1])) if o)) or [None]
                issue = "day_month" if len(opts) > 1 else ""
            elif kind == "my":
                y, mo = int(g[1]), MONTHS[g[0].lower()]
                opts = [(date(y, mo, 1), date(y, mo, calendar.monthrange(y, mo)[1]))]
            elif kind == "y":
                opts = [(date(int(g[0]), 1, 1), date(int(g[0]), 12, 31))]
            elif kind == "now":
                opts = [(today, today)]
            else:
                mo, d = (g[0], g[1]) if kind == "md" else (g[1], g[0])
                lo = min(first_year or today.year - 1, today.year)
                opts = [o for y in range(lo, today.year + 1) if (o := _day(y, MONTHS[mo.lower()], d)) and o[0] <= today] or [None]
                issue = "no_year"
            used.append(m.span())
            if opts == [None]:
                opts, issue = [], "invalid"
            out.append(Mention(m.group(0).strip(), m.start(), opts, issue))
    return sorted(out, key=lambda x: x.start)


@dataclass
class Resolution:
    status: str  # ok, ask, before_first, undated, invalid, no_versions
    version: dict | None = None
    message: str = ""
    notes: list = field(default_factory=list)


def as_date(v):
    return date.fromisoformat(v) if isinstance(v, str) and v else (v or None)


def nice(d):
    d = as_date(d)
    return f"{d.day} {calendar.month_name[d.month]} {d.year}" if d else "no date"


def ordered(versions):
    return sorted(versions, key=lambda v: (as_date(v["effective_from"]), as_date(v.get("published")) or date.min, v["id"]))


def in_force(versions, day):
    """The latest version that had started by that day. A version starts on its own effective date."""
    live = [v for v in ordered(versions) if as_date(v["effective_from"]) <= day]
    return live[-1] if live else None


def resolve(versions, mention=None, today=None):
    """Which version applied? With no date, the newest version that has started."""
    today = today or date.today()
    if not versions:
        return Resolution("no_versions", message="No versions have been added.")
    undated = [v["label"] for v in versions if not v["effective_from"]]
    if undated:
        return Resolution("undated", message=f"I can't tell, because no start date is recorded for: {', '.join(undated)}. Add the date it took effect and ask again.")
    vs = ordered(versions)
    first, last = vs[0], vs[-1]
    if mention is None:
        v = in_force(vs, today)
        return Resolution("ok", v) if v else Resolution("before_first", message=f"None of the versions has started yet. The first starts on {nice(first['effective_from'])}.")
    if mention.issue == "invalid":
        return Resolution("invalid", message=f"“{mention.raw}” is not a real date. Please check it.")

    hits = []
    for lo, hi in mention.options:
        inside = [v for v in vs if lo < as_date(v["effective_from"]) <= hi]
        hits.append([in_force(vs, lo), *inside])
    seen = {v["id"] if v else None: v for h in hits for v in h}
    if len(seen) == 1:
        v = next(iter(seen.values()))
        if v is None:
            return Resolution("before_first", message=f"I can't tell. {mention.raw} is before the earliest version you added, which starts on {nice(first['effective_from'])}.")
        notes = []
        if mention.options[-1][0] > today:
            notes.append(f"{mention.raw} is in the future, so a newer version could replace this one before then.")
        if v["id"] == last["id"] and mention.options[-1][1] > as_date(v["effective_from"]):
            notes.append("This is the newest version you added. If a newer one exists, add it.")
        return Resolution("ok", v, notes=notes)

    if mention.issue == "no_year":
        years = ", ".join(str(o[0].year) for o in mention.options)
        return Resolution("ask", message=f"Which year do you mean by {mention.raw}? The rule differs between {years}.")
    if mention.issue == "day_month":
        a, b = (nice(o[0]) for o in mention.options)
        return Resolution("ask", message=f"Does {mention.raw} mean {a} or {b}? Different versions applied.")
    starts = "; ".join(f"{v['label']} from {nice(v['effective_from'])}" if v else "nothing you added" for v in seen.values())
    return Resolution("ask", message=f"The rule changed during {mention.raw} ({starts}). What was the exact date?")


def guess_date(text, filename=""):
    """Suggest an effective date for an uploaded file. The user confirms it. Returns (iso date or None, source, what was found)."""
    head = text[:6000]
    m = re.search(r"\b(?:effective(?:\s+(?:date|from|as of|on))?|in force (?:from|on)|valid from|comes? into (?:force|effect) on|applies from|version)\b[\s:*_]*(.{0,40})", head, re.I)
    while m:
        ds = [d for d in find_dates(m.group(1)) if d.exact and not d.issue]
        if ds:
            return ds[0].options[0][0].isoformat(), "document", " ".join(m.group(0).split())[:70]
        nxt = re.compile(r"\b(?:effective(?:\s+(?:date|from|as of|on))?|in force (?:from|on)|valid from|comes? into (?:force|effect) on|applies from|version)\b[\s:*_]*(.{0,40})", re.I).search(head, m.start() + 1)
        m = nxt
    ds = [d for d in find_dates(re.sub(r"[_]", " ", filename)) if d.exact and not d.issue]
    if ds:
        return ds[0].options[0][0].isoformat(), "filename", filename
    return None, "", ""
