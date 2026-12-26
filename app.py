"""AsOf: which version of a rule applied on a date, and what changed. Runs entirely on this computer.

streamlit run app.py
"""
import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from asof import DATA, ROOT, llm, ui  # noqa: E402
from asof.answer import saved_card  # noqa: E402
from asof.changes import build  # noqa: E402
from asof.classify import labeller  # noqa: E402
from asof.dates import nice  # noqa: E402
from asof.graph import make, run  # noqa: E402
from asof.library import add, add_example, inspect  # noqa: E402
from asof.parse import ParseError  # noqa: E402
from asof.store import Store  # noqa: E402

TERMS = "2026-12-26"  # change this with legal/terms.md, and everyone is asked to agree again
AGREED = DATA / "agreed.json"
COMPARING = "Comparing the versions. The first time can take a minute or two."

st.set_page_config(page_title="AsOf", page_icon=str(ui.ICON), layout="wide")
st.html(ui.CSS)

BADGE = {"rule change": ":red-badge[Rule change]", "wording only": ":gray-badge[Wording only]", "not sure": ":orange-badge[Not sure, please read]",
         "possible effect": ":orange-badge[Meaning may differ]"}
KIND = {"added": ("New clause", "add_circle"), "removed": ("Removed clause", "do_not_disturb_on"), "renumbered": ("Renumbered", "tag"),
        "indirect": ("Affected clause", "link")}


def label(old, new):
    """Loads the classifier only when there is a new edit to label, because loading is slow."""
    return labeller()(old, new)


@st.cache_resource
def shared(name):
    return Store(DATA / f"{name}.db")


def ready():
    """Is Ollama running, with both models?"""
    try:
        with urllib.request.urlopen(llm.HOST + "/api/tags", timeout=3) as r:
            have = {m["name"] for m in json.load(r)["models"]}
    except OSError:
        return "Ollama is not running, so questions cannot be answered yet. Start Ollama, then refresh this page."
    need = [m for m in (llm.LOCAL, llm.EMBED) if m not in have]
    return f"An AI model is missing. Run `ollama pull {need[0]}` in a terminal, then refresh this page." if need else ""


def agreed():
    try:
        return json.loads(AGREED.read_text(encoding="utf-8")).get("terms") == TERMS
    except (OSError, ValueError, AttributeError):
        return False


def legal_text():
    for tab, name in zip(st.tabs([":material/gavel: Terms of use", ":material/lock: Privacy", ":material/info: AI and licences"]), ("terms", "privacy", "notices")):
        tab.markdown((ROOT / "legal" / f"{name}.md").read_text(encoding="utf-8"))


@st.dialog("Terms, privacy and licences", width="large", icon=":material/gavel:")
def legal():
    legal_text()


def welcome():
    st.html(ui.BRAND)
    st.title("Before you start")
    st.html('<p class="lead">AsOf shows which version of a document was in force on a date, and what changed. Please read these points first.</p>')
    for col, (icon, head, text) in zip(st.columns(3), (
            ("gavel", "Not legal advice", "AsOf is a reading aid, not a lawyer. For a decision that matters, ask a qualified professional."),
            ("smart_toy", "AI can be wrong", "A small AI model writes the explanations. Check every answer against the original document."),
            ("lock", "Stays on this computer", "Documents and questions are not sent over the internet. Saved documents are not encrypted by AsOf."))):
        with col.container(border=True, height="stretch"):
            st.markdown(f"#### :material/{icon}: {head}")
            st.write(text)
    with st.expander("Read the full terms, privacy notice and licences", icon=":material/description:"):
        legal_text()
    ok = st.checkbox("I have read and agree to the terms of use, and I understand that AsOf can make mistakes.")
    if st.button("Continue", type="primary", icon=":material/arrow_forward:", disabled=not ok):
        DATA.mkdir(parents=True, exist_ok=True)
        AGREED.write_text(json.dumps({"terms": TERMS, "on": date.today().isoformat()}), encoding="utf-8")
        st.rerun()


def show_change(c, open_=False):
    name = ui.plain(" ".join(x for x in (c["number"], c["heading"]) if x)) or "Opening text"
    title, icon = KIND.get(c["kind"], ("Edited clause", "edit"))
    with st.expander(f"**{name}** · {title} {BADGE.get(c['label'], '')}", expanded=open_, icon=f":material/{icon}:"):
        st.caption(f"Took effect on {nice(c['date'])}")
        if c["kind"] == "indirect":
            st.write(ui.plain(c["reason"]))
            old, new = c["removed"] or "(not defined before)", c["added"] or "(no longer there)"
        elif c["kind"] == "renumbered":
            st.write(f"This was clause {ui.plain(c['removed'])} and is now clause {ui.plain(c['added'])}. The words are the same.")
            return
        else:
            old, new = c["old"] if c["kind"] != "added" else "", c["new"] if c["kind"] != "removed" else ""
        x, y = ui.diff(old or "", new or "")
        l, r = st.columns(2)
        l.html(ui.side("Before", c["from"], x or "(did not exist)"))
        r.html(ui.side("After", c["to"], y or "(removed)"))


def show_answer(store, r):
    st.html(ui.answer(r["status"], r["answer"]))
    if r["quotes"]:
        st.subheader("Exact text from your document")
        for q in r["quotes"]:
            st.html(ui.quote(q))
        first = r["quotes"][0]
        doc = next((d for d in store.documents() if d["name"] == first["doc"]), None)
        if doc:
            st.html(ui.timeline(store.versions(doc["id"]), first["effective_from"]))
    if r["scope"] and r["status"] == "answered":
        st.warning("**Check who each version covers.** The version in force on a date is not always the one that applies to you.\n\n"
                   + "\n".join(f"- {ui.plain(s['version'])}, clause {ui.plain(s['number'])}: “{ui.plain(s['text'])}”" for s in r["scope"]), icon=":material/group:")
    if r["later"]:
        st.subheader("Changes since then")
        for c in r["later"]:
            show_change(c, open_=len(r["later"]) < 3)
    if r["changes"]:
        st.subheader("The exact change")
        for i, c in enumerate(r["changes"]):
            show_change(c, open_=i == 0)
    if r.get("closest"):
        with st.expander("Closest text found", icon=":material/search:"):
            for q in r["closest"]:
                st.html(ui.quote(q, source=False))
    for n in r["notes"]:
        st.info(ui.plain(n), icon=":material/info:")
    if r["status"] == "answered":
        st.caption(":material/warning: **Check before you rely on this.** AI can misread a time limit or condition, so compare the answer with the exact text and "
                   "your original document. It is based only on the versions and dates you added. This is not legal advice.")


def prepare(store):
    bar = st.progress(0.0, "Reading the clauses…")
    for d in store.documents():
        build(store, d["id"], label)
    llm.fill_vectors(store, progress=lambda p: bar.progress(p, "Preparing search on this computer…"))
    bar.empty()


def add_versions(store):
    st.caption(":material/shield: Only add documents you are allowed to use. Remove personal details you do not need. Files are saved on this computer and are not encrypted by AsOf.")
    files = st.file_uploader("Choose two or more versions of the same document", type=["md", "txt", "docx", "pdf"], accept_multiple_files=True,
                             help="Scanned PDFs cannot be read, because they contain pictures instead of text.")
    infos = []
    for f in files or []:
        try:
            infos.append(inspect(f.name, f.getvalue()))
        except ParseError as e:
            st.error(ui.plain(e), icon=":material/error:")
        except Exception:  # noqa: BLE001  damaged or password-protected files
            st.error(f"{ui.plain(f.name)} could not be opened. It may be damaged or password-protected.", icon=":material/error:")
    if not infos:
        return
    with st.form("dates"):
        name = st.text_input("Document name", infos[0]["title"])
        st.markdown("**When did each version take effect?** Every answer depends on these dates, so check them against the document.")
        days = []
        for i, x in enumerate(infos):
            l, r = st.columns([2, 3], vertical_alignment="center")
            days.append(l.date_input(ui.plain(x["name"]), date.fromisoformat(x["date"]) if x["date"] else None, key=f"d{i}{x['name']}",
                                     min_value=date(1900, 1, 1), max_value=date(2100, 1, 1), format="DD/MM/YYYY"))
            r.caption(f"{len(x['clauses'])} clauses. " + (f"Suggested from the {x['source']}: “{ui.plain(x['found'])}”" if x["date"] else "No start date found. Please enter it."))
        if st.form_submit_button("Add these versions", type="primary", icon=":material/add:"):
            if None in days:
                st.error("Enter a start date for every version.", icon=":material/error:")
            elif len(set(days)) < len(days):
                st.error("Two versions have the same start date. Each version needs its own.", icon=":material/error:")
            else:
                with st.spinner(COMPARING):
                    for x, d in zip(infos, days):
                        add(store, x, doc=name.strip() or x["title"], day=d.isoformat(), label=f"Version from {nice(d)}")
                    for d in store.documents():
                        build(store, d["id"], label)
                st.session_state.pop("r", None)
                st.rerun()


def ask_tab(store, mode, problem):
    with st.container(border=True, key="askbox"):
        with st.form("ask", border=False):
            q = st.text_input("Ask about a rule and a date", key="q", placeholder="I booked on 3 March 2025. Which refund rule applied to me?")
            go = st.form_submit_button("Find the answer", type="primary", icon=":material/search:", disabled=bool(problem))
        if mode == "Example":
            tries = {"Refund rule, no year given": "I booked on March 3. Which refund rule applied to me, and what changed since?",
                     "Cancelling 15 days before": "I booked on 3 March 2025 and cancel 15 days before departure. What refund do I get, and what changed since?",
                     "When a refund is paid": "I booked on 5 October 2024. When will my refund be paid, and what changed since?",
                     "Something not covered": "Can I bring my dog?"}

            def use():
                if st.session_state.pick:
                    st.session_state.q = tries[st.session_state.pick]
            st.pills("Try an example", list(tries), key="pick", on_change=use)
            st.caption("These are booking terms from a made-up travel company.")
    if go and q.strip():
        try:
            with st.spinner("Checking the versions. The first question can take a minute or two while the AI model loads."):
                prepare(store)
                st.session_state.r = (mode, q, run(make(store, labeller=label), q.strip(), date.today()))
        except Exception as e:  # noqa: BLE001
            st.session_state.pop("r", None)
            st.error(f"Something went wrong, so there is no answer. Please try again. Details: {ui.plain(str(e)[:200])}", icon=":material/error:")
    if st.session_state.get("r", ("",))[0] == mode:
        st.caption(f"You asked: {ui.plain(st.session_state.r[1])}")
        show_answer(store, st.session_state.r[2])


def changes_tab(store, docs):
    d = st.selectbox("Document", docs, format_func=lambda x: x["name"])
    with st.spinner(COMPARING):
        build(store, d["id"], label)
    vs = {v["id"]: v for v in store.versions(d["id"])}
    if len(vs) < 2:
        st.info("Add a second version to see what changed.", icon=":material/info:")
        return
    rows = store.rows("select x.*, a.label from_label, b.label to_label, b.effective_from to_date from changes x join versions a on a.id=x.from_version join versions b on b.id=x.to_version where x.doc_id=? order by b.effective_from, x.id", d["id"])
    direct = [r for r in rows if r["kind"] != "indirect"]
    for col, (name, n) in zip(st.columns(3), (("Rule changes", sum(r["label"] == "rule change" for r in direct)), ("Wording only", sum(r["label"] == "wording only" for r in direct)),
                                              ("Not sure", sum(r["label"] == "not sure" for r in direct)))):
        col.metric(name, n, border=True)
    st.caption("Labels are automatic and can be wrong. Read the text before you rely on one.")
    hide = st.toggle("Hide wording-only edits")
    hints = len(rows) - len(direct)
    also = hints and st.toggle(f"Also show clauses with the same words that these edits may affect ({hints})",
                               help="These are only hints. On real law, about 1 in 4 that we checked mattered, and some effects are missed.")
    rows = [r for r in (rows if also else direct) if not (hide and r["label"] == "wording only")]
    if not rows:
        st.info("There are no changes to show.", icon=":material/info:")
    for vid in dict.fromkeys(r["to_version"] for r in rows):
        st.subheader(f"From {nice(vs[vid]['effective_from'])}")
        here = [r for r in rows if r["to_version"] == vid]
        for r in here[:150]:
            show_change(saved_card(store, r))
        if len(here) > 150:
            st.warning(f"Showing the first 150 of {len(here)} changes.", icon=":material/warning:")


def versions_tab(store, docs, mode):
    st.caption("AsOf cannot tell whether a version is missing. Check that this list is complete.")
    for d in docs:
        vs = store.versions(d["id"])
        with st.container(border=True):
            st.markdown(f"### {ui.plain(d['name'])}")
            st.html(ui.timeline(vs))
            st.dataframe([{"Took effect": nice(v["effective_from"]), "File": v["filename"],
                           "Date came from": {"user": "You", "document": "The document", "filename": "The file name"}.get(v["date_source"], "")} for v in vs], hide_index=True)
            if mode == "My documents":
                sure = st.checkbox(f"Yes, permanently delete every version of “{ui.plain(d['name'])}” from AsOf", key=f"s{d['id']}")
                if st.button("Delete from this computer", key=f"x{d['id']}", disabled=not sure, icon=":material/delete:",
                             help="Your original files, backups and synced copies are not deleted."):
                    store.delete_document(d["id"])
                    st.session_state.pop("r", None)
                    st.rerun()


page = st.empty()
if not agreed():
    with page.container():
        welcome()
    st.stop()
page.empty()  # clears the welcome page at once, before the slower example loads

left, right = st.columns([1, 1], vertical_alignment="center")
left.html(ui.BRAND)
with right.container(horizontal=True, horizontal_alignment="right"):
    mode = st.segmented_control("Documents", ["Example", "My documents"], default="Example", label_visibility="collapsed") or "Example"
st.title("Find the rule that applied on any date")
problem = ready()
st.html('<p class="lead">See the exact clause in force on a day, where it came from, and what has changed since.</p>'
        f'<p class="pill {"off" if problem else ""}" style="margin:.9rem 0 .4rem"><i></i>{"Local AI is not ready" if problem else "Local AI ready. Your documents stay on this computer."}</p>')
if problem:
    st.error(problem, icon=":material/power_off:")

store = shared("example" if mode == "Example" else "library")
if mode == "Example" and not store.documents():
    with st.spinner("Getting the example ready. The first start can take a minute or two."):
        add_example(store, label)
docs = store.documents()
if mode == "My documents":
    with st.expander("Add versions", expanded=not docs, icon=":material/upload_file:"):
        add_versions(store)
if docs:
    ask, changed, versions = st.tabs([":material/search: Ask", ":material/compare_arrows: What changed", ":material/history: Versions"])
    with ask:
        ask_tab(store, mode, problem)
    with changed:
        changes_tab(store, docs)
    with versions:
        versions_tab(store, docs, mode)
else:
    st.info("Add two or more versions of a document to start.", icon=":material/info:")

with st.container(key="foot"):
    l, r = st.columns([3, 1], vertical_alignment="center")
    l.caption("AsOf uses AI and can make mistakes. It is a reading aid, not legal advice, and not an official source of law.")
    with r.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Terms and privacy", type="tertiary", icon=":material/gavel:"):
            legal()
