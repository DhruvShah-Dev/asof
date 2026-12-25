"""AsOf: which version of a rule applied on a date, and what changed. Runs entirely on this computer.

streamlit run app.py
"""
import html
import sys
from datetime import date
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from asof import DATA, llm  # noqa: E402
from asof.changes import build, word_diff  # noqa: E402
from asof.classify import labeller  # noqa: E402
from asof.dates import nice  # noqa: E402
from asof.graph import make, run  # noqa: E402
from asof.library import add, add_example, inspect  # noqa: E402
from asof.parse import ParseError  # noqa: E402
from asof.store import Store  # noqa: E402

st.set_page_config(page_title="AsOf", page_icon="📅", layout="wide")
st.markdown("""<style>
.block-container{max-width:1120px;padding-top:2.2rem}
.q{border-left:3px solid #1F5F8B;padding:.55rem .9rem;margin:.4rem 0;background:#F3F7FA;white-space:pre-wrap}
.src{font-size:.85rem;color:#4B5563}
.old,.new{white-space:pre-wrap;padding:.6rem .8rem;border:1px solid #E5E7EB;border-radius:6px;font-size:.94rem;line-height:1.5;max-height:420px;overflow:auto}
.old del{background:#FBE3E0;color:#8A1C12;text-decoration:line-through}
.new ins{background:#DDF1E1;color:#14532D;text-decoration:none;font-weight:600}
</style>""", unsafe_allow_html=True)

BADGE = {"rule change": ":red-badge[Rule change]", "wording only": ":gray-badge[Wording only]", "not sure": ":orange-badge[Not sure: please read it]",
         "possible effect": ":orange-badge[Same words, meaning may differ]"}


def label(old, new):
    """Loads the classifier only when there is a new edit to label, because loading is slow."""
    return labeller()(old, new)


@st.cache_resource
def shared(name):
    return Store(DATA / f"{name}.db")


def ready():
    """Is Ollama running, with both models?"""
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(llm.HOST + "/api/tags", timeout=3) as r:
            have = {m["name"] for m in json.load(r)["models"]}
    except OSError:
        return "Ollama is not running. Start it, then refresh this page."
    need = [m for m in (llm.LOCAL, llm.EMBED) if m not in have]
    return f"Download the model first: `ollama pull {need[0]}`" if need else ""


def diff_html(old, new):
    a, b = [], []
    for op, x, y in word_diff(old, new):
        x, y = html.escape(x), html.escape(y)
        a.append(x if op == "equal" else f"<del>{x}</del>" if x else "")
        b.append(y if op == "equal" else f"<ins>{y}</ins>" if y else "")
    return "".join(a), "".join(b)


def show_change(c, open_=False):
    name = " ".join(x for x in (c["number"], c["heading"]) if x) or "Opening text"
    title = {"added": "New clause", "removed": "Removed clause", "renumbered": "Renumbered", "indirect": "Affected clause"}.get(c["kind"], "Edited clause")
    with st.expander(f"**{name}** · {title} from {nice(c['date'])}", expanded=open_):
        st.markdown(BADGE.get(c["label"], ""))
        if c["kind"] == "indirect":
            st.write(c["reason"])
            old, new = c["removed"] or "(not defined before)", c["added"] or "(no longer there)"
        elif c["kind"] == "renumbered":
            st.write(f"Was clause {c['removed']}, now clause {c['added']}. The words are the same.")
            return
        else:
            old, new = c["old"] if c["kind"] != "added" else "", c["new"] if c["kind"] != "removed" else ""
        x, y = diff_html(old or "", new or "")
        l, r = st.columns(2)
        l.markdown(f"<div class='src'>Before: {html.escape(c['from'])}</div><div class='old'>{x or '(did not exist)'}</div>", unsafe_allow_html=True)
        r.markdown(f"<div class='src'>After: {html.escape(c['to'])}</div><div class='new'>{y or '(removed)'}</div>", unsafe_allow_html=True)


def show_answer(r):
    box = {"answered": st.success, "ask": st.info}.get(r["status"], st.warning)
    box(r["answer"], icon={"answered": "✅", "ask": "❓"}.get(r["status"], "🚫"))
    for q in r["quotes"]:
        where = " ".join(x for x in (q["number"], q["heading"]) if x)
        st.markdown(f"<div class='q'>{html.escape(q['text'])}</div><div class='src'>{html.escape(q['doc'])}, clause {html.escape(where)} · {html.escape(q['version'])} · in force from {nice(q['effective_from'])}</div>",
                    unsafe_allow_html=True)
    if r["scope"] and r["status"] == "answered":
        st.markdown("**Check who each version covers.** The version in force on a date is not always the one that applies to you:")
        for s in r["scope"]:
            st.markdown(f"- {s['version']}, clause {s['number']}: “{s['text']}”")
    if r["later"]:
        st.markdown("**Changes since then**")
        for c in r["later"]:
            show_change(c, open_=len(r["later"]) < 3)
    if r["changes"]:
        st.markdown("**The exact change**")
        for i, c in enumerate(r["changes"]):
            show_change(c, open_=i == 0)
    if r.get("closest"):
        with st.expander("Closest text I found"):
            for q in r["closest"]:
                st.markdown(f"<div class='q'>{html.escape(q['text'])}</div>", unsafe_allow_html=True)
    for n in r["notes"]:
        st.caption(n)
    if r["status"] == "answered":
        st.caption("The quoted text and dates are exact. The explanation is written by a small AI model and can be wrong, so check it against the quote. "
                   "Based only on the versions you added. This is not legal advice.")


def prepare(store):
    bar = st.progress(0.0, "Reading the clauses…")
    for d in store.documents():
        build(store, d["id"], label)
    llm.fill_vectors(store, progress=lambda p: bar.progress(p, "Preparing search on this computer…"))
    bar.empty()


st.title("AsOf")
st.write("Find out which version of a rule applied on a date, and what has changed since. Your documents stay on this computer.")
mode = st.segmented_control("Documents", ["Example", "My documents"], default="Example", label_visibility="collapsed") or "Example"
store = shared("example" if mode == "Example" else "library")
if mode == "Example" and not store.documents():
    with st.spinner("Getting the example ready. The first start can take a minute or two…"):
        add_example(store, label)

problem = ready()
if problem:
    st.error(problem)

if mode == "My documents":
    with st.expander("Add versions", expanded=not store.documents()):
        files = st.file_uploader("Add two or more versions of the same document", type=["md", "txt", "docx", "pdf"], accept_multiple_files=True)
        if files:
            infos = []
            for f in files:
                try:
                    infos.append(inspect(f.name, f.getvalue()))
                except ParseError as e:
                    st.error(str(e))
                except Exception:  # noqa: BLE001  damaged or password-protected files
                    st.error(f"{f.name}: this file could not be opened. It may be damaged or password-protected.")
            if infos:
                with st.form("dates"):
                    name = st.text_input("Document name", infos[0]["title"])
                    st.write("Check the day each version **took effect**. This decides every answer.")
                    days = []
                    for i, x in enumerate(infos):
                        l, r = st.columns([2, 3], vertical_alignment="center")
                        days.append(l.date_input(x["name"], date.fromisoformat(x["date"]) if x["date"] else None, key=f"d{i}{x['name']}",
                                                 min_value=date(1900, 1, 1), max_value=date(2100, 1, 1), format="DD/MM/YYYY"))
                        r.caption(f"{len(x['clauses'])} clauses. " + (f"Suggested from the {x['source']}: “{x['found']}”" if x["date"] else "No start date found. Please enter it."))
                    if st.form_submit_button("Add these versions", type="primary"):
                        if None in days:
                            st.error("Enter a start date for every version.")
                        elif len(set(days)) < len(days):
                            st.error("Two versions have the same start date. Each version needs its own.")
                        else:
                            for x, d in zip(infos, days):
                                add(store, x, doc=name.strip() or x["title"], day=d.isoformat(), label=f"Version from {nice(d)}")
                            st.session_state.pop("r", None)
                            st.rerun()

docs = store.documents()
if docs:
    ask, compare_, manage = st.tabs(["Ask", "All changes", "Versions"])
    with ask:
        if mode == "Example":
            st.caption("Example: three versions of booking terms from a made-up travel company.")
            tries = ["I booked on March 3. Which refund rule applied to me, and what changed since?",
                     "I booked on 3 March 2025 and cancel 15 days before departure. What refund do I get, and what changed since?",
                     "I booked on 5 October 2024. When will my refund be paid, and what changed since?", "Can I bring my dog?"]
            pick = st.pills("Try one", tries, label_visibility="collapsed")
            if pick and pick != st.session_state.get("last"):
                st.session_state.last = st.session_state.q = pick
        with st.form("ask", border=False):
            q = st.text_input("Your question", key="q", placeholder="I booked on 3 March 2025. Which refund rule applied to me?")
            go = st.form_submit_button("Ask", type="primary", disabled=bool(problem))
        if go and q.strip():
            try:
                with st.spinner("Checking the versions… The first question can take a minute or two while the model loads."):
                    prepare(store)
                    st.session_state.r = (mode, q, run(make(store, labeller=label), q.strip(), date.today()))
            except Exception as e:  # noqa: BLE001
                st.session_state.pop("r", None)
                st.error(f"Something went wrong, so there is no answer. {str(e)[:200]}")
        if st.session_state.get("r", ("",))[0] == mode:
            show_answer(st.session_state.r[2])
    with compare_:
        d = st.selectbox("Document", docs, format_func=lambda x: x["name"])
        build(store, d["id"], label)
        vs = {v["id"]: v for v in store.versions(d["id"])}
        from asof.answer import saved_card
        rows = store.rows("select x.*, a.label from_label, b.label to_label, b.effective_from to_date from changes x join versions a on a.id=x.from_version join versions b on b.id=x.to_version where x.doc_id=? order by b.effective_from, x.id", d["id"])
        hide = st.toggle("Hide wording-only edits")
        hints = sum(r["kind"] == "indirect" for r in rows)
        also = hints and st.toggle(f"Also show clauses with the same words that these edits may affect ({hints})", help="These are only hints. On real law, about 1 in 4 that we checked mattered, and some effects are missed.")
        rows = [r for r in rows if not (hide and r["label"] == "wording only") and (also or r["kind"] != "indirect")]
        if len(vs) < 2:
            st.info("Add a second version to see changes.")
        for vid in dict.fromkeys(r["to_version"] for r in rows):
            st.subheader(f"From {nice(vs[vid]['effective_from'])}")
            for r in [r for r in rows if r["to_version"] == vid][:150]:
                show_change(saved_card(store, r))
    with manage:
        for d in docs:
            st.markdown(f"**{d['name']}**")
            st.dataframe([{"Took effect": nice(v["effective_from"]), "Version": v["label"], "File": v["filename"], "Date came from": {"user": "you", "document": "the document", "filename": "the file name"}.get(v["date_source"], "")} for v in store.versions(d["id"])], hide_index=True)
            if mode == "My documents":
                sure = st.checkbox(f"Yes, delete every version of “{d['name']}”", key=f"s{d['id']}")
                if st.button("Delete from this computer", key=f"x{d['id']}", disabled=not sure):
                    store.delete_document(d["id"])
                    st.session_state.pop("r", None)
                    st.rerun()
elif mode == "My documents":
    st.info("Add two or more versions of a document to start.")
