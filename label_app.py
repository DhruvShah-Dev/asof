"""Label the test pairs by hand. Claude's labels are never shown here.

streamlit run label_app.py
"""
import html
import json
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from asof import ROOT  # noqa: E402
from asof.changes import word_diff  # noqa: E402

PAIRS, OUT = ROOT / "labels" / "to_label.jsonl", ROOT / "labels" / "human.jsonl"
st.set_page_config(page_title="Label edits", layout="wide")
st.markdown("""<style>.block-container{max-width:1150px;padding-top:2.2rem}
.t{white-space:pre-wrap;border:1px solid #E5E7EB;border-radius:6px;padding:.7rem .9rem;line-height:1.5;max-height:430px;overflow:auto}
del{background:#FBE3E0;color:#8A1C12} ins{background:#DDF1E1;color:#14532D;text-decoration:none;font-weight:600}</style>""", unsafe_allow_html=True)


def load(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def save(rows):
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    tmp.replace(OUT)


pairs, done = load(PAIRS), load(OUT)
if not pairs:
    st.info("There are no pairs to label yet.")
    st.stop()
seen = {r["id"] for r in done}
left = [p for p in pairs if p["id"] not in seen]
st.title("Is this a rule change?")
st.progress(len(done) / len(pairs), f"{len(done)} of {len(pairs)} done. Every answer is saved at once, so you can stop and come back.")
with st.expander("The guide", expanded=not done):
    st.markdown((ROOT / "labels" / "GUIDE.md").read_text(encoding="utf-8").split("\n", 1)[1])
if done and st.button("Undo the last one"):
    save(done[:-1])
    st.rerun()
if not left:
    st.success("All done. Thank you! Tell Claude the labels are finished.")
    st.stop()
p = left[0]
a, b = [], []
for op, x, y in word_diff(p["old"], p["new"]):
    x, y = html.escape(x), html.escape(y)
    a.append(x if op == "equal" else f"<del>{x}</del>" if x else "")
    b.append(y if op == "equal" else f"<ins>{y}</ins>" if y else "")
st.caption(f"{p['doc']} · {p['clause']}")
l, r = st.columns(2)
l.markdown("**Before**")
l.markdown(f"<div class='t'>{''.join(a)}</div>", unsafe_allow_html=True)
r.markdown("**After**")
r.markdown(f"<div class='t'>{''.join(b)}</div>", unsafe_allow_html=True)
st.write("")
c1, c2, c3 = st.columns(3)
for col, name, label, key in ((c1, "Rule change (1)", "rule change", "1"), (c2, "Wording only (2)", "wording only", "2"), (c3, "Skip (3)", "skip", "3")):
    if col.button(name, width="stretch", shortcut=key, key=label):
        save(done + [{"id": p["id"], "label": label, "at": datetime.now().isoformat(timespec="seconds")}])
        st.rerun()
