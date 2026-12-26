"""Label the test pairs by hand. Claude's labels are never shown here.

streamlit run label_app.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from asof import ROOT, ui  # noqa: E402

PAIRS, OUT = ROOT / "labels" / "to_label.jsonl", ROOT / "labels" / "human.jsonl"
st.set_page_config(page_title="Label edits", layout="wide")
st.html(ui.CSS)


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
a, b = ui.diff(p["old"], p["new"])
st.caption(f"{ui.plain(p['doc'])} · {ui.plain(p['clause'])}")
l, r = st.columns(2)
l.html(ui.side("Before", "", a))
r.html(ui.side("After", "", b))
st.write("")
c1, c2, c3 = st.columns(3)
for col, name, label, key in ((c1, "Rule change (1)", "rule change", "1"), (c2, "Wording only (2)", "wording only", "2"), (c3, "Skip (3)", "skip", "3")):
    if col.button(name, width="stretch", shortcut=key, key=label):
        save(done + [{"id": p["id"], "label": label, "at": datetime.now().isoformat(timespec="seconds")}])
        st.rerun()
