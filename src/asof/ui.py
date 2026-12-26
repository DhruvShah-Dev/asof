"""The look of the app: dark colours, cards, the version timeline and before/after text. All text is escaped here."""
import base64
import html

from . import ROOT
from .changes import word_diff
from .dates import nice

CSS = """<style>
:root{--card:#171D27;--raise:#1E2633;--line:#2E3847;--text:#E8ECF2;--soft:#A9B4C4;--accent:#7CB0FF;--good:#7FD8A4;--ask:#7CB0FF;--warn:#F2C063}
.block-container{max-width:1080px;padding:2.6rem 1.5rem 3rem}
.stApp p,.stApp li{line-height:1.6}
[data-testid=stCaptionContainer],[data-testid=stCaptionContainer] *{color:var(--soft)!important;opacity:1}
[data-testid=stCaptionContainer] p{font-size:.9rem}
.stApp h4,[role=dialog] h4{font-size:1.12rem;line-height:1.4;padding:.9rem 0 .3rem}
/* buttons and boxes */
[data-testid^=stBaseButton]{transition:background-color .15s,border-color .15s,transform .15s}
[data-testid^=stBaseButton]:not(:disabled):active{transform:scale(.98)}
[data-testid^=stBaseButton-primary]:not(:disabled),[data-testid^=stBaseButton-primary]:not(:disabled) *{color:#0B1220!important;font-weight:650}
button:focus-visible,summary:focus-visible,a:focus-visible{outline:3px solid var(--accent)!important;outline-offset:2px}
[data-testid=stExpander] details{background:var(--card);transition:border-color .15s}
[data-testid=stExpander] details:hover{border-color:#4A5A72}
[data-testid=stExpander] summary{padding:.8rem 1rem}
[data-testid=stTabs] [role=tab]{padding:.6rem .4rem;margin-right:1rem}
.st-key-askbox{background:var(--card);padding:1.3rem 1.4rem}
.st-key-foot{margin-top:2.5rem;border-top:1px solid var(--line);padding-top:1.2rem}
/* header */
.brand{display:flex;align-items:center;gap:.75rem;font-size:1.3rem;font-weight:700;color:var(--text)}
.lead{font-size:1.12rem;color:var(--soft);max-width:44rem;line-height:1.6;margin:0}
.pill{display:inline-flex;align-items:center;gap:.5rem;font-size:.88rem;color:var(--soft);line-height:1.4}
.pill i{width:9px;height:9px;border-radius:50%;background:var(--good);flex:none}
.pill.off i{background:var(--warn)}
/* answers */
.answer{background:var(--card);border:1px solid var(--line);border-top:3px solid var(--tone);border-radius:12px;padding:1.3rem 1.5rem;color:var(--text)}
.answer.answered{--tone:var(--good)}.answer.ask{--tone:var(--ask)}.answer.refused{--tone:var(--warn)}
.answer .top{display:flex;justify-content:space-between;flex-wrap:wrap;gap:.5rem;margin-bottom:.7rem}
.answer .state{font-weight:650;color:var(--tone)}
.tag{font-size:.82rem;color:var(--soft);border:1px solid var(--line);border-radius:99px;padding:.12rem .7rem;white-space:nowrap}
.answer .body{font-size:1.12rem;line-height:1.65;white-space:pre-wrap;max-width:46rem;overflow-wrap:anywhere}
.quote{background:var(--raise);border:1px solid var(--line);border-radius:12px;padding:1.1rem 1.4rem;margin:0;color:var(--text)}
.quote .body{white-space:pre-wrap;line-height:1.65;font-size:1.05rem;max-width:46rem;overflow-wrap:anywhere}
.quote .from{display:flex;flex-wrap:wrap;gap:.3rem 1.4rem;margin-top:.9rem;padding-top:.8rem;border-top:1px solid var(--line);font-size:.9rem;color:var(--soft)}
.quote .from b{color:var(--text);font-weight:600}
/* before and after */
.side{font-size:.9rem;color:var(--soft);margin-bottom:.4rem}
.side b{color:var(--text)}
.text{white-space:pre-wrap;overflow-wrap:anywhere;background:#11161F;color:var(--text);padding:.9rem 1.1rem;border:1px solid var(--line);border-radius:10px;line-height:1.65;max-height:420px;overflow:auto}
.text del{background:#4A1F24;color:#FFB9B1;text-decoration:line-through;border-radius:3px}
.text ins{background:#173D2A;color:#A2EBBD;text-decoration:none;font-weight:600;border-radius:3px}
/* timeline */
.time{display:flex;overflow-x:auto;list-style:none;margin:0!important;padding:.4rem 0 .6rem 5px!important}
.time li{flex:1 0 170px;position:relative;padding:1.6rem 1rem 0 0!important;color:var(--soft);font-size:.9rem;line-height:1.45;margin:0!important}
.time li:before{content:"";position:absolute;top:.5rem;left:0;right:0;height:2px;background:var(--line)}
.time li:after{content:"";position:absolute;top:calc(.5rem - 5px);left:0;width:12px;height:12px;border-radius:50%;background:#0F131A;border:2px solid #6B7A91;box-sizing:border-box}
.time b{display:block;color:var(--text);font-size:.98rem}
.time li.used:after{background:var(--accent);border-color:var(--accent);box-shadow:0 0 0 4px #7CB0FF40}
.time li.used span{color:var(--accent);font-weight:600}
@media (prefers-reduced-motion:no-preference){
 .answer,.quote,.time{animation:rise .28s ease-out both}.quote{animation-delay:.06s}
 @keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
}
@media (prefers-reduced-motion:reduce){*{animation-duration:.01ms!important;transition-duration:.01ms!important}}
@media (max-width:640px){.stApp h1{font-size:1.9rem;line-height:1.25}.block-container{padding:2rem 1rem}.answer,.quote{padding:1rem 1.1rem}}
</style>"""

ICON = ROOT / "docs" / "images" / "icon.svg"
BRAND = f'<div class="brand"><img src="data:image/svg+xml;base64,{base64.b64encode(ICON.read_bytes()).decode()}" width="36" height="36" alt="">AsOf</div>'

STATE = {"answered": "Answer found", "ask": "One more detail needed", "refused": "No supported answer"}


def esc(s):
    return html.escape(str(s or ""))


def plain(s):
    """Text from a document, safe to use inside a Streamlit label."""
    return "".join("\\" + c if c in "\\`*_[]{}<>#$:~|" else c for c in " ".join(str(s or "").split()))


def answer(status, text):
    state = status if status in STATE else "refused"
    tag = '<span class="tag">AI-assisted</span>' if state == "answered" else ""
    return f'<div class="answer {state}" role="status"><div class="top"><span class="state">{STATE[state]}</span>{tag}</div><div class="body">{esc(text)}</div></div>'


def quote(q, source=True):
    where = " ".join(x for x in (q["number"], q["heading"]) if x)
    foot = (f'<div class="from"><span><b>{esc(q["doc"])}</b></span><span>Clause <b>{esc(where)}</b></span><span>{esc(q["version"])}</span>'
            f'<span>In force from <b>{nice(q["effective_from"])}</b></span></div>') if source else ""
    return f'<div class="quote"><div class="body">{esc(q["text"])}</div>{foot}</div>'


def diff(old, new):
    a, b = [], []
    for op, x, y in word_diff(old, new):
        x, y = esc(x), esc(y)
        a.append(x if op == "equal" else f"<del>{x}</del>" if x else "")
        b.append(y if op == "equal" else f"<ins>{y}</ins>" if y else "")
    return "".join(a), "".join(b)


def side(title, label, body):
    return f'<div class="side"><b>{esc(title)}</b> {esc(label)}</div><div class="text">{body}</div>'


def timeline(versions, used=None):
    """`used` is the start date of the version an answer came from."""
    out = []
    for i, v in enumerate(versions):
        on = used and v["effective_from"] == used
        note = "Used for this answer" if on else "Newest version added" if i == len(versions) - 1 else ""
        out.append(f'<li class="{"used" if on else ""}"><b>{nice(v["effective_from"])}</b>{esc(v["label"])}<br><span>{note}</span></li>')
    return f'<ol class="time" tabindex="0" aria-label="Versions, oldest first">{"".join(out)}</ol>'
