"""Draw the README chart from results/summary.json.

python -m asof.chart
"""
import json

from . import ROOT

SERIES = [("plain", "Ordinary RAG", "#257de0"), ("labelled", "Ordinary RAG with version labels", "#f47230"), ("asof", "AsOf", "#00b894")]
KINDS = [("version list", "Which versions exist"), ("what changed", "What changed"), ("when changed", "When it changed"), ("content at a date", "The rule on a given date"),
         ("content", "What the rule says"), ("content, complex", "Questions with several parts")]
W, LEFT, RIGHT, BAR, GAP = 900, 250, 70, 14, 2
FONT = "font-family='Segoe UI, Helvetica, Arial, sans-serif'"


def draw(t):
    n = t["asof"]["n"]
    rows = [("All questions", n, {s: t[s]["percent"] for s, *_ in SERIES})]
    rows += [(name, t["asof"]["by_kind"][k]["n"], {s: t[s]["by_kind"][k]["percent"] for s, *_ in SERIES}) for k, name in KINDS]
    step, top = 3 * BAR + 2 * GAP + 22, 108
    h, plot = top + step * len(rows) + 34, W - LEFT - RIGHT
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {h}' width='{W}' height='{h}' role='img' {FONT}>", f"<rect width='{W}' height='{h}' fill='#ffffff'/>",
         f"<text x='24' y='34' font-size='19' font-weight='600' fill='#191919'>Share of questions answered correctly</text>",
         f"<text x='24' y='56' font-size='13' fill='#666666'>{n} hidden questions about UK law. All three systems use the same small model on a laptop.</text>"]
    x = 24
    for _, name, c in SERIES:
        o.append(f"<rect x='{x}' y='72' width='12' height='12' rx='3' fill='{c}'/><text x='{x + 18}' y='82.5' font-size='13' fill='#191919'>{name}</text>")
        x += 42 + 7.1 * len(name)
    bottom = top + step * len(rows) - 14
    for v in (0, 25, 50, 75, 100):
        gx = LEFT + plot * v / 100
        o.append(f"<line x1='{gx}' y1='{top - 8}' x2='{gx}' y2='{bottom}' stroke='{'#b8b8b8' if v == 0 else '#ececec'}'/><text x='{gx}' y='{bottom + 18}' font-size='12' fill='#666666' text-anchor='middle'>{v}%</text>")
    for i, (name, k, vals) in enumerate(rows):
        y = top + i * step
        mid = y + (3 * BAR + 2 * GAP) / 2
        o.append(f"<text x='{LEFT - 14}' y='{mid - 1}' font-size='14' font-weight='{600 if i == 0 else 400}' fill='#191919' text-anchor='end'>{name}</text><text x='{LEFT - 14}' y='{mid + 15}' font-size='12' fill='#666666' text-anchor='end'>{k} questions</text>")
        for j, (s, _, c) in enumerate(SERIES):
            v, by = vals[s], y + j * (BAR + GAP)
            w = plot * v / 100
            r = min(4, w)
            if w:
                o.append(f"<path d='M{LEFT},{by} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{BAR - 2 * r} a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z' fill='{c}'/>")
            o.append(f"<text x='{LEFT + w + 6:.1f}' y='{by + 11.5}' font-size='12' fill='#191919'>{v:.0f}%</text>")
    return "\n".join([*o, "</svg>"]) + "\n"


def main():
    t = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))["test"]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "results.svg").write_text(draw(t), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
