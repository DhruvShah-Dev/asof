"""Match the clauses of two versions, so a renumbered clause is not reported as one deleted and one added."""
import re


def shingles(text):
    w = re.findall(r"\w+", text.lower())
    return set(zip(w, w[1:])) | set(w)


def similarity(a, b):
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


def same_heading(a, b):
    return bool(a["heading"]) and a["heading"].lower() == b["heading"].lower()


def align(old, new):
    """Pairs of (old clause or None, new clause or None), in the order of the new version, then what was removed."""
    pairs, used_new = {}, set()

    def link(i, j):
        pairs[i] = j
        used_new.add(j)

    index = {}
    for j, c in enumerate(new):
        index.setdefault((c["number"], c["heading"].lower(), c["text"]), []).append(j)
    for i, c in enumerate(old):  # untouched clauses
        js = index.get((c["number"], c["heading"].lower(), c["text"]))
        if js:
            link(i, js.pop(0))
    so = {i: shingles(c["heading"] + " " + c["text"]) for i, c in enumerate(old) if i not in pairs}
    sn = {j: shingles(c["heading"] + " " + c["text"]) for j, c in enumerate(new) if j not in used_new}
    cand = []
    for i, a in so.items():
        for j, b in sn.items():
            s, o, n = similarity(a, b), old[i], new[j]
            num = bool(o["number"]) and o["number"] == n["number"]
            if s >= 0.6 or (num and (s >= 0.3 or same_heading(o, n) or not n["heading"])) or (same_heading(o, n) and s >= 0.15):
                cand.append((s + 0.25 * num + 0.15 * same_heading(o, n) - 0.0001 * abs(i - j), i, j))
    for _, i, j in sorted(cand, reverse=True):
        if i not in pairs and j not in used_new:
            link(i, j)
    back = {j: i for i, j in pairs.items()}
    return [(old[back[j]] if j in back else None, new[j]) for j in range(len(new))] + [(old[i], None) for i in range(len(old)) if i not in pairs]
