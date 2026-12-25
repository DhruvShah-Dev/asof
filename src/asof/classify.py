"""Is an edit a real rule change, or only a change of wording?

The fine-tuned model is used when it is installed in models/change-classifier. Otherwise simple rules decide.
"""
import re
from functools import lru_cache

from . import ROOT
from .changes import hunks, norm

MODEL_DIR = ROOT / "models" / "change-classifier"
DUTY = {"must", "shall", "may", "should", "will", "can", "cannot", "not", "no", "never", "only", "unless", "except", "all", "any", "each", "either", "both", "and", "or",
        "if", "before", "after", "within", "minimum", "maximum", "least", "most", "up", "required", "optional", "prohibited", "permitted", "without"}


def rules(old, new):
    """(label, confidence). An edit is a rule change if it touches a number or a word that carries a duty, a limit or a condition."""
    edits = hunks(old, new)
    if not edits:
        return "wording only", 1.0
    for h in edits:
        a, b = (re.findall(r"[a-z]+|\d[\d.,]*", norm(x).lower()) for x in (h["old"], h["new"]))
        gone, came = set(a) - set(b), set(b) - set(a)
        if any(c[0].isdigit() for c in gone | came) or (gone | came) & DUTY or abs(len(a) - len(b)) > 6:
            return "rule change", 0.6
    return "wording only", 0.6


@lru_cache
def labeller():
    if not (MODEL_DIR / "config.json").exists():
        return rules
    try:
        from .model import Classifier
    except ImportError:  # torch is optional: the app works without it
        return rules
    return Classifier(MODEL_DIR)
