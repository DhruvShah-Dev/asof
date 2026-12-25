"""The fine-tuned classifier: ModernBERT reading a passage before and after an edit."""
import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .changes import passages

MAX_LEN = 512


class Classifier:
    def __init__(self, path, device="cpu"):
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.net = AutoModelForSequenceClassification.from_pretrained(path, attn_implementation="sdpa", local_files_only=True).to(device).eval()
        self.device, self.cfg = device, json.loads((path / "asof.json").read_text())

    @torch.inference_mode()
    def scores(self, pairs, batch=16):
        """Chance that each passage pair is a rule change."""
        out = []
        for i in range(0, len(pairs), batch):
            x = self.tok([p[0] for p in pairs[i:i + batch]], [p[1] for p in pairs[i:i + batch]], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(self.device)
            out += torch.softmax(self.net(**x).logits.float() / self.cfg["temperature"], -1)[:, 1].tolist()
        return out

    def decide(self, p):
        if p >= self.cfg["high"]:
            return "rule change", p
        return ("wording only", 1 - p) if p <= self.cfg["low"] else ("not sure", max(p, 1 - p))

    def __call__(self, old, new):
        ws = passages(old, new)
        if not ws:
            return "wording only", 1.0
        return self.decide(max(self.scores(ws)))
