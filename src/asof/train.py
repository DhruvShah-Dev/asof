"""Fine-tune ModernBERT-base to tell a rule change from a change of wording.

python -m asof.train            train, choose cut-offs on development documents, save to models/
"""
import json
import random
import sys

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from . import ROOT
from .classify import MODEL_DIR, rules
from .label import PAIRS, drafts, made_up
from .model import MAX_LEN
from .run import load

BASE, REV = "answerdotai/ModernBERT-base", "8949b909ec900327062f0ebf497f51aef5e6f0c8"
EPOCHS, BATCH, LR, SEED = 4, 8, 3e-5, 1


def data():
    lab, rows = drafts(), [r for r in load(PAIRS) if r["split"] == "train"]
    rows = [{**r, "y": int(lab[r["id"]]["label"] == "rule change")} for r in rows if r["id"] in lab]
    docs = sorted({r["doc"] for r in rows})
    random.Random(SEED).shuffle(docs)
    dev_docs, n = set(), 0
    for d in docs:  # whole documents, about 15% of the pairs
        k = sum(r["doc"] == d for r in rows)
        if n + k <= 0.17 * len(rows):
            dev_docs.add(d)
            n += k
    dev = [r for r in rows if r["doc"] in dev_docs]
    train = [r for r in rows if r["doc"] not in dev_docs]
    extra = [{**r, "y": int(r["label"] == "rule change")} for r in made_up(train)]
    return train, extra, dev


def metrics(y, p, low=0.5, high=0.5):
    y, p = np.array(y), np.array(p)
    rule, word = p >= high if high > low else p > high, p <= low
    rec = lambda a, b: float((a & b).sum() / max(1, b.sum()))  # noqa: E731
    f = []
    for pred, true in ((rule, y == 1), (word, y == 0)):
        tp = (pred & true).sum()
        f.append(2 * tp / max(1, pred.sum() + true.sum()))
    return {"n": len(y), "accuracy": float(((rule & (y == 1)) | (word & (y == 0))).mean()), "macro_f1": float(np.mean(f)), "rule_changes_called_wording": rec(word, y == 1), "wording_called_rule_change": rec(rule, y == 0),
            "not_sure": float((~rule & ~word).mean())}


def fit(use_made_up=True, seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    train, extra, dev = data()
    rows = train + (extra if use_made_up else [])
    tok = AutoTokenizer.from_pretrained(BASE, revision=REV)
    net = AutoModelForSequenceClassification.from_pretrained(BASE, revision=REV, num_labels=2, attn_implementation="sdpa").cuda()
    share = sum(r["y"] for r in rows) / len(rows)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([0.5 / (1 - share), 0.5 / share]).cuda().float())
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * (len(rows) // BATCH)
    sched, scaler = get_linear_schedule_with_warmup(opt, steps // 10, steps), torch.amp.GradScaler("cuda")

    def enc(b):
        return tok([r["old"] for r in b], [r["new"] for r in b], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to("cuda")

    def predict(rs):
        net.eval()
        out = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(rs), 16):
                out.append(net(**enc(rs[i:i + 16])).logits.float().cpu())
        return torch.cat(out)
    best = (-1, None, None)
    for ep in range(EPOCHS):
        net.train()
        random.shuffle(rows)
        # Batches of similar length waste less padding.
        blocks = [sorted(rows[i:i + BATCH * 20], key=lambda r: len(r["old"]) + len(r["new"])) for i in range(0, len(rows), BATCH * 20)]
        batches = [b[i:i + BATCH] for b in blocks for i in range(0, len(b), BATCH)]
        random.shuffle(batches)
        total = 0
        for b in batches:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = net(**enc(b)).logits
            loss = loss_fn(logits.float(), torch.tensor([r["y"] for r in b]).cuda())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            total += loss.item()
        z = predict(dev)
        m = metrics([r["y"] for r in dev], torch.softmax(z, -1)[:, 1].numpy())
        print(ep + 1, round(total / len(batches), 3), {k: round(v, 3) for k, v in m.items()}, flush=True)
        if m["macro_f1"] > best[0]:
            best = (m["macro_f1"], {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, z)
    net.load_state_dict(best[1])
    y = torch.tensor([r["y"] for r in dev])
    T = min((torch.nn.functional.cross_entropy(best[2] / t, y).item(), t) for t in np.arange(0.5, 5.01, 0.1))[1]
    p = torch.softmax(best[2] / T, -1)[:, 1].numpy()
    # Cut-offs, from development documents only: at most 5% of rule changes may be called wording only, at most 10% the other way.
    y = y.numpy()
    low = max([t for t in np.arange(0.02, 0.51, 0.01) if (p[y == 1] <= t).mean() <= 0.05], default=0.02)
    high = min([t for t in np.arange(0.5, 0.99, 0.01) if (p[y == 0] >= t).mean() <= 0.10], default=0.98)
    return net, tok, {"temperature": float(T), "low": round(float(low), 2), "high": round(float(high), 2)}, dev, p, (len(train), len(extra) if use_made_up else 0)


def main():
    net, tok, cfg, dev, p, sizes = fit()
    y = [r["y"] for r in dev]
    base = [1.0 if rules(r["old"], r["new"])[0] == "rule change" else 0.0 for r in dev]
    rep = {"train_real": sizes[0], "train_made_up": sizes[1], "cutoffs": cfg, "dev": metrics(y, p), "dev_with_not_sure": metrics(y, p, cfg["low"], cfg["high"]), "dev_rules": metrics(y, base)}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    net.half().save_pretrained(MODEL_DIR)
    tok.save_pretrained(MODEL_DIR)
    (MODEL_DIR / "asof.json").write_text(json.dumps(cfg))
    (ROOT / "results" / "train.json").write_text(json.dumps(rep, indent=1) + "\n", newline="\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    sys.exit(main())
