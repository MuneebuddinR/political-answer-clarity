"""Fine-tune a cross-encoder (question [SEP] answer) on the 9-way evasion labels.
Clarity is derived hierarchically by summing evasion probabilities per branch.

CPU-only machine: DistilRoBERTa-base, 256 tokens, embeddings + lower 3 layers frozen."""
import json, os, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from . import config as C
from .data import load_split, train_dev_split
from .metrics import evasion_probs_to_clarity, official_macro_f1

EPOCHS, BATCH, LR, FROZEN_LAYERS = 3, 16, 4e-5, 3
torch.manual_seed(C.SEED); np.random.seed(C.SEED); torch.set_num_threads(os.cpu_count())

tok = AutoTokenizer.from_pretrained(C.FINETUNE_MODEL)


def encode(df):
    # Question first (capped), answer fills the remaining budget and is truncated at the END.
    q = [tok.convert_tokens_to_string(tok.tokenize(x)[:C.MAX_QUESTION_TOKENS]) for x in df.q]
    return tok(q, list(df.a), truncation="only_second", max_length=C.MAX_LEN)


def batches(enc, labels, shuffle):
    items = [{**{k: enc[k][i] for k in enc}, "labels": int(labels[i])} for i in range(len(labels))]
    return DataLoader(items, batch_size=BATCH, shuffle=shuffle,
                      collate_fn=lambda b: tok.pad(b, return_tensors="pt"))


@torch.no_grad()
def predict(model, dl):
    model.eval(); out = []
    for b in dl:
        b.pop("labels"); out.append(torch.softmax(model(**b).logits, -1).numpy())
    return np.concatenate(out)


def score(probs, df):
    ev = [C.EVASION_LABELS[i] for i in probs.argmax(1)]
    cp = evasion_probs_to_clarity(probs, C.EVASION_LABELS, C.CLARITY_LABELS, C.EVASION_TO_CLARITY)
    cl = [C.CLARITY_LABELS[i] for i in cp.argmax(1)]
    return (official_macro_f1(cl, df.clarity_gold, C.CLARITY_LABELS),
            official_macro_f1(ev, df.evasion_gold, C.EVASION_LABELS))


def main():
    full = load_split("train"); test = load_split("test")
    train, dev = train_dev_split(full)
    y = lambda df: np.array([C.EVASION_LABELS.index(e) for e in df.evasion_label])
    dl_tr = batches(encode(train), y(train), True)
    dl_dv = batches(encode(dev), y(dev), False)
    dl_te = batches(encode(test), y(test), False)

    model = AutoModelForSequenceClassification.from_pretrained(C.FINETUNE_MODEL, num_labels=len(C.EVASION_LABELS))
    for p in model.roberta.embeddings.parameters(): p.requires_grad = False
    for layer in model.roberta.encoder.layer[:FROZEN_LAYERS]:
        for p in layer.parameters(): p.requires_grad = False

    counts = np.bincount(y(train), minlength=len(C.EVASION_LABELS))
    w = torch.tensor((counts.max() / counts) ** 0.5, dtype=torch.float)   # sqrt inverse-frequency
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * EPOCHS * len(dl_tr)), EPOCHS * len(dl_tr))

    best, log = -1, []
    for ep in range(EPOCHS):
        model.train(); t0 = time.time()
        for i, b in enumerate(dl_tr):
            labels = b.pop("labels")
            loss = loss_fn(model(**b).logits, labels)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            if i % 20 == 0:
                print(f"ep{ep} step {i}/{len(dl_tr)} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
        pdv = predict(model, dl_dv); s1, s2 = score(pdv, dev)
        print(f"== epoch {ep}: dev clarity F1 {s1:.3f}  dev evasion F1 {s2:.3f}", flush=True)
        log.append(dict(epoch=ep, dev_clarity=s1, dev_evasion=s2))
        if s1 + s2 > best:   # select on the sum of both subtask scores
            best = s1 + s2
            np.save(C.OUT_DIR / "ft_dev_probs.npy", pdv)
            np.save(C.OUT_DIR / "ft_test_probs.npy", predict(model, dl_te))
            log[-1]["selected"] = True
    json.dump(log, open(C.OUT_DIR / "ft_log.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
