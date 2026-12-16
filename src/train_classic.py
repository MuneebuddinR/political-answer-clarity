"""Majority, TF-IDF+LR and frozen-embedding+LR systems for both subtasks.
Each system is run (a) directly on clarity and (b) on evasion with clarity derived
hierarchically. C is tuned on the grouped dev split; the chosen config is then
refit on train+dev and applied to the public test split."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data import load_split, train_dev_split
from .features import TfidfFeaturizer, embed_pairs
from .metrics import evasion_probs_to_clarity, official_macro_f1

GRID = [0.1, 0.3, 1, 3, 10]


def lr(Cval):
    return LogisticRegression(C=Cval, max_iter=3000, class_weight="balanced")


def clarity_from(model_probs, mode):
    if mode == "direct":
        return [C.CLARITY_LABELS[i] for i in model_probs.argmax(1)]
    cp = evasion_probs_to_clarity(model_probs, C.EVASION_LABELS, C.CLARITY_LABELS, C.EVASION_TO_CLARITY)
    return [C.CLARITY_LABELS[i] for i in cp.argmax(1)]


def fit_predict(Xtr, ytr, Xte, labels, Cval):
    m = lr(Cval).fit(Xtr, ytr)
    P = m.predict_proba(Xte)
    order = [list(m.classes_).index(l) for l in labels]   # align columns to our label order
    return P[:, order]


def run_system(name, Xtr, Xdv, Xfull, Xte, train, dev, full, test):
    res, preds = {}, {}
    for target, labels in [("clarity", C.CLARITY_LABELS), ("evasion", C.EVASION_LABELS)]:
        ytr, yfull = train[f"{target}_label"], full[f"{target}_label"]
        best = max(GRID, key=lambda c: (
            official_macro_f1(clarity_from(fit_predict(Xtr, ytr, Xdv, labels, c), "direct" if target == "clarity" else "hier"),
                              dev.clarity_gold, C.CLARITY_LABELS) if target == "clarity" else
            official_macro_f1([labels[i] for i in fit_predict(Xtr, ytr, Xdv, labels, c).argmax(1)],
                              dev.evasion_gold, labels)))
        Pdv = fit_predict(Xtr, ytr, Xdv, labels, best)
        Pte = fit_predict(Xfull, yfull, Xte, labels, best)
        np.save(C.OUT_DIR / f"{name}_{target}_test_probs.npy", Pte)
        if target == "clarity":
            res["S1 direct"] = (official_macro_f1(clarity_from(Pdv, "direct"), dev.clarity_gold, labels),
                                official_macro_f1(clarity_from(Pte, "direct"), test.clarity_gold, labels))
            preds["clarity_direct"] = clarity_from(Pte, "direct")
        else:
            ev_dv = [labels[i] for i in Pdv.argmax(1)]; ev_te = [labels[i] for i in Pte.argmax(1)]
            res["S2 evasion"] = (official_macro_f1(ev_dv, dev.evasion_gold, labels),
                                 official_macro_f1(ev_te, test.evasion_gold, labels))
            res["S1 via evasion"] = (official_macro_f1(clarity_from(Pdv, "hier"), dev.clarity_gold, C.CLARITY_LABELS),
                                     official_macro_f1(clarity_from(Pte, "hier"), test.clarity_gold, C.CLARITY_LABELS))
            preds["evasion"] = ev_te; preds["clarity_hier"] = clarity_from(Pte, "hier")
        res[f"C_{target}"] = best
    return res, preds


def main():
    full = load_split("train"); test = load_split("test")
    train, dev = train_dev_split(full)
    results, all_preds = {}, {}

    # Majority-class reference
    results["majority"] = {
        "S1 direct": (official_macro_f1(["Ambivalent"] * len(dev), dev.clarity_gold, C.CLARITY_LABELS),
                      official_macro_f1(["Ambivalent"] * len(test), test.clarity_gold, C.CLARITY_LABELS)),
        "S2 evasion": (official_macro_f1(["Explicit"] * len(dev), dev.evasion_gold, C.EVASION_LABELS),
                       official_macro_f1(["Explicit"] * len(test), test.evasion_gold, C.EVASION_LABELS))}

    # TF-IDF + handcrafted cues
    f1 = TfidfFeaturizer(); Xtr = f1.fit_transform(train); Xdv = f1.transform(dev)
    f2 = TfidfFeaturizer(); Xfull = f2.fit_transform(full); Xte = f2.transform(test)
    results["tfidf_lr"], all_preds["tfidf_lr"] = run_system("tfidf", Xtr, Xdv, Xfull, Xte, train, dev, full, test)
    print("tfidf done", results["tfidf_lr"], flush=True)

    # Frozen MiniLM chunked embeddings
    Efull = embed_pairs(full, "train"); Ete = embed_pairs(test, "test")
    tr_mask = full.index.isin(full[full.a.isin(set(train.a))].index)
    Etr, Edv = Efull[tr_mask], Efull[~tr_mask]
    tr_df, dv_df = full[tr_mask].reset_index(drop=True), full[~tr_mask].reset_index(drop=True)
    s1 = StandardScaler().fit(Etr); s2 = StandardScaler().fit(Efull)
    results["emb_lr"], all_preds["emb_lr"] = run_system(
        "emb", s1.transform(Etr), s1.transform(Edv), s2.transform(Efull), s2.transform(Ete), tr_df, dv_df, full, test)
    print("emb done", results["emb_lr"], flush=True)

    json.dump(results, open(C.OUT_DIR / "classic_results.json", "w"), indent=1)
    out = test[["q", "a", "clarity_label", "annotator1", "annotator2", "annotator3"]].copy()
    for sysname, p in all_preds.items():
        for k, v in p.items(): out[f"{sysname}:{k}"] = v
    out.to_csv(C.OUT_DIR / "classic_test_predictions.csv", index=False)


if __name__ == "__main__":
    main()
