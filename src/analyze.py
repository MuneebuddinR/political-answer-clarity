"""Collects every system's test predictions, produces the results table, per-class
scores, confusion matrices, length/agreement breakdowns and an example dump."""
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from . import config as C
from .data import load_split
from .metrics import (evasion_probs_to_clarity, official_macro_f1, per_class,
                      resolve_gold, strict_macro_f1)

SHORT = {"Clear Reply": "CR", "Ambivalent": "AMB", "Clear Non-Reply": "CNR", "Explicit": "Expl",
         "Implicit": "Impl", "Dodging": "Dodg", "General": "Gen", "Deflection": "Defl",
         "Partial/half-answer": "Part", "Declining to answer": "Decl", "Claims ignorance": "Ign",
         "Clarification": "Clar"}


def load_predictions(test):
    preds = {}
    csv = pd.read_csv(C.OUT_DIR / "classic_test_predictions.csv")
    for sysname in ["tfidf_lr", "emb_lr"]:
        preds[f"{sysname} (direct)"] = dict(clarity=list(csv[f"{sysname}:clarity_direct"]))
        preds[f"{sysname} (hier.)"] = dict(clarity=list(csv[f"{sysname}:clarity_hier"]),
                                           evasion=list(csv[f"{sysname}:evasion"]))
    def from_evasion_probs(P):
        cp = evasion_probs_to_clarity(P, C.EVASION_LABELS, C.CLARITY_LABELS, C.EVASION_TO_CLARITY)
        return dict(clarity=[C.CLARITY_LABELS[i] for i in cp.argmax(1)],
                    evasion=[C.EVASION_LABELS[i] for i in P.argmax(1)])

    ev_probs = [np.load(C.OUT_DIR / f"{s}_evasion_test_probs.npy") for s in ["tfidf", "emb"]]
    ftp = C.OUT_DIR / "ft_test_probs.npy"
    if ftp.exists():
        preds["distilroberta-ft (hier.)"] = from_evasion_probs(np.load(ftp))
        ev_probs.append(np.load(ftp))
    # Equal-weight average of every system's evasion distribution (fixed a priori, no tuning).
    preds["ensemble (hier.)"] = from_evasion_probs(np.mean(ev_probs, axis=0))
    preds["majority"] = dict(clarity=["Ambivalent"] * len(test), evasion=["Explicit"] * len(test))
    return preds


def plot_cm(gold, pred, labels, title, path):
    cm = confusion_matrix(gold, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(3.2 + 0.35 * len(labels), 2.8 + 0.3 * len(labels)))
    ax.imshow(cm, cmap="Blues")
    ticks = [SHORT[l] for l in labels]
    ax.set_xticks(range(len(labels)), ticks, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), ticks, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted", fontsize=9); ax.set_ylabel("gold (any-annotator resolved)", fontsize=9)
    ax.set_title(title, fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    test = load_split("test")
    preds = load_predictions(test)
    rows = []
    for name, p in preds.items():
        r = dict(system=name,
                 S1_official=official_macro_f1(p["clarity"], test.clarity_gold, C.CLARITY_LABELS),
                 S1_strict=strict_macro_f1(p["clarity"], test.clarity_label, C.CLARITY_LABELS),
                 S1_acc=np.mean([c in g for c, g in zip(p["clarity"], test.clarity_gold)]))
        if "evasion" in p:
            r.update(S2_official=official_macro_f1(p["evasion"], test.evasion_gold, C.EVASION_LABELS),
                     S2_strict_majority=strict_macro_f1(p["evasion"], test.evasion_label, C.EVASION_LABELS),
                     S2_acc=np.mean([e in g for e, g in zip(p["evasion"], test.evasion_gold)]))
        rows.append(r)
    table = pd.DataFrame(rows).round(3)
    table.to_csv(C.OUT_DIR / "results_table.csv", index=False)
    print(table.to_string(index=False))

    # Primary system = the one selected on the DEV split (fine-tuned model had the best dev
    # score on both subtasks); never choose by test score.
    primary = "distilroberta-ft (hier.)" if "distilroberta-ft (hier.)" in preds else "tfidf_lr (hier.)"
    best1 = best2 = primary
    summary = dict(best_S1=best1, best_S2=best2,
                   per_class_S1=per_class(preds[best1]["clarity"], test.clarity_gold, C.CLARITY_LABELS),
                   per_class_S2=per_class(preds[best2]["evasion"], test.evasion_gold, C.EVASION_LABELS))

    g1 = resolve_gold(preds[best1]["clarity"], test.clarity_gold)
    plot_cm(g1, preds[best1]["clarity"], C.CLARITY_LABELS, f"Subtask 1: {best1}", C.OUT_DIR / "cm_s1.png")
    g2 = resolve_gold(preds[best2]["evasion"], test.evasion_gold)
    plot_cm(g2, preds[best2]["evasion"], C.EVASION_LABELS, f"Subtask 2: {best2}", C.OUT_DIR / "cm_s2.png")

    # Breakdowns for the best S1 system
    df = test.copy()
    df["pred_cl"] = preds[best1]["clarity"]; df["pred_ev"] = preds[best2]["evasion"]
    df["ok_cl"] = [p in g for p, g in zip(df.pred_cl, df.clarity_gold)]
    df["ok_ev"] = [p in g for p, g in zip(df.pred_ev, df.evasion_gold)]
    df["words"] = df.a.str.split().str.len()
    df["len_bucket"] = pd.cut(df.words, [0, 100, 200, 400, 5000], labels=["<=100", "101-200", "201-400", ">400"])
    df["n_distinct_annot"] = df.evasion_gold.apply(lambda l: len(set(l)))
    by_len = df.groupby("len_bucket", observed=True).agg(n=("ok_cl", "size"), S1_acc=("ok_cl", "mean"), S2_acc=("ok_ev", "mean")).round(3)
    by_agree = df.groupby("n_distinct_annot").agg(n=("ok_cl", "size"), S1_acc=("ok_cl", "mean"), S2_acc=("ok_ev", "mean")).round(3)
    summary["by_length"] = by_len.reset_index().astype(str).to_dict("records")
    summary["by_agreement"] = by_agree.reset_index().astype(str).to_dict("records")
    summary["pred_dist_S1"] = dict(Counter(df.pred_cl)); summary["gold_dist_S1"] = dict(Counter(df.clarity_label))
    summary["pred_dist_S2"] = dict(Counter(df.pred_ev))
    # Agreement between systems
    names = [n for n in preds if n != "majority"]
    summary["s1_pairwise_agreement"] = {f"{a} | {b}": round(float(np.mean(np.array(preds[a]["clarity"]) == np.array(preds[b]["clarity"]))), 3)
                                        for i, a in enumerate(names) for b in names[i + 1:]}
    json.dump(summary, open(C.OUT_DIR / "analysis_summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: summary[k] for k in ["best_S1", "best_S2", "by_length", "by_agreement", "pred_dist_S1", "gold_dist_S1"]}, indent=1, default=str))

    # Example dump for qualitative analysis
    cols = {n: preds[n]["clarity"] for n in names}
    with open(C.OUT_DIR / "examples.txt", "w", encoding="utf-8") as f:
        for i, r in df.iterrows():
            f.write(f"### #{i} words={r.words} gold_cl={r.clarity_label} annot={r.evasion_gold} "
                    f"| best_cl={r.pred_cl} ok={r.ok_cl} | best_ev={r.pred_ev} ok={r.ok_ev} | "
                    + " ; ".join(f"{n}={cols[n][i]}" for n in names) + "\n")
            f.write(f"Q: {r.q}\nA: {r.a[:900]}{' ...' if len(r.a) > 900 else ''}\n\n")


if __name__ == "__main__":
    main()
