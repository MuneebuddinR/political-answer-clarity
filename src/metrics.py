"""Official CLARITY scoring: macro-F1 over k classes, where a prediction is
counted as correct if it matches ANY annotator's label (Thomas et al., 2026, Sec 4.2)."""
from collections import Counter

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support


def resolve_gold(preds, gold_sets):
    """Per item: if the prediction is one of the acceptable labels, the effective gold
    is the prediction; otherwise it is the majority annotator label."""
    eff = []
    for p, g in zip(preds, gold_sets):
        eff.append(p if p in g else Counter(g).most_common(1)[0][0])
    return eff


def official_macro_f1(preds, gold_sets, labels):
    eff = resolve_gold(preds, gold_sets)
    return f1_score(eff, list(preds), labels=labels, average="macro", zero_division=0)


def strict_macro_f1(preds, gold, labels):
    return f1_score(list(gold), list(preds), labels=labels, average="macro", zero_division=0)


def per_class(preds, gold_sets, labels):
    eff = resolve_gold(preds, gold_sets)
    p, r, f, s = precision_recall_fscore_support(eff, list(preds), labels=labels, zero_division=0)
    return {l: dict(precision=round(pi, 3), recall=round(ri, 3), f1=round(fi, 3), support=int(si))
            for l, pi, ri, fi, si in zip(labels, p, r, f, s)}


def evasion_probs_to_clarity(probs, evasion_labels, clarity_labels, mapping):
    """Hierarchical derivation: P(clarity c) = sum of P(evasion e) for e under c."""
    out = np.zeros((probs.shape[0], len(clarity_labels)))
    for j, e in enumerate(evasion_labels):
        out[:, clarity_labels.index(mapping[e])] += probs[:, j]
    return out
