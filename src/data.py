"""Loading QEvasion and building a leakage-free train/dev split."""
from collections import Counter

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from . import config as C


def _clean(s: pd.Series) -> pd.Series:
    # Transcripts contain glued sentences ("soon.But") and "Q." prefixes; normalise lightly.
    return (s.fillna("").str.replace(r"^\s*Q\.\s*", "", regex=True)
             .str.replace(r"([.?!])([A-Z])", r"\1 \2", regex=True)
             .str.strip())


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_parquet(C.TRAIN_FILE if name == "train" else C.TEST_FILE).copy()
    df["q"] = _clean(df[C.QUESTION_FIELD])
    df["a"] = _clean(df[C.ANSWER_FIELD])
    if name == "train":
        # Train has a single gold evasion label (majority vote / expert tie-break).
        df["evasion_gold"] = df["evasion_label"].apply(lambda x: [x])
    else:
        # Public test: evasion_label is empty, three annotators each give a label.
        df["evasion_gold"] = df[["annotator1", "annotator2", "annotator3"]].values.tolist()
        df["evasion_label"] = df["evasion_gold"].apply(lambda l: Counter(l).most_common(1)[0][0])
    df["clarity_gold"] = df.apply(
        lambda r: sorted({C.EVASION_TO_CLARITY[e] for e in r["evasion_gold"]} | {r["clarity_label"]}), axis=1)
    return df.reset_index(drop=True)


def train_dev_split(df: pd.DataFrame):
    """One interview answer is often split into several sub-questions that share the
    same answer text, so we group by answer to keep dev free of near-duplicates."""
    gss = GroupShuffleSplit(n_splits=1, test_size=C.DEV_FRACTION, random_state=C.SEED)
    tr_idx, dv_idx = next(gss.split(df, groups=df["a"]))
    return df.iloc[tr_idx].reset_index(drop=True), df.iloc[dv_idx].reset_index(drop=True)
