"""Central configuration: paths, label inventory, taxonomy hierarchy, and
the modelling assumptions that the rest of the code relies on."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "QEvasion" / "data"
TRAIN_FILE = DATA_DIR / "train-00000-of-00001.parquet"
TEST_FILE = DATA_DIR / "test-00000-of-00001.parquet"   # = the paper's 308-item "validation" split
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

SEED = 421
DEV_FRACTION = 0.10          # held out from train, grouped by answer text, for model selection

# ---- Label inventory (Thomas et al., 2024 taxonomy) ----------------------
CLARITY_LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
EVASION_LABELS = [
    "Explicit",                                                    # -> Clear Reply
    "Implicit", "Dodging", "General", "Deflection", "Partial/half-answer",  # -> Ambivalent
    "Declining to answer", "Claims ignorance", "Clarification",     # -> Clear Non-Reply
]
# Two-level taxonomy: every evasion label belongs to exactly one clarity label.
EVASION_TO_CLARITY = {
    "Explicit": "Clear Reply",
    "Implicit": "Ambivalent", "Dodging": "Ambivalent", "General": "Ambivalent",
    "Deflection": "Ambivalent", "Partial/half-answer": "Ambivalent",
    "Declining to answer": "Clear Non-Reply", "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}

# ---- Input-representation assumptions --------------------------------------
QUESTION_FIELD = "question"           # the decomposed sub-question (not the full multi-part turn)
ANSWER_FIELD = "interview_answer"     # the full answer turn, shared by all sub-questions of that turn
MAX_LEN = 256                         # transformer input budget (question + answer), CPU-bound choice
MAX_QUESTION_TOKENS = 64
EMBED_MODEL = "sentence-transformers/all-MiniLM-L12-v2"
FINETUNE_MODEL = "distilroberta-base"
CHUNK_WORDS = 90                      # answer chunk size; MiniLM truncates at 128 word-pieces (~95 words)
