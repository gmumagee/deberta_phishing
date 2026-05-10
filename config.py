"""Small configuration surface for the phishing experiment."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "phishing_email.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
DEBERTA_MODEL_DIR = PROJECT_ROOT / "models" / "deberta_phishing_model"

TEXT_COLUMN = "Email Text"
LABEL_COLUMN = "Email Type"
LABEL_MAPPING = {
    "Safe Email": 0,
    "Phishing Email": 1,
}

RANDOM_SEED = 42

MODEL_NAME = "microsoft/deberta-base"
MAX_LENGTH = 256
CHUNK_LONG_EMAILS = True
CHUNK_STRIDE = 64
MAX_CHUNKS_PER_EMAIL = 6
CHUNK_AGGREGATION = "max"

EPOCHS = 3
BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
MAX_GRAD_NORM = 1.0
USE_MIXED_PRECISION = False
USE_GRADIENT_CHECKPOINTING = True
