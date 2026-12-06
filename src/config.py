
from pathlib import Path

# Project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset
RAW_DATA_FOLDER = (
    PROJECT_ROOT / "data" / "raw" / "reference_dataset"
)

PROCESSED_DATA_FOLDER = (
    PROJECT_ROOT / "data" / "processed"
)

# Model
MODEL_FOLDER = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_FOLDER / "pump_fault_classifier.pkl"

# Results
RESULT_FOLDER = PROJECT_ROOT / "results"
GRAPH_FOLDER = RESULT_FOLDER / "graphs"
REPORT_FOLDER = RESULT_FOLDER / "reports"

FEATURES_PATH = (
    PROCESSED_DATA_FOLDER / "pump_features.csv"
)

# Create folders automatically
for folder in [
    PROCESSED_DATA_FOLDER,
    MODEL_FOLDER,
    GRAPH_FOLDER,
    REPORT_FOLDER,
]:
    folder.mkdir(parents=True, exist_ok=True)

# Number of vibration samples in each window.
# Change this after confirming the dataset sampling rate.
WINDOW_SIZE = 1600

# Model settings
TEST_SIZE = 0.25
RANDOM_STATE = 42
