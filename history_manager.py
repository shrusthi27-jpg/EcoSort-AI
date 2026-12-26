
import csv
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent

HISTORY_FILE = BASE_DIR / "scan_history.csv"

HEADERS = [
    "date",
    "category",
    "confidence"
]


def save_scan(category, confidence):

    file_exists = HISTORY_FILE.exists()

    with open(
        HISTORY_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=HEADERS
        )

        if not file_exists or HISTORY_FILE.stat().st_size == 0:
            writer.writeheader()

        writer.writerow({
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "category": str(category),
            "confidence": round(float(confidence), 2)
        })


def load_history():

    if not HISTORY_FILE.exists():
        return []

    with open(
        HISTORY_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        return list(reader)
