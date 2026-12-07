"""
Tränar de tre systemen på träningsdatan och sparar dem i models/, så att demon kan
ladda dem direkt utan att träna om.

Kör (efter att C och lambda är inställda på utvecklingsdatan):
    python train_models.py
"""

import os

from baseline import Baseline
from common import read_sentences, save
from logreg import LogRegRestorer
from word_hmm import WordHMM

TRAIN_FILE = "data/train.txt"
MODEL_DIR = "models"


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)   # skapa models/ om mappen saknas
    sentences = read_sentences(TRAIN_FILE)

    # Systemen skapas med sina inställda parametrar (standardvärdena i respektive klass)
    systems = {
        "baseline": Baseline(),
        "word_hmm": WordHMM(),
        "logreg": LogRegRestorer(),
    }

    for name, system in systems.items():
        system.fit(sentences)
        save(system, f"{MODEL_DIR}/{name}.pkl")
        print(f"Sparade {system.name} i {MODEL_DIR}/{name}.pkl")


if __name__ == "__main__":
    main()