"""
Gemensamma funktioner som används av alla delar av programmet.
"""

import pickle
import os

STRIP_TABLE = str.maketrans("åäöÅÄÖ", "aaoAAO")


def strip(text):
    """Tar bort prickar och ringar: å och ä blir a, ö blir o (även versaler). Inget annat ändras."""
    return text.translate(STRIP_TABLE)


def read_sentences(path):
    """Läser en datafil och returnerar en lista av meningar, list[list[str]]."""
    with open(path, encoding="utf-8") as f:
        return [line.split() for line in f if line.strip()]


def write_sentences(sentences, path):
    """Skriver meningar till fil, en mening per rad med tokens åtskilda av mellanslag."""
    with open(path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(" ".join(s) + "\n")


def save(obj, path):
    """Sparar ett tränat system till fil, så att demon kan ladda det utan att träna om."""
    os.makedirs(os.path.dirname(path), exist_ok=True)   # skapa mappen om den saknas
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)
