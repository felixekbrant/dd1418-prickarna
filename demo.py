"""
Interaktiv demo: skriv svensk text utan prickar och se hur de tre systemen återställer den.
Ord som ett system har ändrat markeras.

Systemen tränas i förväg och laddas från models/, så demon startar utan att träna.

Kör:  python demo.py
"""

from common import load, strip
import re


def tokenize_input(text):
    """Delar en inmatad rad i tokens på samma sätt som preprocess.tokenize: gemener,
    ord och skiljetecken som egna tokens."""
    return re.findall(r"\w+|[^\w\s]", text.lower())


def mark_changes(original, restored):
    """Returnerar meningen som sträng, med de ord systemet ändrat inom hakparenteser."""
    marked_words = []
    for original_word, restored_word in zip(original, restored):
        if restored_word != original_word:
            marked_words.append(f"[{restored_word}]")   # systemet satte prickar här
        else:
            marked_words.append(restored_word)
    return " ".join(marked_words)


def main():
    systems = [load(p) for p in ["models/baseline.pkl", "models/word_hmm.pkl", "models/logreg.pkl"]]
    while True:
        text = input("\nText utan prickar (tom rad avslutar): ").strip()
        if not text:
            break
        tokens = [strip(t) for t in tokenize_input(text)]
        for s in systems:
            print(f"{s.name:28s} {mark_changes(tokens, s.restore(tokens))}")


if __name__ == "__main__":
    main()
